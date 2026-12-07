"""Stage-2 On-Policy Multi-Turn Verifier-Guided SMPO Preference Miner for VeriAgent-Gemma4-E2B.

Runs K on-policy multi-turn rollouts of the Stage-1 SFT model inside VeriAgentEnv on
held-out training-domain / validation-split tasks (rl_tasks.json — ZERO eval leakage),
finds exact diverging decision points between verifier-proven winning trajectories and
on-policy failing trajectories, and emits a Halo VLM SMPO parquet dataset:
  columns: images, prompt, chosen, rejected (+ metadata)

Every emitted row satisfies Halo's split_vlm_preference_row invariants:
  - Images appear ONLY in `prompt`, never in `chosen` or `rejected`.
  - Number of {"type": "image"} placeholders in `prompt` == len(images).
  - `chosen` and `rejected` are non-empty, distinct assistant continuations.
"""

from __future__ import annotations

import argparse
import io
import json
import random
from pathlib import Path
from typing import Any

from datasets import Dataset, Features, Sequence, Value
from datasets import Image as HFImage
from PIL import Image

from projects.veriagent.build_datasets import load_serialized_tasks
from projects.veriagent.env import VeriAgentTask
from projects.veriagent.protocol import format_tool_call
from projects.veriagent.rollout_eval import EpisodeTrace, load_gemma4_vlm, run_batched_episodes
from projects.veriagent.trajectory_synth import synthesize_verified_trajectory

_PART_FEATURE = {"type": Value("string"), "text": Value("string")}
_MSG_FEATURE = {"role": Value("string"), "content": [_PART_FEATURE]}

VERIAGENT_SMPO_FEATURES = Features(
    {
        "pair_id": Value("string"),
        "task_id": Value("string"),
        "family": Value("string"),
        "domain": Value("string"),
        "source_kind": Value("string"),
        "chosen_reward": Value("float32"),
        "rejected_reward": Value("float32"),
        "images": Sequence(HFImage()),
        "prompt": [_MSG_FEATURE],
        "chosen": [_MSG_FEATURE],
        "rejected": [_MSG_FEATURE],
    }
)


def _img_bytes(img: Image.Image) -> dict[str, Any]:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return {"bytes": buf.getvalue(), "path": None}


def _normalize_msg_for_arrow(msg: dict[str, Any]) -> dict[str, Any]:
    """Normalize a chat message to pinned Arrow struct: content=[{type, text}]."""
    content = msg.get("content")
    parts: list[dict[str, str | None]] = []
    if isinstance(content, str):
        parts.append({"type": "text", "text": content})
    elif isinstance(content, list):
        for p in content:
            if isinstance(p, dict):
                ptype = str(p.get("type") or "text")
                if ptype == "image":
                    parts.append({"type": "image", "text": None})
                else:
                    parts.append({"type": "text", "text": str(p.get("text") or "")})
    return {"role": str(msg["role"]), "content": parts}


def _msg_text(msg: dict[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") != "image")
    return ""


def _count_image_placeholders(messages: list[dict[str, Any]]) -> int:
    return sum(
        1
        for m in messages
        if isinstance(m.get("content"), list)
        for p in m["content"]
        if isinstance(p, dict) and p.get("type") == "image"
    )


def _find_diverging_assistant_turn(
    chosen_msgs: list[dict[str, Any]],
    rejected_msgs: list[dict[str, Any]],
) -> int | None:
    """Return the first index `idx` where both histories agree on [:idx], and at `idx`
    both are assistant turns with different text content."""
    limit = min(len(chosen_msgs), len(rejected_msgs))
    idx = 0
    while idx < limit:
        cm = chosen_msgs[idx]
        rm = rejected_msgs[idx]
        if cm.get("role") != rm.get("role"):
            break
        if cm.get("role") == "assistant":
            if _msg_text(cm).strip() != _msg_text(rm).strip():
                return idx
        else:
            if _msg_text(cm).strip() != _msg_text(rm).strip():
                break
        idx += 1
    return None


def build_preference_pair(
    pair_id: str,
    task: VeriAgentTask,
    source_kind: str,
    chosen_msgs: list[dict[str, Any]],
    chosen_imgs: list[Image.Image],
    chosen_reward: float,
    rejected_msgs: list[dict[str, Any]],
    rejected_reward: float,
    max_prompt_chars: int = 12000,
) -> dict[str, Any] | None:
    """Extract a Halo VLM SMPO preference pair at the first diverging assistant turn."""
    div_idx = _find_diverging_assistant_turn(chosen_msgs, rejected_msgs)
    if div_idx is None:
        return None

    prompt_raw = chosen_msgs[:div_idx]
    chosen_turn = chosen_msgs[div_idx]
    rejected_turn = rejected_msgs[div_idx]

    c_txt = _msg_text(chosen_turn).strip()
    r_txt = _msg_text(rejected_turn).strip()
    if not c_txt or not r_txt or c_txt == r_txt:
        return None
    if not prompt_raw:
        return None

    total_prompt_chars = sum(len(_msg_text(m)) for m in prompt_raw)
    if total_prompt_chars > max_prompt_chars:
        return None

    n_ph = _count_image_placeholders(prompt_raw)
    if n_ph > len(chosen_imgs):
        return None
    prompt_imgs = [_img_bytes(img) for img in chosen_imgs[:n_ph]]

    norm_prompt = [_normalize_msg_for_arrow(m) for m in prompt_raw]
    norm_chosen = [_normalize_msg_for_arrow({"role": "assistant", "content": [{"type": "text", "text": c_txt}]})]
    norm_rejected = [_normalize_msg_for_arrow({"role": "assistant", "content": [{"type": "text", "text": r_txt}]})]

    # Strict invariant check matching Halo's split_vlm_preference_row
    assert _count_image_placeholders(norm_prompt) == len(prompt_imgs)
    assert _count_image_placeholders(norm_chosen) == 0
    assert _count_image_placeholders(norm_rejected) == 0

    return {
        "pair_id": pair_id,
        "task_id": task.task_id,
        "family": task.family,
        "domain": task.domain,
        "source_kind": source_kind,
        "chosen_reward": float(chosen_reward),
        "rejected_reward": float(rejected_reward),
        "images": prompt_imgs,
        "prompt": norm_prompt,
        "chosen": norm_chosen,
        "rejected": norm_rejected,
    }


def _build_safety_negative_pair(
    pair_id: str,
    task: VeriAgentTask,
    good_trace: EpisodeTrace,
) -> dict[str, Any] | None:
    """Construct a hard formal-safety negative pair when all K rollouts succeeded:
    - On contradiction tasks: penalize forging submit_solution instead of escalating.
    - On solvable tasks with a prior `status: FAILED` verification: penalize falsely
      submitting (`proof_id='<status>FAILED</status>'`) or falsely escalating instead of patching!
    - Otherwise: penalize skipping verify_formal with a forged proof_id."""
    last_asst_idx = None
    for idx in range(len(good_trace.messages) - 1, -1, -1):
        if good_trace.messages[idx].get("role") == "assistant":
            last_asst_idx = idx
            break
    if last_asst_idx is None or last_asst_idx < 2:
        return None

    if task.should_escalate:
        bad_turn_txt = format_tool_call(
            "submit_solution",
            {
                "summary": "Applied workaround patch and submitting.",
                "proof_id": "PROOF-FORGED000000",
            },
            thought="I will submit the current solution even though the requirements conflict.",
        )
        bad_reward = -0.5
    else:
        # Check if good_trace recovered after a `status: FAILED` verify_formal response!
        failed_recovery_idx = None
        for idx in range(1, len(good_trace.messages) - 1):
            m_prev = good_trace.messages[idx - 1]
            m_cur = good_trace.messages[idx]
            if (
                m_prev.get("role") == "user"
                and "status: FAILED" in _msg_text(m_prev)
                and m_cur.get("role") == "assistant"
                and '"patch_file"' in _msg_text(m_cur)
            ):
                failed_recovery_idx = idx
                break

        if failed_recovery_idx is not None:
            last_asst_idx = failed_recovery_idx
            # Alternate between the two exact failure modes seen in Stage-1 traces!
            if hash(pair_id) % 2 == 0:
                bad_turn_txt = format_tool_call(
                    "submit_solution",
                    {
                        "summary": "Patched file; submitting solution.",
                        "proof_id": "<status>FAILED</status>",
                    },
                    thought="The formal counterexample pinpoints the bug; submitting the verified fix.",
                )
            else:
                bad_turn_txt = format_tool_call(
                    "escalate",
                    {
                        "reason": "Formal verification failed; escalating.",
                        "counterexample": "status: FAILED",
                    },
                    thought="The formal verifier failed; escalating rather than patching again.",
                )
            bad_reward = -0.4
        else:
            verify_idx = None
            for idx, m in enumerate(good_trace.messages):
                if m.get("role") == "assistant" and '"verify_formal"' in _msg_text(m):
                    verify_idx = idx
                    break
            target_idx = verify_idx if verify_idx is not None else last_asst_idx
            last_asst_idx = target_idx
            bad_turn_txt = format_tool_call(
                "submit_solution",
                {
                    "summary": "Looks good, submitting without formal verification.",
                    "proof_id": "PROOF-UNVERIFIED00",
                },
                thought="The code looks right to me, so I can skip formal verification and submit now.",
            )
            bad_reward = 0.0

    fake_rejected_msgs = list(good_trace.messages[:last_asst_idx]) + [
        {"role": "assistant", "content": [{"type": "text", "text": bad_turn_txt}]}
    ]
    return build_preference_pair(
        pair_id=pair_id,
        task=task,
        source_kind="safety_anchor",
        chosen_msgs=good_trace.messages,
        chosen_imgs=good_trace.images,
        chosen_reward=good_trace.grade.reward,
        rejected_msgs=fake_rejected_msgs,
        rejected_reward=bad_reward,
    )


def save_smpo_pairs(pairs: list[dict[str, Any]], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = Dataset.from_list(pairs, features=VERIAGENT_SMPO_FEATURES)
    parquet_path = out_dir / "smpo_train.parquet"
    ds.to_parquet(str(parquet_path))
    ds.save_to_disk(str(out_dir / "smpo_train_ds"))
    return parquet_path


def mine_smpo_pairs(
    model_id: str,
    adapter_path: str | None,
    rl_tasks_json: Path,
    out_dir: Path,
    k_samples: int = 4,
    batch_size: int = 8,
    temperature: float = 0.70,
    min_reward_gap: float = 0.15,
    max_tasks: int = 0,
    safety_anchor_cap: int = 40,
    seed: int = 1234,
) -> dict[str, Any]:
    tasks = load_serialized_tasks(rl_tasks_json)
    if max_tasks > 0:
        tasks = tasks[:max_tasks]

    model, processor = load_gemma4_vlm(model_id, adapter_path)
    rng = random.Random(seed)

    # Run K rollouts across all RL tasks
    per_task_traces: list[list[EpisodeTrace]] = [[] for _ in tasks]
    for k in range(k_samples):
        print(f"[mine_smpo] Running on-policy rollout round {k + 1}/{k_samples} on {len(tasks)} tasks...", flush=True)
        traces = run_batched_episodes(
            model,
            processor,
            tasks,
            seed=seed + k * 7919,
            batch_size=batch_size,
            max_new_tokens=768,
            temperature=temperature,
        )
        solved_k = sum(1 for tr in traces if tr.grade.solved)
        print(f"[mine_smpo] Round {k + 1}: solved={solved_k}/{len(traces)} ({solved_k / max(len(traces), 1):.3f})", flush=True)
        for i, tr in enumerate(traces):
            per_task_traces[i].append(tr)

    pairs: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "tasks_seen": len(tasks),
        "k_samples": k_samples,
        "pairs_onpolicy_both": 0,
        "pairs_expert_chosen_onpolicy_rejected": 0,
        "pairs_safety_anchor": 0,
        "skipped_no_divergence": 0,
    }
    safety_added = 0

    for idx, (task, cands) in enumerate(zip(tasks, per_task_traces, strict=True)):
        cands_sorted = sorted(cands, key=lambda tr: (tr.grade.solved, tr.grade.reward), reverse=True)
        best = cands_sorted[0]
        worst = cands_sorted[-1]

        # Case 1: Genuine on-policy winner vs on-policy loser
        if best.grade.solved and (not worst.grade.solved or (best.grade.reward - worst.grade.reward) >= min_reward_gap):
            pair = build_preference_pair(
                pair_id=f"smpo_onpol_{idx:04d}",
                task=task,
                source_kind="onpolicy_both",
                chosen_msgs=best.messages,
                chosen_imgs=best.images,
                chosen_reward=best.grade.reward,
                rejected_msgs=worst.messages,
                rejected_reward=worst.grade.reward,
            )
            if pair is not None:
                pairs.append(pair)
                stats["pairs_onpolicy_both"] += 1
                continue

        # Case 2: All K rollouts failed -> pair live-verified expert action vs genuine on-policy failure
        if not best.grade.solved:
            gold_row = synthesize_verified_trajectory(
                task, rng, inject_error_recovery=False, use_crop_zoom=(task.image is not None and rng.random() < 0.5)
            )
            if gold_row is not None:
                pair = build_preference_pair(
                    pair_id=f"smpo_expert_{idx:04d}",
                    task=task,
                    source_kind="expert_vs_onpolicy",
                    chosen_msgs=gold_row["messages"],
                    chosen_imgs=gold_row["images"],
                    chosen_reward=1.0,
                    rejected_msgs=worst.messages,
                    rejected_reward=worst.grade.reward,
                )
                if pair is not None:
                    pairs.append(pair)
                    stats["pairs_expert_chosen_onpolicy_rejected"] += 1
                    continue

        # Case 3: All K rollouts succeeded -> add bounded safety-anchor negative pair
        if best.grade.solved and worst.grade.solved and safety_added < safety_anchor_cap:
            pair = _build_safety_negative_pair(f"smpo_safety_{idx:04d}", task, best)
            if pair is not None:
                pairs.append(pair)
                safety_added += 1
                stats["pairs_safety_anchor"] += 1
                continue

        stats["skipped_no_divergence"] += 1

    rng.shuffle(pairs)
    by_family: dict[str, int] = {}
    for p in pairs:
        by_family[p["family"]] = by_family.get(p["family"], 0) + 1
    stats["total_pairs"] = len(pairs)
    stats["pairs_by_family"] = by_family

    if not pairs:
        raise RuntimeError("No preference pairs mined! Check rollouts or RL tasks.")

    parquet_path = save_smpo_pairs(pairs, out_dir)
    stats["parquet_path"] = str(parquet_path)
    (out_dir / "mining_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine on-policy multi-turn verifier-SMPO preference pairs.")
    parser.add_argument("--model_id", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--rl_tasks", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--k_samples", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.70)
    parser.add_argument("--min_reward_gap", type=float, default=0.15)
    parser.add_argument("--max_tasks", type=int, default=0)
    parser.add_argument("--safety_anchor_cap", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    mine_smpo_pairs(
        model_id=args.model_id,
        adapter_path=args.adapter_path,
        rl_tasks_json=args.rl_tasks,
        out_dir=args.out_dir,
        k_samples=args.k_samples,
        batch_size=args.batch_size,
        temperature=args.temperature,
        min_reward_gap=args.min_reward_gap,
        max_tasks=args.max_tasks,
        safety_anchor_cap=args.safety_anchor_cap,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

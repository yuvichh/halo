"""Stage-3 v7 Verifiable F1-Reward PR-Review DAPO Rollout Miner (Halo Offline GRPO).

Generates k=6 on-policy rollouts per strictly disjoint multi-language training PR
from /mnt/halo/gemma4_swe/data_v7/rl_pr_pool.json (240 PRs, zero overlap with
Qodo's 8 repos or Stage-1/Stage-2 repos) and grades each rollout with a pure
verifiable F1 + precision + anti-truncation reward.
"""

from __future__ import annotations

import concurrent.futures
import json
import random
import time
from pathlib import Path
from typing import Any

from projects.gemma4_swe.eval_frontier_v7 import (
    PR_REVIEW_SYSTEM_PROMPT,
    build_pr_review_user_prompt,
    chat_completion,
    grade_pr_deterministic,
    parse_findings_json,
)


def score_pr_rollout(
    content: str,
    reasoning: str,
    finish_reason: str,
    gt_issues: list[dict[str, Any]],
    is_clean_pr: bool,
) -> tuple[float, dict[str, Any]]:
    """Pure verifiable reward for PR review rollouts (directly aligns with Qodo F1 + zero truncation)."""
    if finish_reason == "length" or not content.strip():
        return -0.30, {"status": "truncated", "f1": 0.0, "p": 0.0, "r": 0.0}

    preds, parsed_ok = parse_findings_json(content)
    if not parsed_ok:
        return -0.20, {"status": "invalid_json", "f1": 0.0, "p": 0.0, "r": 0.0}

    tlen = len(reasoning or "")
    if is_clean_pr or not gt_issues:
        if len(preds) == 0:
            bonus = 0.06 if 60 <= tlen <= 1800 else 0.0
            return round(1.0 + bonus, 4), {"status": "clean_ok", "f1": 1.0, "p": 1.0, "r": 1.0, "n_preds": 0}
        penalized = max(0.0, 0.30 - 0.15 * len(preds))
        return round(penalized, 4), {"status": "clean_fp", "f1": 0.0, "p": 0.0, "r": 1.0, "n_preds": len(preds)}

    g = grade_pr_deterministic(preds, gt_issues)
    if len(preds) == 0:
        # Explicitly penalize lazy empty `[]` return on buggy multi-defect PRs
        return -0.35, {
            "status": "lazy_empty",
            "f1": 0.0,
            "p": 0.0,
            "r": 0.0,
            "n_preds": 0,
        }
    f1 = float(g["f1"])
    rec = float(g["recall"])
    prec = float(g["precision"])
    r = 0.80 * f1 + 0.20 * rec
    # Mild rule-completeness & precision bonus on strong multi-defect audits
    if g["rule_total"] > 0 and g["rule_tp"] >= max(1, (g["rule_total"] + 1) // 2) and prec >= 0.55:
        r += 0.05
    if f1 >= 0.60 and 120 <= tlen <= 3600:
        r += 0.04
    return round(r, 4), {
        "status": "graded",
        "f1": f1,
        "p": prec,
        "r": rec,
        "n_preds": len(preds),
    }


def _mine_one_pr(
    base_url: str,
    model: str,
    pr: dict[str, Any],
    num_generations: int = 6,
    temperature: float = 0.85,
    max_tokens: int = 3072,
) -> dict[str, Any] | None:
    unpriv_user = build_pr_review_user_prompt(pr, pr["rules"])
    prompt_msgs = [
        {"role": "system", "content": PR_REVIEW_SYSTEM_PROMPT},
        {"role": "user", "content": unpriv_user},
    ]
    is_clean = pr.get("kind") == "clean_pr"
    gt_issues = pr.get("gt_issues") or []

    completions: list[list[dict[str, Any]]] = []
    rewards: list[float] = []
    f1s: list[float] = []
    trunc_n = 0

    for gi in range(num_generations):
        try:
            resp = chat_completion(
                base_url,
                model,
                prompt_msgs,
                temperature=temperature,
                max_tokens=max_tokens,
                seed=7000 + gi * 31 + (hash(pr["id"]) % 997),
                timeout=180.0,
            )
            ch = resp["choices"][0]
            msg = ch["message"]
            content = (msg.get("content") or "").strip()
            reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
            finish_reason = ch.get("finish_reason") or ""
        except Exception:
            continue

        if not content and not reasoning:
            continue
        rew, info = score_pr_rollout(content, reasoning, finish_reason, gt_issues, is_clean)
        if info["status"] == "truncated":
            trunc_n += 1
        completions.append(
            [
                {
                    "role": "assistant",
                    "content": content,
                    "reasoning_content": reasoning or None,
                }
            ]
        )
        rewards.append(rew)
        f1s.append(float(info["f1"]))

    if len(completions) < 4:
        return None

    spread = max(rewards) - min(rewards)
    # Strict non-degenerate group filter: require real win/loss contrast and at least one real TP match
    if spread < 0.12 or max(rewards) < 0.22:
        return None

    return {
        "problem_id": pr["id"],
        "source": f"pr_rl_{pr.get('kind', 'pr')}_{pr.get('lang', 'unk')}",
        "prompt": prompt_msgs,
        "completions": completions,
        "rewards": rewards,
        "reasoning_effort": "medium",
        "reward_spread": round(spread, 4),
        "best_f1": round(max(f1s), 4),
        "worst_f1": round(min(f1s), 4),
        "trunc_count": trunc_n,
        "n_gen": len(completions),
    }


def mine_pr_dapo_v7(
    base_url: str,
    model: str,
    rl_pool_path: Path,
    out_dir: Path,
    *,
    max_prs: int = 240,
    num_generations: int = 6,
    workers: int = 16,
    seed: int = 707,
) -> dict[str, Any]:
    from datasets import Dataset

    t0 = time.time()
    prs = json.loads(rl_pool_path.read_text(encoding="utf-8"))[:max_prs]
    print(
        f"[dapo_miner_v7] Mining k={num_generations} on-policy PR-review rollouts across {len(prs)} disjoint PRs...",
        flush=True,
    )
    kept: list[dict[str, Any]] = []
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_mine_one_pr, base_url, model, pr, num_generations) for pr in prs]
        for fut in concurrent.futures.as_completed(futs):
            done += 1
            res = fut.result()
            if res is not None:
                kept.append(res)
            if done % 30 == 0 or done == len(prs):
                print(
                    f"[dapo_miner_v7] {done}/{len(prs)} PRs | non-degenerate groups={len(kept)} "
                    f"({len(kept)/max(1,done)*100:.1f}%) | elapsed={time.time()-t0:.0f}s",
                    flush=True,
                )

    rng = random.Random(seed)
    rng.shuffle(kept)
    out_dir.mkdir(parents=True, exist_ok=True)
    val_n = max(12, int(len(kept) * 0.08)) if len(kept) >= 24 else max(1, len(kept) // 10)
    train_rows = kept[val_n:]
    val_rows = kept[:val_n]

    if train_rows:
        Dataset.from_list(train_rows).to_parquet(str(out_dir / "train.parquet"))
    if val_rows:
        Dataset.from_list(val_rows).to_parquet(str(out_dir / "test.parquet"))

    summary = {
        "total_prs": len(prs),
        "kept_groups": len(kept),
        "kept_rate": round(len(kept) / max(1, len(prs)), 4),
        "train_groups": len(train_rows),
        "val_groups": len(val_rows),
        "mean_reward_spread": round(sum(r["reward_spread"] for r in kept) / max(1, len(kept)), 4),
        "mean_best_f1": round(sum(r["best_f1"] for r in kept) / max(1, len(kept)), 4),
        "mean_worst_f1": round(sum(r["worst_f1"] for r in kept) / max(1, len(kept)), 4),
        "total_truncated_rollouts": sum(r["trunc_count"] for r in kept),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "mine_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[dapo_miner_v7] DONE:", json.dumps(summary), flush=True)
    return summary

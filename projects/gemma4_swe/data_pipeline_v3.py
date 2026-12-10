"""v3 Long-Context, Agent-First, Multi-Language OpenCode Dataset Pipeline for Gemma-4-26B-A4B.

Directly addresses all 3 root causes of v2's real-world OpenCode failures (where 40% of
18.5K-token Turn-1 OpenCode requests emitted zero tool calls and hallucinated fake
bracket text like "[use glob ...]"):

1. True Long-Context Training (up to 24,576 tokens, ZERO 12K system truncation):
   - v2 truncated system prompts at 12,000 chars and had median 1.2K / max 6.5K tokens.
   - v3 preserves full system prompts up to 65,536 chars and trains up to 24,576 tokens
     (paired with Halo's automatic sdpa_flex_sliding on Gemma-4).

2. Agent-First Multi-Language Data (~85% native tool-calling agents / ~15% verified anchor):
   - Track 1 (~55% SFT / ~65% OPD): Long-context multi-language nvidia/Open-SWE-Traces v2.0
     (Python, Rust, Go, C/C++, TypeScript, Java, etc., resolved==1, up to 24,576 tokens),
     strictly filtered for concise thoughts (<=2400 chars/turn, mean <=1100) AND zero
     fake bracket narration ("[use glob...]", passive "I'll run..." without tool_calls).
   - Track 2 (~28% SFT / ~22% OPD): Long-Context Real-OpenCode 14K-23K Grounding —
     strictly disjoint resolved Open-SWE `opencode` trajectories whose Turn 1 immediately
     emits real native tool call(s), wrapped in realistic varied 18K-40K char OpenCode
     system prompts (<env>, AGENTS.md, <mcp_instructions>, <available_skills>) + 11-13
     OpenCode tools. Every assistant turn & tool response is 100% real (zero synthetic
     tool outputs).
   - Track 3 (~17% SFT / ~13% OPD): Reused v2 sandbox-verified concise coding winners +
     24 epistemic honesty proofs from `/mnt/halo/gemma4_swe/data_v2/`, preserving BigCodeBench
     & Hard OOD Probe gains without diluting agentic tool calling.

3. Dual reasoning_effort Alignment (55% None [exact OpenCode default] + 45% "medium"):
   - Ensures crisp, immediate native tool calling whether callers omit reasoning_effort
     (default OpenCode) or pass reasoning_effort="medium".
"""

from __future__ import annotations

import json
import random
import re
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import Dataset, load_dataset

from projects.gemma4_swe.data_pipeline import (
    OPD_HINT_TEMPLATE,
    Gemma4TemplateValidator,
    _extract_reference_patch,
    _extract_text_content,
    _find_critical_slice_end,
    _inject_hint_last_user,
    normalize_tools,
)
from projects.gemma4_swe.opencode_env import (
    build_realistic_opencode_system_prompt,
    merge_with_opencode_tools,
)

# Detects fake bracket narration like "[use glob to explore...]" or "[runs ls ...]"
_FAKE_BRACKET_RE = re.compile(
    r"\[(?:use\s+(?:glob|grep|read|edit|write|bash|list|find|search|skill|task)|"
    r"runs?\s+|reads?\s+|edits?\s+|searches?\s+|calls?\s+|invokes?\s+)",
    re.IGNORECASE,
)

# Detects passive intermediate assistant turns that announce a tool action without calling a tool
_PASSIVE_PROMISE_RE = re.compile(
    r"\b(?:i'll\s+(?:start\s+by|use|run|check|read|inspect|explore|search)|"
    r"let\s+me\s+(?:use|run|check|read|inspect|explore|search)|"
    r"i\s+will\s+(?:start\s+by|use|run|check|read|inspect))\b",
    re.IGNORECASE,
)


def normalize_open_swe_messages_v3(
    raw_messages: list[dict[str, Any]],
    *,
    max_system_chars: int = 65536,
    max_tool_response_chars: int = 8000,
) -> list[dict[str, Any]] | None:
    """Repair Open-SWE-Traces messages WITHOUT the v2 12K system-prompt truncation."""
    if not raw_messages or len(raw_messages) < 3:
        return None

    clean: list[dict[str, Any]] = []
    pending_calls: list[tuple[str, str]] = []
    call_cursor = 0
    call_counter = 0

    for msg in raw_messages:
        if not isinstance(msg, dict):
            return None
        role = msg.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            return None

        text = _extract_text_content(msg.get("content"))

        if role in ("system", "user"):
            pending_calls = []
            call_cursor = 0
            if role == "system" and len(text) > max_system_chars:
                text = text[:max_system_chars]
            clean.append(
                {
                    "role": role,
                    "content": text,
                    "reasoning_content": None,
                    "tool_calls": None,
                    "tool_call_id": None,
                    "name": None,
                }
            )
            continue

        if role == "assistant":
            rc = msg.get("reasoning_content")
            if isinstance(rc, str):
                rc = rc.strip() or None
            else:
                rc = None

            raw_tcs = msg.get("tool_calls") or []
            norm_tcs: list[dict[str, Any]] = []
            pending_calls = []
            call_cursor = 0

            for tc in raw_tcs:
                if not isinstance(tc, dict):
                    return None
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                fn_name = str(fn.get("name") or "").strip()
                if not fn_name:
                    return None
                raw_args = fn.get("arguments")
                if isinstance(raw_args, dict):
                    args_obj = raw_args
                elif isinstance(raw_args, str):
                    try:
                        args_obj = json.loads(raw_args) if raw_args.strip() else {}
                    except Exception:
                        return None
                    if not isinstance(args_obj, dict):
                        return None
                elif raw_args is None:
                    args_obj = {}
                else:
                    return None

                call_counter += 1
                tc_id = str(tc.get("id") or f"call_{call_counter}")
                norm_tcs.append(
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {
                            "name": fn_name,
                            "arguments": json.dumps(args_obj, ensure_ascii=False, sort_keys=True),
                        },
                    }
                )
                pending_calls.append((tc_id, fn_name))

            if not text.strip() and not norm_tcs and not rc:
                continue

            clean.append(
                {
                    "role": "assistant",
                    "content": text,
                    "reasoning_content": rc,
                    "tool_calls": norm_tcs if norm_tcs else None,
                    "tool_call_id": None,
                    "name": None,
                }
            )
            continue

        if role == "tool":
            tc_id = msg.get("tool_call_id")
            fn_name = msg.get("name")
            if (not tc_id or not fn_name) and call_cursor < len(pending_calls):
                tc_id, fn_name = pending_calls[call_cursor]
                call_cursor += 1
            elif not pending_calls:
                return None
            else:
                call_cursor += 1

            if len(text) > max_tool_response_chars:
                head = max_tool_response_chars // 2
                tail = max_tool_response_chars - head - 80
                text = text[:head] + "\n...[output truncated]...\n" + text[-tail:]

            clean.append(
                {
                    "role": "tool",
                    "content": text,
                    "reasoning_content": None,
                    "tool_calls": None,
                    "tool_call_id": str(tc_id),
                    "name": str(fn_name),
                }
            )

    if not any(m["role"] == "user" for m in clean):
        return None
    while clean and clean[-1]["role"] != "assistant":
        clean.pop()
    if not clean or clean[-1]["role"] != "assistant":
        return None
    if not (clean[-1]["content"].strip() or clean[-1]["tool_calls"]):
        return None
    return clean


def _is_clean_agent_trajectory(
    msgs: list[dict[str, Any]],
    *,
    max_turn_chars: int = 2400,
    max_mean_chars: float = 1100.0,
    min_tool_turns: int = 2,
    require_turn1_tool_call: bool = False,
) -> bool:
    """Enforce crisp thoughts, real tool calls, and ZERO fake bracket narration."""
    thought_lens: list[int] = []
    tool_turns = 0
    first_asst_seen = False

    asst_indices = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
    if not asst_indices:
        return False
    last_asst_idx = asst_indices[-1]

    for i in asst_indices:
        m = msgs[i]
        content = (m.get("content") or "").strip()
        tcs = m.get("tool_calls") or []
        rc = m.get("reasoning_content")

        if _FAKE_BRACKET_RE.search(content):
            return False

        if not first_asst_seen:
            first_asst_seen = True
            if require_turn1_tool_call and not tcs:
                return False

        if tcs:
            tool_turns += 1
        elif i < last_asst_idx:
            # Intermediate assistant turn with NO tool calls that passively narrates intent
            if _PASSIVE_PROMISE_RE.search(content):
                return False

        if rc:
            n = len(rc)
            if n > max_turn_chars:
                return False
            thought_lens.append(n)

    if tool_turns < min_tool_turns:
        return False
    if not thought_lens:
        return False
    if (sum(thought_lens) / len(thought_lens)) > max_mean_chars:
        return False
    return True


def _pick_effort(rng: random.Random, null_prob: float = 0.55) -> str | None:
    return None if rng.random() < null_prob else "medium"


def _wrap_longctx_opencode(
    msgs: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    rng: random.Random,
    target_sys_chars: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Augment a real resolved Open-SWE trajectory with realistic 16K-40K char OpenCode prompt."""
    new_msgs = [dict(m) for m in msgs]
    if new_msgs and new_msgs[0]["role"] == "system":
        orig_sys = new_msgs[0].get("content") or ""
        new_msgs[0]["content"] = build_realistic_opencode_system_prompt(
            orig_sys, rng, target_chars=target_sys_chars
        )
    else:
        sys_msg = {
            "role": "system",
            "content": build_realistic_opencode_system_prompt("", rng, target_chars=target_sys_chars),
            "reasoning_content": None,
            "tool_calls": None,
            "tool_call_id": None,
            "name": None,
        }
        new_msgs.insert(0, sys_msg)

    new_tools = merge_with_opencode_tools(tools, rng, min_total_tools=rng.randint(11, 13))
    return new_msgs, new_tools


def _slice_turn1_to_k(
    msgs: list[dict[str, Any]],
    max_asst_turns: int,
) -> list[dict[str, Any]] | None:
    """Take a clean prefix of a real trajectory ending on an assistant tool-call turn."""
    asst_idxs = [i for i, m in enumerate(msgs) if m["role"] == "assistant" and m.get("tool_calls")]
    if not asst_idxs:
        return None
    k = min(max_asst_turns, len(asst_idxs))
    end_idx = asst_idxs[k - 1]
    return [dict(m) for m in msgs[: end_idx + 1]]


def build_v3_datasets(
    out_dir: Path,
    v2_dir: Path,
    template_path: Path,
    *,
    seed: int = 137,
    max_tokens: int = 24576,
    # Track 1: Multi-language Open-SWE-Traces (natural long-context multi-turn)
    t1_sft_opencode: int = 380,
    t1_sft_claudecode: int = 160,
    t1_sft_openhands: int = 110,
    t1_sft_sweagent: int = 90,
    t1_opd_swe_total: int = 280,
    # Track 2: 14K-23K OpenCode Long-Context Grounding (strictly disjoint instances!)
    t2_sft_opencode_longctx: int = 240,
    t2_opd_opencode_longctx: int = 110,
    # Track 3: Reused v2 verified concise coding + epistemic honesty anchor
    t3_sft_coding: int = 150,
    t3_opd_coding: int = 60,
) -> dict[str, Any]:
    """Build v3 long-context SFT & OPD parquets (CPU-only, zero overlap, 24K context)."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    validator = Gemma4TemplateValidator(template_path)

    sft_rows: list[dict[str, Any]] = []
    opd_rows: list[dict[str, Any]] = []
    used_instances: set[str] = set()
    lang_counts_sft: Counter[str] = Counter()
    lang_counts_opd: Counter[str] = Counter()

    # ------------------------------------------------------------------
    # Track 1 + Track 2 from nvidia/Open-SWE-Traces v2.0 (ALL languages!)
    # ------------------------------------------------------------------
    harness_cfg = [
        ("opencode", t1_sft_opencode, t1_opd_swe_total // 2, t2_sft_opencode_longctx, t2_opd_opencode_longctx),
        ("claudecode", t1_sft_claudecode, t1_opd_swe_total // 4, 0, 0),
        ("openhands", t1_sft_openhands, t1_opd_swe_total // 8, 0, 0),
        ("sweagent", t1_sft_sweagent, t1_opd_swe_total // 8, 0, 0),
    ]

    for harness, target_t1_sft, target_t1_opd, target_t2_sft, target_t2_opd in harness_cfg:
        print(
            f"[data_v3] Streaming nvidia/Open-SWE-Traces v2.0 split={harness} "
            f"(targets: t1_sft={target_t1_sft}, t1_opd={target_t1_opd}, "
            f"t2_sft={target_t2_sft}, t2_opd={target_t2_opd})...",
            flush=True,
        )
        stream = load_dataset("nvidia/Open-SWE-Traces", "v2.0", split=harness, streaming=True)
        got_t1_sft = 0
        got_t1_opd = 0
        got_t2_sft = 0
        got_t2_opd = 0
        scanned = 0
        total_needed = target_t1_sft + target_t1_opd + target_t2_sft + target_t2_opd
        max_scan = max(6000, total_needed * 18)

        for row in stream:
            if (
                got_t1_sft >= target_t1_sft
                and got_t1_opd >= target_t1_opd
                and got_t2_sft >= target_t2_sft
                and got_t2_opd >= target_t2_opd
            ):
                break
            scanned += 1
            if scanned > max_scan:
                break
            if int(row.get("resolved") or 0) != 1:
                continue

            inst_id = str(row.get("instance_id") or row.get("trajectory_id") or f"{harness}_{scanned}")
            if inst_id in used_instances:
                continue

            lang = str(row.get("language") or "unknown").lower()
            tools = normalize_tools(row.get("tools"))
            if not tools:
                continue
            msgs = normalize_open_swe_messages_v3(row.get("messages") or [])
            if not msgs:
                continue
            if not _is_clean_agent_trajectory(
                msgs,
                max_turn_chars=2400,
                max_mean_chars=1100.0,
                min_tool_turns=2,
                require_turn1_tool_call=False,
            ):
                continue

            # Track 2 SFT: 14K-23K OpenCode Long-Context Grounding (requires immediate Turn-1 tool call!)
            if got_t2_sft < target_t2_sft and _is_clean_agent_trajectory(
                msgs,
                max_turn_chars=2400,
                max_mean_chars=1100.0,
                min_tool_turns=1,
                require_turn1_tool_call=True,
            ):
                # Vary realistic OpenCode system prompt size across 20K..46K chars (~10K..22K prompt tokens with 12 tools)
                target_sys_chars = rng.choice([22000, 30000, 38000, 46000])
                aug_msgs, aug_tools = _wrap_longctx_opencode(msgs, tools, rng, target_sys_chars=target_sys_chars)
                effort = _pick_effort(rng, null_prob=0.70)
                n_tok = validator.token_length(aug_msgs, aug_tools, effort)
                # If full trajectory exceeds max_tokens with the huge OpenCode prompt, cleanly slice first 2-4 tool turns
                if n_tok is None or n_tok > max_tokens:
                    for k_turns in (4, 3, 2, 1):
                        sliced_aug = _slice_turn1_to_k(aug_msgs, max_asst_turns=k_turns)
                        if sliced_aug is None:
                            continue
                        n_tok = validator.token_length(sliced_aug, aug_tools, effort)
                        if n_tok is not None and 6000 <= n_tok <= max_tokens:
                            aug_msgs = sliced_aug
                            break
                    else:
                        n_tok = None

                if n_tok is not None and 6000 <= n_tok <= max_tokens:
                    sft_rows.append(
                        {
                            "messages": aug_msgs,
                            "tools": json.dumps(aug_tools, ensure_ascii=False),
                            "reasoning_effort": effort,
                            "source": f"opencode_longctx_grounding_{harness}",
                            "instance_id": inst_id,
                            "token_len": n_tok,
                        }
                    )
                    used_instances.add(inst_id)
                    lang_counts_sft[lang] += 1
                    got_t2_sft += 1
                    continue

            # Track 2 OPD: 14K-23K OpenCode Long-Context Privileged Reverse-KL Grounding
            if got_t2_opd < target_t2_opd and _is_clean_agent_trajectory(
                msgs,
                max_turn_chars=2400,
                max_mean_chars=1100.0,
                min_tool_turns=1,
                require_turn1_tool_call=True,
            ):
                patch = _extract_reference_patch(row.get("metadata"))
                if patch and len(patch) <= 6000:
                    target_sys_chars = rng.choice([24000, 34000, 44000])
                    aug_msgs, aug_tools = _wrap_longctx_opencode(msgs, tools, rng, target_sys_chars=target_sys_chars)
                    effort = _pick_effort(rng, null_prob=0.70)
                    # Prefer critical edit/error-recovery slice, else first 2-3 tool turns
                    crit = _find_critical_slice_end(aug_msgs)
                    candidates_slices: list[tuple[list[dict[str, Any]], float]] = []
                    if crit is not None:
                        end_idx, conf = crit
                        candidates_slices.append((aug_msgs[: end_idx + 1], float(conf)))
                    for k_turns in (3, 2, 1):
                        sl = _slice_turn1_to_k(aug_msgs, max_asst_turns=k_turns)
                        if sl is not None:
                            candidates_slices.append((sl, 0.95))

                    hint = OPD_HINT_TEMPLATE.format(solution=patch)
                    added_t2_opd = False
                    for sl_msgs, conf in candidates_slices:
                        if not sl_msgs[-1].get("reasoning_content"):
                            continue
                        teacher_msgs = _inject_hint_last_user(sl_msgs, hint)
                        s_tok = validator.token_length(sl_msgs, aug_tools, effort)
                        t_tok = validator.token_length(teacher_msgs, aug_tools, effort)
                        if s_tok is not None and t_tok is not None and 6000 <= s_tok < t_tok <= max_tokens:
                            opd_rows.append(
                                {
                                    "messages": sl_msgs,
                                    "tools": json.dumps(aug_tools, ensure_ascii=False),
                                    "reasoning_effort": effort,
                                    "solution": patch,
                                    "confidence": conf,
                                    "source": f"opencode_longctx_opd_{harness}",
                                    "instance_id": inst_id,
                                    "token_len": t_tok,
                                }
                            )
                            used_instances.add(inst_id)
                            lang_counts_opd[lang] += 1
                            got_t2_opd += 1
                            added_t2_opd = True
                            break
                    if added_t2_opd:
                        continue

            # Track 1 SFT: Natural Multi-Language Long-Context SWE Trajectories (up to 24,576 tokens)
            if got_t1_sft < target_t1_sft:
                effort = _pick_effort(rng, null_prob=0.50)
                n_tok = validator.token_length(msgs, tools, effort)
                if n_tok is not None and 500 <= n_tok <= max_tokens:
                    sft_rows.append(
                        {
                            "messages": msgs,
                            "tools": json.dumps(tools, ensure_ascii=False),
                            "reasoning_effort": effort,
                            "source": f"open_swe_v3_{harness}",
                            "instance_id": inst_id,
                            "token_len": n_tok,
                        }
                    )
                    used_instances.add(inst_id)
                    lang_counts_sft[lang] += 1
                    got_t1_sft += 1
                    continue

            # Track 1 OPD: Natural Multi-Language Error-Recovery / Patch-Edit Slices (up to 24,576 tokens)
            if got_t1_opd < target_t1_opd:
                patch = _extract_reference_patch(row.get("metadata"))
                if not patch or len(patch) > 6500:
                    continue
                crit = _find_critical_slice_end(msgs)
                if crit is None:
                    continue
                end_idx, conf = crit
                sliced = msgs[: end_idx + 1]
                if not sliced[-1].get("reasoning_content"):
                    continue
                effort = _pick_effort(rng, null_prob=0.50)
                hint = OPD_HINT_TEMPLATE.format(solution=patch)
                teacher_msgs = _inject_hint_last_user(sliced, hint)
                s_tok = validator.token_length(sliced, tools, effort)
                t_tok = validator.token_length(teacher_msgs, tools, effort)
                if s_tok is not None and t_tok is not None and 450 <= s_tok < t_tok <= max_tokens:
                    opd_rows.append(
                        {
                            "messages": sliced,
                            "tools": json.dumps(tools, ensure_ascii=False),
                            "reasoning_effort": effort,
                            "solution": patch,
                            "confidence": float(conf),
                            "source": f"open_swe_v3_opd_{harness}",
                            "instance_id": inst_id,
                            "token_len": t_tok,
                        }
                    )
                    used_instances.add(inst_id)
                    lang_counts_opd[lang] += 1
                    got_t1_opd += 1

        print(
            f"[data_v3]   harness={harness}: scanned={scanned} | "
            f"t1_sft={got_t1_sft}/{target_t1_sft}, t1_opd={got_t1_opd}/{target_t1_opd}, "
            f"t2_sft={got_t2_sft}/{target_t2_sft}, t2_opd={got_t2_opd}/{target_t2_opd}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Track 3: Reuse v2 Sandbox-Verified Concise Coding + Epistemic Honesty Anchor
    # ------------------------------------------------------------------
    v2_sft_path = v2_dir / "sft" / "train.parquet"
    v2_opd_path = v2_dir / "opd" / "train.parquet"
    t3_sft_added = 0
    t3_eh_added = 0
    t3_opd_added = 0

    if v2_sft_path.exists():
        v2_sft = Dataset.from_parquet(str(v2_sft_path)).to_list()
        v2_coding = [r for r in v2_sft if str(r.get("source", "")).startswith("star_concise_")]
        v2_eh = [r for r in v2_sft if r.get("source") == "epistemic_honesty_concise"]
        rng.shuffle(v2_coding)
        for idx, r in enumerate(v2_coding[:t3_sft_coding]):
            effort = _pick_effort(rng, null_prob=0.50)
            n_tok = validator.token_length(r["messages"], None, effort)
            if n_tok is not None and n_tok <= max_tokens:
                sft_rows.append(
                    {
                        "messages": r["messages"],
                        "tools": None,
                        "reasoning_effort": effort,
                        "source": r["source"],
                        "instance_id": f"v2_star_sft_{idx}",
                        "token_len": n_tok,
                    }
                )
                t3_sft_added += 1
        for idx, r in enumerate(v2_eh):
            effort = _pick_effort(rng, null_prob=0.50)
            n_tok = validator.token_length(r["messages"], None, effort)
            if n_tok is not None and n_tok <= max_tokens:
                sft_rows.append(
                    {
                        "messages": r["messages"],
                        "tools": None,
                        "reasoning_effort": effort,
                        "source": "epistemic_honesty_concise",
                        "instance_id": f"v2_eh_{idx}",
                        "token_len": n_tok,
                    }
                )
                t3_eh_added += 1

    if v2_opd_path.exists():
        v2_opd = Dataset.from_parquet(str(v2_opd_path)).to_list()
        v2_opd_coding = [r for r in v2_opd if str(r.get("source", "")).startswith("star_opd_")]
        rng.shuffle(v2_opd_coding)
        for idx, r in enumerate(v2_opd_coding[:t3_opd_coding]):
            effort = _pick_effort(rng, null_prob=0.50)
            hint = OPD_HINT_TEMPLATE.format(solution=r["solution"])
            teacher_msgs = _inject_hint_last_user(r["messages"], hint)
            t_tok = validator.token_length(teacher_msgs, None, effort)
            if t_tok is not None and t_tok <= max_tokens:
                opd_rows.append(
                    {
                        "messages": r["messages"],
                        "tools": None,
                        "reasoning_effort": effort,
                        "solution": r["solution"],
                        "confidence": float(r.get("confidence", 0.85)),
                        "source": r["source"],
                        "instance_id": f"v2_star_opd_{idx}",
                        "token_len": t_tok,
                    }
                )
                t3_opd_added += 1

    # Verify strict zero-overlap between SFT and OPD instance_ids
    sft_ids = {r["instance_id"] for r in sft_rows}
    opd_ids = {r["instance_id"] for r in opd_rows}
    overlap = sft_ids & opd_ids
    assert not overlap, f"Found SFT/OPD instance overlap: {len(overlap)}"

    # Strip helper columns before saving Halo-compatible parquets
    rng.shuffle(sft_rows)
    rng.shuffle(opd_rows)

    def _strip_sft(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "messages": r["messages"],
                "tools": r["tools"],
                "reasoning_effort": r["reasoning_effort"],
                "source": r["source"],
            }
            for r in rows
        ]

    def _strip_opd(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "messages": r["messages"],
                "tools": r["tools"],
                "reasoning_effort": r["reasoning_effort"],
                "solution": r["solution"],
                "confidence": r["confidence"],
                "source": r["source"],
            }
            for r in rows
        ]

    sft_val_n = max(32, int(len(sft_rows) * 0.05))
    sft_val = sft_rows[:sft_val_n]
    sft_train = sft_rows[sft_val_n:]
    (out_dir / "sft").mkdir(parents=True, exist_ok=True)
    Dataset.from_list(_strip_sft(sft_train)).to_parquet(str(out_dir / "sft" / "train.parquet"))
    Dataset.from_list(_strip_sft(sft_val)).to_parquet(str(out_dir / "sft" / "test.parquet"))

    opd_val_n = max(20, int(len(opd_rows) * 0.06))
    opd_val = opd_rows[:opd_val_n]
    opd_train = opd_rows[opd_val_n:]
    (out_dir / "opd").mkdir(parents=True, exist_ok=True)
    Dataset.from_list(_strip_opd(opd_train)).to_parquet(str(out_dir / "opd" / "train.parquet"))
    Dataset.from_list(_strip_opd(opd_val)).to_parquet(str(out_dir / "opd" / "test.parquet"))

    sft_toks = [r["token_len"] for r in sft_rows]
    opd_toks = [r["token_len"] for r in opd_rows]
    sft_tool_pct = round(100.0 * sum(1 for r in sft_rows if r["tools"]) / max(1, len(sft_rows)), 1)
    opd_tool_pct = round(100.0 * sum(1 for r in opd_rows if r["tools"]) / max(1, len(opd_rows)), 1)
    sft_null_effort_pct = round(100.0 * sum(1 for r in sft_rows if r["reasoning_effort"] is None) / max(1, len(sft_rows)), 1)
    opd_null_effort_pct = round(100.0 * sum(1 for r in opd_rows if r["reasoning_effort"] is None) / max(1, len(opd_rows)), 1)

    summary = {
        "sft_total": len(sft_rows),
        "sft_train": len(sft_train),
        "sft_val": len(sft_val),
        "sft_tool_pct": sft_tool_pct,
        "sft_null_effort_pct": sft_null_effort_pct,
        "sft_token_median": int(statistics.median(sft_toks)) if sft_toks else 0,
        "sft_token_p90": int(sorted(sft_toks)[int(0.9 * len(sft_toks))]) if sft_toks else 0,
        "sft_token_max": max(sft_toks) if sft_toks else 0,
        "sft_sources": dict(Counter(r["source"] for r in sft_rows)),
        "sft_languages": dict(lang_counts_sft.most_common(15)),
        "opd_total": len(opd_rows),
        "opd_train": len(opd_train),
        "opd_val": len(opd_val),
        "opd_tool_pct": opd_tool_pct,
        "opd_null_effort_pct": opd_null_effort_pct,
        "opd_token_median": int(statistics.median(opd_toks)) if opd_toks else 0,
        "opd_token_p90": int(sorted(opd_toks)[int(0.9 * len(opd_toks))]) if opd_toks else 0,
        "opd_token_max": max(opd_toks) if opd_toks else 0,
        "opd_sources": dict(Counter(r["source"] for r in opd_rows)),
        "opd_languages": dict(lang_counts_opd.most_common(15)),
        "t3_coding_sft": t3_sft_added,
        "t3_epistemic_sft": t3_eh_added,
        "t3_coding_opd": t3_opd_added,
        "zero_instance_overlap": True,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "dataset_v3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[data_v3] BUILD COMPLETE:", json.dumps(summary, indent=2), flush=True)
    return summary

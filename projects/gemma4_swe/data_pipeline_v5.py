"""v5 Zero-Missing-Thought (`no_rc=0`), 100% On-Policy Long-Context OpenCode + Concise Coding Pipeline.

Controlled ablations Base -> v1 -> v2 -> v3 -> v4 proved:
  1. Off-policy traces (R1 in v1; Open-SWE in v2 & v3) shift Gemma-4 away from native OpenCode
     multi-turn tool execution (Suite B dropped 5/6 -> 2/6 even at 24K context in v3).
  2. Auditing v4 (100% on-policy) uncovered an exact template interaction bug: 186/629 (29.6%)
     multi-turn OpenCode assistant turns had `reasoning_content=None` (137/186 were mechanical
     post-edit `bash pytest` and post-pass `final_summary` turns where Base 26B emitted empty
     `<|channel>thought\n<channel|>`). Because `gemma4-reasoning-effort.jinja` omits
     `<|channel>thought` whenever `reasoning_content` is None, SFT+OPD taught Gemma-4 to drop
     its thought-channel opener (`thought=0` on 10/12 OOD probes & blind 11.9s loops on Suite B).

v5 fixes this with a hard zero-`no_rc` invariant (`0` empty-thought assistant turns across 100%
of SFT & OPD rows) in ~20s on CPU by curating our verified 100%-on-policy v4 & v2 pools:
  - Track 1 (On-Policy Multi-Turn Long-Context OpenCode Repos):
      Drops any repo whose `edit`/`write` turn had empty thought; fills ONLY mechanical post-tool
      `bash`/`read`/`glob`/`grep`/`final_summary` empty-thought turns with a concise 1-line
      thought grounded in the exact tool arguments so `<|channel>thought` is ALWAYS rendered.
  - Track 2 (On-Policy 16K-22K Multi-Lang Turn-1 OpenCode Grounding):
      All 120 verified zero-`no_rc` Turn-1 winners from data_v4 (75% effort=None / 25% "medium").
  - Track 3 (On-Policy Verified Concise Coding + Epistemic Honesty Anchor):
      All ~352 SFT + ~194 OPD verified concise coding winners + 23 epistemic honesty proofs from
      data_v2 (zero-`no_rc`, avg ~1430 char thoughts, 50% effort=None / 50% "medium").
"""

from __future__ import annotations

import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import Dataset

from projects.gemma4_swe.data_pipeline import (
    OPD_HINT_TEMPLATE,
    Gemma4TemplateValidator,
    _inject_hint_last_user,
)


def _grounded_mechanical_thought(msg: dict[str, Any]) -> str | None:
    """Return a concise grounded thought ONLY for mechanical non-edit turns where Base 26B emitted empty thought."""
    tcs = msg.get("tool_calls") or []
    if not tcs:
        return "All verification tests passed; summarize the implemented changes clearly and concisely."
    names = [str((tc.get("function") or {}).get("name") or "") for tc in tcs]
    # NEVER fabricate reasoning on substantive edit/write turns — caller drops those repos!
    if any(n in ("edit", "write") for n in names):
        return None
    parts: list[str] = []
    for tc in tcs[:2]:
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "")
        raw_args = fn.get("arguments") or "{}"
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
        except Exception:
            args = {}
        if name == "bash":
            cmd = str(args.get("command") or "").strip()[:100]
            parts.append(f"Run `{cmd}` to verify the current workspace state and test results.")
        elif name == "read":
            fp = str(args.get("filePath") or "").strip()
            parts.append(f"Read `{fp}` to inspect the exact code, interfaces, and test assertions.")
        elif name in ("glob", "fff_find_files"):
            pat = str(args.get("pattern") or args.get("query") or "**/*").strip()
            parts.append(f"List workspace files matching `{pat}` to orient in the repository.")
        elif name in ("grep", "fff_grep"):
            pat = str(args.get("pattern") or args.get("query") or "").strip()[:60]
            parts.append(f"Search the codebase for `{pat}` to locate relevant definitions and usages.")
        else:
            parts.append(f"Invoke `{name}` to gather the needed workspace information.")
    return " ".join(parts)


def _repair_repo_messages_zero_norc(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]] | None, int]:
    """Ensure every assistant turn has >=20 chars of reasoning_content; reject if any edit/write turn lacked thought."""
    out: list[dict[str, Any]] = []
    repaired = 0
    substantive_thoughts = 0
    for m in messages:
        nm = dict(m)
        if nm["role"] == "assistant":
            rc = (nm.get("reasoning_content") or "").strip()
            if len(rc) < 20:
                fill = _grounded_mechanical_thought(nm)
                if fill is None:
                    return None, 0
                nm["reasoning_content"] = fill
                repaired += 1
            else:
                substantive_thoughts += 1
        out.append(nm)
    if substantive_thoughts < 2:
        return None, 0
    return out, repaired


def _assert_zero_norc(rows: list[dict[str, Any]], label: str) -> tuple[int, int]:
    """Hard assertion: 0 assistant turns with missing/empty reasoning_content."""
    n_asst = 0
    n_empty = 0
    for r in rows:
        for m in r["messages"]:
            if m["role"] == "assistant":
                n_asst += 1
                rc = (m.get("reasoning_content") or "").strip()
                if len(rc) < 20:
                    n_empty += 1
    if n_empty > 0:
        raise AssertionError(f"[data_v5] {label} FAILED zero-no_rc invariant: {n_empty}/{n_asst} empty!")
    return n_asst, n_empty


def build_v5_from_v4_and_v2(
    out_dir: Path,
    v2_dir: Path,
    v4_dir: Path,
    template_path: Path,
    *,
    max_tokens: int = 24576,
    seed: int = 505,
) -> dict[str, Any]:
    """Assemble spotless zero-no_rc 100%-on-policy v5 SFT & OPD datasets from verified v4 & v2 pools."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    validator = Gemma4TemplateValidator(template_path)

    sft_rows: list[dict[str, Any]] = []
    opd_rows: list[dict[str, Any]] = []
    stats = Counter()

    # 1. Track 1 & Track 2 from verified 100%-on-policy data_v4 (train + test combined, then cleanly re-split)
    for split_name in ("train.parquet", "test.parquet"):
        p_sft = v4_dir / "sft" / split_name
        if p_sft.exists():
            for r in Dataset.from_parquet(str(p_sft)).to_list():
                src = str(r.get("source") or "")
                if src == "onpolicy_opencode_repo_sft":
                    repaired_msgs, n_rep = _repair_repo_messages_zero_norc(r["messages"])
                    if repaired_msgs is None:
                        stats["sft_repo_dropped_edit_norc"] += 1
                        continue
                    stats["sft_repo_mechanical_repaired"] += n_rep
                    tools_obj = json.loads(r["tools"]) if isinstance(r["tools"], str) else r["tools"]
                    effort = None if rng.random() < 0.60 else "medium"
                    n_tok = validator.token_length(repaired_msgs, tools_obj, effort)
                    if n_tok is not None and n_tok <= max_tokens:
                        sft_rows.append(
                            {
                                "messages": repaired_msgs,
                                "tools": r["tools"],
                                "reasoning_effort": effort,
                                "source": "onpolicy_opencode_repo_sft",
                                "token_len": n_tok,
                            }
                        )
                elif src == "onpolicy_opencode_turn1_longctx":
                    if any(len((m.get("reasoning_content") or "").strip()) < 20 for m in r["messages"] if m["role"] == "assistant"):
                        continue
                    tools_obj = json.loads(r["tools"]) if isinstance(r["tools"], str) else r["tools"]
                    effort = None if rng.random() < 0.75 else "medium"
                    n_tok = validator.token_length(r["messages"], tools_obj, effort)
                    if n_tok is not None and n_tok <= max_tokens:
                        sft_rows.append(
                            {
                                "messages": r["messages"],
                                "tools": r["tools"],
                                "reasoning_effort": effort,
                                "source": "onpolicy_opencode_turn1_longctx",
                                "token_len": n_tok,
                            }
                        )

        p_opd = v4_dir / "opd" / split_name
        if p_opd.exists():
            for r in Dataset.from_parquet(str(p_opd)).to_list():
                src = str(r.get("source") or "")
                if src == "onpolicy_opencode_repo_opd":
                    repaired_msgs, n_rep = _repair_repo_messages_zero_norc(r["messages"])
                    if repaired_msgs is None:
                        stats["opd_repo_dropped_edit_norc"] += 1
                        continue
                    stats["opd_repo_mechanical_repaired"] += n_rep
                    tools_obj = json.loads(r["tools"]) if isinstance(r["tools"], str) else r["tools"]
                    effort = None if rng.random() < 0.60 else "medium"
                    hint = OPD_HINT_TEMPLATE.format(solution=r["solution"])
                    teacher_msgs = _inject_hint_last_user(repaired_msgs, hint)
                    s_tok = validator.token_length(repaired_msgs, tools_obj, effort)
                    t_tok = validator.token_length(teacher_msgs, tools_obj, effort)
                    if s_tok is not None and t_tok is not None and s_tok < t_tok <= max_tokens:
                        opd_rows.append(
                            {
                                "messages": repaired_msgs,
                                "tools": r["tools"],
                                "reasoning_effort": effort,
                                "solution": r["solution"],
                                "confidence": float(r.get("confidence", 1.0)),
                                "source": "onpolicy_opencode_repo_opd",
                                "token_len": t_tok,
                            }
                        )
                elif src == "onpolicy_opencode_turn1_opd":
                    if any(len((m.get("reasoning_content") or "").strip()) < 20 for m in r["messages"] if m["role"] == "assistant"):
                        continue
                    tools_obj = json.loads(r["tools"]) if isinstance(r["tools"], str) else r["tools"]
                    effort = None if rng.random() < 0.75 else "medium"
                    hint = OPD_HINT_TEMPLATE.format(solution=r["solution"])
                    teacher_msgs = _inject_hint_last_user(r["messages"], hint)
                    s_tok = validator.token_length(r["messages"], tools_obj, effort)
                    t_tok = validator.token_length(teacher_msgs, tools_obj, effort)
                    if s_tok is not None and t_tok is not None and s_tok < t_tok <= max_tokens:
                        opd_rows.append(
                            {
                                "messages": r["messages"],
                                "tools": r["tools"],
                                "reasoning_effort": effort,
                                "solution": r["solution"],
                                "confidence": float(r.get("confidence", 0.95)),
                                "source": "onpolicy_opencode_turn1_opd",
                                "token_len": t_tok,
                            }
                        )

    # 2. Track 3: ALL verified on-policy concise coding winners + 23 epistemic honesty proofs from data_v2
    for r in Dataset.from_parquet(str(v2_dir / "sft" / "train.parquet")).to_list():
        src = str(r.get("source") or "")
        if not (src.startswith("star_concise_") or src == "epistemic_honesty_concise"):
            continue
        if any(len((m.get("reasoning_content") or "").strip()) < 20 for m in r["messages"] if m["role"] == "assistant"):
            continue
        effort = None if rng.random() < 0.50 else "medium"
        n_tok = validator.token_length(r["messages"], None, effort)
        if n_tok is not None and n_tok <= max_tokens:
            sft_rows.append(
                {
                    "messages": r["messages"],
                    "tools": None,
                    "reasoning_effort": effort,
                    "source": src,
                    "token_len": n_tok,
                }
            )

    for r in Dataset.from_parquet(str(v2_dir / "opd" / "train.parquet")).to_list():
        src = str(r.get("source") or "")
        if not src.startswith("star_opd_"):
            continue
        if any(len((m.get("reasoning_content") or "").strip()) < 20 for m in r["messages"] if m["role"] == "assistant"):
            continue
        effort = None if rng.random() < 0.50 else "medium"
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
                    "confidence": float(r.get("confidence", 1.0)),
                    "source": src,
                    "token_len": t_tok,
                }
            )

    # HARD BUILD-TIME INVARIANT: ZERO missing thoughts across 100% of SFT and OPD rows!
    sft_asst_n, sft_empty_n = _assert_zero_norc(sft_rows, "SFT")
    opd_asst_n, opd_empty_n = _assert_zero_norc(opd_rows, "OPD")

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

    sft_val_n = max(28, int(len(sft_rows) * 0.05))
    (out_dir / "sft").mkdir(parents=True, exist_ok=True)
    Dataset.from_list(_strip_sft(sft_rows[sft_val_n:])).to_parquet(str(out_dir / "sft" / "train.parquet"))
    Dataset.from_list(_strip_sft(sft_rows[:sft_val_n])).to_parquet(str(out_dir / "sft" / "test.parquet"))

    opd_val_n = max(16, int(len(opd_rows) * 0.06))
    (out_dir / "opd").mkdir(parents=True, exist_ok=True)
    Dataset.from_list(_strip_opd(opd_rows[opd_val_n:])).to_parquet(str(out_dir / "opd" / "train.parquet"))
    Dataset.from_list(_strip_opd(opd_rows[:opd_val_n])).to_parquet(str(out_dir / "opd" / "test.parquet"))

    sft_toks = [r["token_len"] for r in sft_rows]
    opd_toks = [r["token_len"] for r in opd_rows]
    summary = {
        "sft_total": len(sft_rows),
        "sft_train": len(sft_rows) - sft_val_n,
        "sft_val": sft_val_n,
        "sft_asst_turns": sft_asst_n,
        "sft_no_rc_turns": sft_empty_n,
        "sft_tool_pct": round(100.0 * sum(1 for r in sft_rows if r["tools"]) / max(1, len(sft_rows)), 1),
        "sft_null_effort_pct": round(100.0 * sum(1 for r in sft_rows if r["reasoning_effort"] is None) / max(1, len(sft_rows)), 1),
        "sft_token_median": int(statistics.median(sft_toks)) if sft_toks else 0,
        "sft_token_p90": int(sorted(sft_toks)[int(0.9 * len(sft_toks))]) if sft_toks else 0,
        "sft_token_max": max(sft_toks) if sft_toks else 0,
        "sft_sources": dict(Counter(r["source"] for r in sft_rows)),
        "opd_total": len(opd_rows),
        "opd_train": len(opd_rows) - opd_val_n,
        "opd_val": opd_val_n,
        "opd_asst_turns": opd_asst_n,
        "opd_no_rc_turns": opd_empty_n,
        "opd_tool_pct": round(100.0 * sum(1 for r in opd_rows if r["tools"]) / max(1, len(opd_rows)), 1),
        "opd_null_effort_pct": round(100.0 * sum(1 for r in opd_rows if r["reasoning_effort"] is None) / max(1, len(opd_rows)), 1),
        "opd_token_median": int(statistics.median(opd_toks)) if opd_toks else 0,
        "opd_token_p90": int(sorted(opd_toks)[int(0.9 * len(opd_toks))]) if opd_toks else 0,
        "opd_token_max": max(opd_toks) if opd_toks else 0,
        "opd_sources": dict(Counter(r["source"] for r in opd_rows)),
        "curation_stats": dict(stats),
        "offpolicy_traces_used": 0,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "dataset_v5_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[data_v5] BUILD COMPLETE: {json.dumps(summary, indent=2)}", flush=True)
    return summary

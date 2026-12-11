"""v6 Effort-Calibrated, Zero-Missing-Thought (`no_rc=0`), 100% On-Policy Long-Context OpenCode + Concise Coding Pipeline.

Controlled ablations Base -> v1 -> v2 -> v3 -> v4 -> v5 proved the exact mechanism for winning BOTH
real-world OpenCode long-context sessions (`reasoning_effort=None`) AND deep coding/SWE benchmarks
(`reasoning_effort="medium"`):

  1. v2 (`LoRA r=64`, `lr=5e-5 -> 3e-5`, 100% `effort="medium"` with all 372 SFT + 205 OPD concise
     coding rows) crossed the concise-thought phase transition cleanly: 0/12 OOD truncations,
     9/12 OOD (75.0%), 5/12 Live 12 Repos, 38/80 BigCodeBench (47.5%), 30/40 GSM8K, 14/20 IFEval.
     Its only weakness was Suite B Long-Context OpenCode Repos (2/6 vs Base 5/6) because it had
     zero long-context on-policy OpenCode repos and relied on off-policy Open-SWE-Traces.
  2. v5 (`no_rc=0`, 100% on-policy Track 1+2 OpenCode repos + Halo Privileged Reverse-KL OPD)
     beat Base 26B on `eval_opencode_real` (78.1% vs 74.9%, jumping Suite B 1/6 -> 4/6 [pub 5/6]
     and Live 12 Repos 1/12 -> 4/12 from Stage-2 OPD alone!).
     Its only weakness was under-training `effort="medium"` (half the concise coding rows + half
     the LoRA rank `r=32` + lower LR `3.5e-5`), leaving 6/12 OOD truncations at 18K-29K chars.

v6 unifies BOTH wins cleanly with ZERO off-policy traces and a hard `no_rc == 0` invariant:
  - Track 1 (On-Policy Multi-Turn Long-Context OpenCode Repos, `no_rc=0`):
      65% `effort=None` (real OpenCode / Suite B) + 35% `effort="medium"` (Live 12 Repos).
  - Track 2 (On-Policy 16K-22K Multi-Lang Turn-1 OpenCode Grounding, `no_rc=0`):
      80% `effort=None` + 20% `effort="medium"`.
  - Track 3 (FULL On-Policy Verified Concise Coding + Epistemic Honesty Anchor, `no_rc=0`):
      100% of ALL ~352 SFT + ~194 OPD `star_concise` + 23 `epistemic_honesty` rows at `effort="medium"`
      (restoring 100% of v2's concise-thought phase transition for OOD & BigCodeBench), PLUS a
      curated 35% copy (~125 SFT + ~68 OPD cleanest shortest winners + 12 epistemic honesty) at
      `effort=None` so `effort=None` also keeps 30+/40 GSM8K & 14/20 IFEval without over-compressing
      multi-turn OpenCode debugging.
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
from projects.gemma4_swe.data_pipeline_v5 import (
    _assert_zero_norc,
    _repair_repo_messages_zero_norc,
)


def _asst_thought_len(messages: list[dict[str, Any]]) -> int:
    return sum(len((m.get("reasoning_content") or "").strip()) for m in messages if m["role"] == "assistant")


def build_v6_from_v4_and_v2(
    out_dir: Path,
    v2_dir: Path,
    v4_dir: Path,
    template_path: Path,
    *,
    max_tokens: int = 24576,
    seed: int = 606,
) -> dict[str, Any]:
    """Assemble effort-calibrated, zero-no_rc, 100%-on-policy v6 SFT & OPD datasets."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    validator = Gemma4TemplateValidator(template_path)

    sft_rows: list[dict[str, Any]] = []
    opd_rows: list[dict[str, Any]] = []
    stats = Counter()

    # 1. Track 1 & Track 2 from verified 100%-on-policy data_v4 (zero-no_rc repaired)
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
                    effort = None if rng.random() < 0.65 else "medium"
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
                    effort = None if rng.random() < 0.80 else "medium"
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
                    effort = None if rng.random() < 0.65 else "medium"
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
                    effort = None if rng.random() < 0.80 else "medium"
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

    # 2. Track 3 SFT: 100% of ALL verified concise coding + epistemic honesty at `effort="medium"`
    #    PLUS curated 35% shortest/cleanest copy at `effort=None` for GSM8K/IFEval conciseness.
    v2_sft_coding: list[dict[str, Any]] = []
    v2_sft_epistemic: list[dict[str, Any]] = []
    for r in Dataset.from_parquet(str(v2_dir / "sft" / "train.parquet")).to_list():
        src = str(r.get("source") or "")
        if any(len((m.get("reasoning_content") or "").strip()) < 20 for m in r["messages"] if m["role"] == "assistant"):
            continue
        if src.startswith("star_concise_"):
            v2_sft_coding.append(r)
        elif src == "epistemic_honesty_concise":
            v2_sft_epistemic.append(r)

    # 100% at effort="medium"
    for r in v2_sft_coding + v2_sft_epistemic:
        n_tok = validator.token_length(r["messages"], None, "medium")
        if n_tok is not None and n_tok <= max_tokens:
            sft_rows.append(
                {
                    "messages": r["messages"],
                    "tools": None,
                    "reasoning_effort": "medium",
                    "source": str(r["source"]),
                    "token_len": n_tok,
                }
            )

    # 35% cleanest/concisest copy at effort=None
    v2_sft_coding_sorted = sorted(v2_sft_coding, key=lambda x: _asst_thought_len(x["messages"]))
    n_null_coding = int(len(v2_sft_coding_sorted) * 0.35)
    for r in v2_sft_coding_sorted[:n_null_coding] + v2_sft_epistemic[:12]:
        n_tok = validator.token_length(r["messages"], None, None)
        if n_tok is not None and n_tok <= max_tokens:
            sft_rows.append(
                {
                    "messages": r["messages"],
                    "tools": None,
                    "reasoning_effort": None,
                    "source": f"{r['source']}_null_effort",
                    "token_len": n_tok,
                }
            )

    # 3. Track 3 OPD: 100% of ALL verified star_opd at `effort="medium"` + 35% cleanest copy at `effort=None`
    v2_opd_coding: list[dict[str, Any]] = []
    for r in Dataset.from_parquet(str(v2_dir / "opd" / "train.parquet")).to_list():
        src = str(r.get("source") or "")
        if not src.startswith("star_opd_"):
            continue
        if any(len((m.get("reasoning_content") or "").strip()) < 20 for m in r["messages"] if m["role"] == "assistant"):
            continue
        v2_opd_coding.append(r)

    for r in v2_opd_coding:
        hint = OPD_HINT_TEMPLATE.format(solution=r["solution"])
        teacher_msgs = _inject_hint_last_user(r["messages"], hint)
        t_tok = validator.token_length(teacher_msgs, None, "medium")
        if t_tok is not None and t_tok <= max_tokens:
            opd_rows.append(
                {
                    "messages": r["messages"],
                    "tools": None,
                    "reasoning_effort": "medium",
                    "solution": r["solution"],
                    "confidence": float(r.get("confidence", 1.0)),
                    "source": str(r["source"]),
                    "token_len": t_tok,
                }
            )

    v2_opd_coding_sorted = sorted(v2_opd_coding, key=lambda x: _asst_thought_len(x["messages"]))
    n_null_opd = int(len(v2_opd_coding_sorted) * 0.35)
    for r in v2_opd_coding_sorted[:n_null_opd]:
        hint = OPD_HINT_TEMPLATE.format(solution=r["solution"])
        teacher_msgs = _inject_hint_last_user(r["messages"], hint)
        t_tok = validator.token_length(teacher_msgs, None, None)
        if t_tok is not None and t_tok <= max_tokens:
            opd_rows.append(
                {
                    "messages": r["messages"],
                    "tools": None,
                    "reasoning_effort": None,
                    "solution": r["solution"],
                    "confidence": float(r.get("confidence", 1.0)),
                    "source": f"{r['source']}_null_effort",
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

    sft_val_n = max(32, int(len(sft_rows) * 0.05))
    (out_dir / "sft").mkdir(parents=True, exist_ok=True)
    Dataset.from_list(_strip_sft(sft_rows[sft_val_n:])).to_parquet(str(out_dir / "sft" / "train.parquet"))
    Dataset.from_list(_strip_sft(sft_rows[:sft_val_n])).to_parquet(str(out_dir / "sft" / "test.parquet"))

    opd_val_n = max(18, int(len(opd_rows) * 0.06))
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
        "sft_medium_effort_count": sum(1 for r in sft_rows if r["reasoning_effort"] == "medium"),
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
        "opd_medium_effort_count": sum(1 for r in opd_rows if r["reasoning_effort"] == "medium"),
        "opd_token_median": int(statistics.median(opd_toks)) if opd_toks else 0,
        "opd_token_p90": int(sorted(opd_toks)[int(0.9 * len(opd_toks))]) if opd_toks else 0,
        "opd_token_max": max(opd_toks) if opd_toks else 0,
        "opd_sources": dict(Counter(r["source"] for r in opd_rows)),
        "curation_stats": dict(stats),
        "offpolicy_traces_used": 0,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "dataset_v6_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[data_v6] BUILD COMPLETE: {json.dumps(summary, indent=2)}", flush=True)
    return summary

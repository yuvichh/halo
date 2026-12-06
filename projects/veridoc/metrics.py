"""Deterministic ground-truth metrics and verifier-aligned reward scoring."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from projects.veridoc.schema import norm_key, norm_text, to_decimal
from projects.veridoc.verifier import VerificationResult, verify_extraction


@dataclass
class EvalScore:
    """Per-document deterministic evaluation breakdown."""

    strict_json: bool
    schema_ok: bool
    invariants_ok: bool
    invariants_checked: int
    invariants_passed: int
    totals_exact: bool
    totals_acc: float
    row_cell_f1: float
    numeric_exact_acc: float
    metadata_acc: float
    verified_exact_match: bool
    composite_reward: float
    verification: VerificationResult


def _values_equal(pred: Any, gold: Any) -> bool:
    dp = to_decimal(pred)
    dg = to_decimal(gold)
    if dg is not None:
        if dp is None:
            return False
        tol = max(Decimal("0.01"), min(abs(dg) * Decimal("0.0005"), Decimal("0.50")))
        return abs(dp - dg) <= tol
    return norm_text(pred) == norm_text(gold)


def _row_similarity(pred_row: list[Any], gold_row: list[Any]) -> float:
    width = max(len(pred_row), len(gold_row), 1)
    matches = 0
    for p, g in zip(pred_row, gold_row):
        if _values_equal(p, g):
            matches += 1
    return matches / width


def _score_rows(pred_rows: list[list[Any]], gold_rows: list[list[Any]]) -> tuple[float, int, int]:
    """Order-robust greedy row matching returning (cell_f1, numeric_hits, numeric_total)."""
    if not gold_rows and not pred_rows:
        return 1.0, 0, 0
    if not gold_rows or not pred_rows:
        gold_nums = sum(1 for r in gold_rows for c in r if to_decimal(c) is not None)
        return 0.0, 0, gold_nums

    # Greedy best-pair matching between predicted rows and gold rows
    pairs: list[tuple[float, int, int]] = []
    for gi, gr in enumerate(gold_rows):
        for pi, pr in enumerate(pred_rows):
            pairs.append((_row_similarity(pr, gr), gi, pi))
    pairs.sort(key=lambda x: x[0], reverse=True)

    used_g: set[int] = set()
    used_p: set[int] = set()
    matched_cells = 0
    num_hits = 0

    for _, gi, pi in pairs:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        gr = gold_rows[gi]
        pr = pred_rows[pi]
        for p_val, g_val in zip(pr, gr):
            is_eq = _values_equal(p_val, g_val)
            if is_eq:
                matched_cells += 1
            if to_decimal(g_val) is not None and is_eq:
                num_hits += 1

    pred_cells = sum(len(r) for r in pred_rows)
    gold_cells = sum(len(r) for r in gold_rows)
    gold_nums = sum(1 for r in gold_rows for c in r if to_decimal(c) is not None)

    precision = matched_cells / pred_cells if pred_cells else 0.0
    recall = matched_cells / gold_cells if gold_cells else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return f1, num_hits, gold_nums


def score_extraction(
    pred_or_text: str | dict[str, Any],
    gold: dict[str, Any],
) -> EvalScore:
    """Score a predicted extraction against ground truth using purely deterministic rules."""
    ver = verify_extraction(pred_or_text, enforce_defaults=True)
    if not ver.schema_ok or ver.parsed is None:
        return EvalScore(
            strict_json=ver.strict_json,
            schema_ok=False,
            invariants_ok=False,
            invariants_checked=ver.invariants_checked,
            invariants_passed=ver.invariants_passed,
            totals_exact=False,
            totals_acc=0.0,
            row_cell_f1=0.0,
            numeric_exact_acc=0.0,
            metadata_acc=0.0,
            verified_exact_match=False,
            composite_reward=0.0,
            verification=ver,
        )

    pred = ver.parsed

    # 1. Totals exact match
    gold_totals = {norm_key(k): v for k, v in gold.get("totals", {}).items() if v is not None}
    pred_totals = {norm_key(k): v for k, v in pred.get("totals", {}).items() if v is not None}
    tot_hits = 0
    for k, gv in gold_totals.items():
        if k in pred_totals and _values_equal(pred_totals[k], gv):
            tot_hits += 1
    totals_acc = (tot_hits / len(gold_totals)) if gold_totals else 1.0
    totals_exact = (tot_hits == len(gold_totals))

    # 2. Row & numeric cell accuracy (align columns if reordered by normalized header)
    gold_cols = [norm_key(c) for c in gold.get("columns", [])]
    pred_cols = [norm_key(c) for c in pred.get("columns", [])]
    gold_rows = gold.get("rows", [])
    pred_rows = pred.get("rows", [])

    if gold_cols and pred_cols and len(pred_cols) == len(gold_cols) and pred_cols != gold_cols:
        if set(pred_cols) == set(gold_cols):
            col_map = [pred_cols.index(c) for c in gold_cols]
            pred_rows = [[r[idx] for idx in col_map] for r in pred_rows]

    row_cell_f1, row_num_hits, row_num_total = _score_rows(pred_rows, gold_rows)

    total_nums = row_num_total + len(gold_totals)
    total_num_hits = row_num_hits + tot_hits
    numeric_exact_acc = (total_num_hits / total_nums) if total_nums > 0 else 1.0

    # 3. Metadata accuracy (only over non-null gold fields)
    gold_meta = {k: v for k, v in gold.get("metadata", {}).items() if v is not None}
    pred_meta = pred.get("metadata", {})
    meta_hits = sum(1 for k, gv in gold_meta.items() if _values_equal(pred_meta.get(k), gv))
    metadata_acc = (meta_hits / len(gold_meta)) if gold_meta else 1.0

    # 4. Strict headline metric: Verified Exact Match
    verified_exact_match = (
        ver.schema_ok
        and ver.invariants_ok
        and totals_exact
        and row_cell_f1 >= 0.99
    )

    # 5. Smooth composite reward for SMPO preference pair ranking
    inv_ratio = (
        ver.invariants_passed / ver.invariants_checked
        if ver.invariants_checked > 0
        else (1.0 if ver.invariants_ok else 0.0)
    )
    composite_reward = (
        0.10 * float(ver.strict_json)
        + 0.10 * float(ver.schema_ok)
        + 0.20 * inv_ratio
        + 0.25 * totals_acc
        + 0.25 * row_cell_f1
        + 0.10 * metadata_acc
    )

    return EvalScore(
        strict_json=ver.strict_json,
        schema_ok=ver.schema_ok,
        invariants_ok=ver.invariants_ok,
        invariants_checked=ver.invariants_checked,
        invariants_passed=ver.invariants_passed,
        totals_exact=totals_exact,
        totals_acc=totals_acc,
        row_cell_f1=row_cell_f1,
        numeric_exact_acc=numeric_exact_acc,
        metadata_acc=metadata_acc,
        verified_exact_match=verified_exact_match,
        composite_reward=round(composite_reward, 6),
        verification=ver,
    )

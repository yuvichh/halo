"""Deterministic formal verifier for VeriDoc structured extractions.

Runs pure Decimal arithmetic and schema/invariant checks in <1 ms on CPU,
producing exact counterexamples for targeted self-repair or preference scoring.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from projects.veridoc.schema import (
    VALID_CHECK_KINDS,
    VALID_DOC_TYPES,
    norm_key,
    parse_extraction,
    to_decimal,
)

REQUIRED_TOP_KEYS = ("doc_type", "metadata", "columns", "rows", "totals", "checks")
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
EXPR_TOKEN_RE = re.compile(r"([+-]?)\s*([a-zA-Z_][a-zA-Z0-9_.]*)")


@dataclass
class VerificationResult:
    """Result of deterministic schema + formal algebraic verification."""

    strict_json: bool
    schema_ok: bool
    invariants_checked: int
    invariants_passed: int
    invariants_ok: bool
    diagnostics: list[str] = field(default_factory=list)
    parsed: dict[str, Any] | None = None

    @property
    def passed(self) -> bool:
        return self.schema_ok and self.invariants_ok

    def format_diagnostics(self) -> str:
        if not self.diagnostics:
            return "NONE"
        return "\n".join(f"- {d}" for d in self.diagnostics[:12])


def _tolerance(expected: Decimal, base_abs: Decimal = Decimal("0.02")) -> Decimal:
    """Allow small rounding tolerance (max of 0.02 or 0.1% for large integer-currency receipts)."""
    rel = abs(expected) * Decimal("0.001")
    return max(base_abs, min(rel, Decimal("1.00")))


def _resolve_col_index(columns: list[str], target: str) -> int | None:
    nt = norm_key(target)
    for idx, col in enumerate(columns):
        if norm_key(col) == nt:
            return idx
    return None


def _resolve_total_value(totals: dict[str, Any], ref: str) -> tuple[str, Decimal | None]:
    key = ref.split(".", 1)[1] if ref.startswith("totals.") else ref
    nkey = norm_key(key)
    for k, v in totals.items():
        if norm_key(k) == nkey:
            return k, to_decimal(v)
    return key, None


def _default_checks(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Infer mandatory domain invariants so emitting checks=[] cannot bypass verification."""
    checks: list[dict[str, Any]] = []
    cols = [norm_key(c) for c in data.get("columns", [])]
    totals = {norm_key(k): v for k, v in data.get("totals", {}).items()}

    # 1. Line-item multiplication check: qty * unit_price == amount
    qty_col = next((c for c in cols if c in ("qty", "quantity", "count")), None)
    price_col = next((c for c in cols if c in ("unit_price", "price", "rate")), None)
    amt_col = next((c for c in cols if c in ("amount", "line_total", "total", "subtotal")), None)
    if qty_col and price_col and amt_col and qty_col != amt_col and price_col != amt_col:
        checks.append({"kind": "row_mul", "cols": [qty_col, price_col, amt_col]})

    # 2. Vertical sum check: sum(amount) == subtotal (or total if no subtotal/tax/discount/service)
    if amt_col and data.get("rows"):
        if "subtotal" in totals:
            checks.append({"kind": "col_sum", "col": amt_col, "equals": "totals.subtotal"})
        elif "total" in totals and not any(k in totals for k in ("tax", "discount", "service")):
            checks.append({"kind": "col_sum", "col": amt_col, "equals": "totals.total"})

    # 3. Spreadsheet row-sum check: e.g. q1..q4 -> annual_total / total
    if len(cols) >= 4 and cols[-1] in ("total", "annual_total", "row_total", "fy_total", "sum"):
        numeric_cols = []
        rows = data.get("rows", [])
        if rows:
            for ci in range(1, len(cols) - 1):
                if all(
                    ci < len(r) and to_decimal(r[ci]) is not None
                    for r in rows
                ):
                    numeric_cols.append(cols[ci])
        if len(numeric_cols) >= 2:
            checks.append({"kind": "row_sum", "cols": numeric_cols, "total_col": cols[-1]})
            # Also check column totals if present in totals
            for c_name in [*numeric_cols, cols[-1]]:
                if c_name in totals:
                    checks.append({"kind": "col_sum", "col": c_name, "equals": f"totals.{c_name}"})

    # 4. Accounting total identity
    if "subtotal" in totals and "total" in totals:
        parts = ["subtotal"]
        if "tax" in totals:
            parts.append("+ tax")
        if "service" in totals:
            parts.append("+ service")
        if "discount" in totals:
            parts.append("- discount")
        checks.append({"kind": "total_eq", "expr": f"{' '.join(parts)} == total"})
    elif "gross" in totals and "net" in totals:
        parts = ["gross"]
        if "tax" in totals:
            parts.append("- tax")
        if "deductions" in totals:
            parts.append("- deductions")
        checks.append({"kind": "total_eq", "expr": f"{' '.join(parts)} == net"})

    return checks


def _dedupe_checks(checks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for chk in checks:
        kind = chk.get("kind")
        if kind == "row_mul":
            sig = f"row_mul:{[norm_key(c) for c in chk.get('cols', [])]}"
        elif kind == "row_sum":
            sig = f"row_sum:{[norm_key(c) for c in chk.get('cols', [])]}={norm_key(str(chk.get('total_col', '')))}"
        elif kind == "col_sum":
            eq = str(chk.get("equals", ""))
            eq = eq.split(".", 1)[1] if eq.startswith("totals.") else eq
            sig = f"col_sum:{norm_key(str(chk.get('col', '')))}={norm_key(eq)}"
        elif kind == "total_eq":
            sig = f"total_eq:{re.sub(r'\\s+', '', str(chk.get('expr', '')).lower())}"
        else:
            sig = str(chk)
        if sig not in seen:
            seen.add(sig)
            out.append(chk)
    return out


def _validate_schema(data: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    for k in REQUIRED_TOP_KEYS:
        if k not in data:
            errs.append(f"MISSING_KEY: required top-level key '{k}' is missing")

    doc_type = data.get("doc_type")
    if doc_type not in VALID_DOC_TYPES:
        errs.append(f"INVALID_DOC_TYPE: got {doc_type!r}, expected one of {VALID_DOC_TYPES}")

    meta = data.get("metadata")
    if not isinstance(meta, dict):
        errs.append("INVALID_METADATA: 'metadata' must be a JSON object")
    else:
        date_val = meta.get("date")
        if date_val is not None and (not isinstance(date_val, str) or not ISO_DATE_RE.match(date_val)):
            errs.append(f"INVALID_DATE: metadata.date={date_val!r} must be null or YYYY-MM-DD")

    columns = data.get("columns")
    if not isinstance(columns, list) or not all(isinstance(c, str) and c.strip() for c in columns):
        errs.append("INVALID_COLUMNS: 'columns' must be a list of non-empty strings")
        columns = []

    rows = data.get("rows")
    if not isinstance(rows, list):
        errs.append("INVALID_ROWS: 'rows' must be a list of lists")
    else:
        for i, row in enumerate(rows):
            if not isinstance(row, list):
                errs.append(f"INVALID_ROW_TYPE: row {i} must be a list")
            elif columns and len(row) != len(columns):
                errs.append(
                    f"ROW_WIDTH_MISMATCH: row {i} has {len(row)} values, expected {len(columns)} columns {columns}"
                )

    totals = data.get("totals")
    if not isinstance(totals, dict):
        errs.append("INVALID_TOTALS: 'totals' must be a JSON object")
    else:
        for k, v in totals.items():
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))):
                errs.append(f"INVALID_TOTAL_TYPE: totals.{k}={v!r} must be a JSON number or null")
            elif v is not None and to_decimal(v) is None:
                errs.append(f"NON_FINITE_TOTAL: totals.{k}={v!r} is not finite")

    checks = data.get("checks")
    if not isinstance(checks, list):
        errs.append("INVALID_CHECKS: 'checks' must be a list of check objects")
    else:
        for i, chk in enumerate(checks):
            if not isinstance(chk, dict) or chk.get("kind") not in VALID_CHECK_KINDS:
                errs.append(f"INVALID_CHECK: checks[{i}]={chk!r} has unknown kind")

    return errs


def _eval_linear_expr(expr: str, totals: dict[str, Any]) -> tuple[bool, str | None]:
    if "==" not in expr:
        return False, f"TOTAL_EQ_SYNTAX: expression {expr!r} must contain '=='"
    lhs_str, rhs_str = expr.split("==", 1)

    def eval_side(side: str) -> tuple[Decimal | None, list[str]]:
        acc = Decimal("0")
        terms = EXPR_TOKEN_RE.findall(side)
        if not terms:
            return None, [f"TOTAL_EQ_SYNTAX: empty expression side in {expr!r}"]
        missing: list[str] = []
        for sign, ident in terms:
            key, dec = _resolve_total_value(totals, ident)
            if dec is None:
                missing.append(key)
                continue
            acc += -dec if sign == "-" else dec
        if missing:
            return None, [f"TOTAL_EQ_MISSING_FIELD: {missing} not numeric in totals for '{expr}'"]
        return acc, []

    lhs_val, lhs_errs = eval_side(lhs_str)
    rhs_val, rhs_errs = eval_side(rhs_str)
    if lhs_errs or rhs_errs:
        return False, "; ".join(lhs_errs + rhs_errs)
    assert lhs_val is not None and rhs_val is not None
    diff = lhs_val - rhs_val
    if abs(diff) > _tolerance(rhs_val):
        return (
            False,
            f"TOTAL_EQ_MISMATCH: '{expr}' evaluated to {lhs_val:.2f} != {rhs_val:.2f} (diff {diff:+.2f})",
        )
    return True, None


def verify_extraction(
    extraction_or_text: str | dict[str, Any],
    enforce_defaults: bool = True,
) -> VerificationResult:
    """Deterministically verify schema + all explicit and inferred formal invariants."""
    if isinstance(extraction_or_text, str):
        parsed, parse_errs, is_strict = parse_extraction(extraction_or_text)
        if parsed is None:
            return VerificationResult(
                strict_json=False,
                schema_ok=False,
                invariants_checked=0,
                invariants_passed=0,
                invariants_ok=False,
                diagnostics=parse_errs,
                parsed=None,
            )
    else:
        parsed = extraction_or_text
        is_strict = True

    schema_errs = _validate_schema(parsed)
    if schema_errs:
        return VerificationResult(
            strict_json=is_strict,
            schema_ok=False,
            invariants_checked=0,
            invariants_passed=0,
            invariants_ok=False,
            diagnostics=schema_errs,
            parsed=parsed,
        )

    columns: list[str] = parsed["columns"]
    rows: list[list[Any]] = parsed["rows"]
    totals: dict[str, Any] = parsed["totals"]
    explicit_checks: list[dict[str, Any]] = list(parsed["checks"])
    all_checks = explicit_checks + (_default_checks(parsed) if enforce_defaults else [])
    all_checks = _dedupe_checks(all_checks)

    diagnostics: list[str] = []
    checked = 0
    passed = 0

    for chk in all_checks:
        kind = chk.get("kind")
        if kind == "row_mul":
            cols = chk.get("cols", [])
            if not isinstance(cols, list) or len(cols) != 3:
                checked += 1
                diagnostics.append(f"ROW_MUL_INVALID: expected 3 column names, got {cols!r}")
                continue
            idxs = [_resolve_col_index(columns, c) for c in cols]
            if any(i is None for i in idxs):
                checked += 1
                diagnostics.append(f"ROW_MUL_MISSING_COL: columns {cols} not found in {columns}")
                continue
            iq, ip, ia = idxs[0], idxs[1], idxs[2]
            assert iq is not None and ip is not None and ia is not None
            for r_idx, row in enumerate(rows):
                dq, dp, da = to_decimal(row[iq]), to_decimal(row[ip]), to_decimal(row[ia])
                if dq is None or dp is None or da is None:
                    checked += 1
                    diagnostics.append(
                        f"ROW_MUL_NON_NUMERIC: row {r_idx} ({row[0]!r}) has non-numeric values "
                        f"{cols[0]}={row[iq]!r}, {cols[1]}={row[ip]!r}, {cols[2]}={row[ia]!r}"
                    )
                    continue
                checked += 1
                expected = dq * dp
                diff = da - expected
                if abs(diff) > _tolerance(expected):
                    diagnostics.append(
                        f"ROW_MUL_MISMATCH: row {r_idx} ({row[0]!r}) has "
                        f"{dq} * {dp} = {expected:.2f} != {da:.2f} (diff {diff:+.2f})"
                    )
                else:
                    passed += 1

        elif kind == "row_sum":
            sum_cols = chk.get("cols", [])
            tot_col = chk.get("total_col", "")
            idxs = [_resolve_col_index(columns, c) for c in sum_cols]
            t_idx = _resolve_col_index(columns, str(tot_col))
            if not sum_cols or any(i is None for i in idxs) or t_idx is None:
                checked += 1
                diagnostics.append(
                    f"ROW_SUM_MISSING_COL: cols={sum_cols}, total_col={tot_col!r} not in {columns}"
                )
                continue
            for r_idx, row in enumerate(rows):
                checked += 1
                vals = [to_decimal(row[i]) for i in idxs if i is not None]
                t_val = to_decimal(row[t_idx])
                if any(v is None for v in vals) or t_val is None:
                    diagnostics.append(
                        f"ROW_SUM_NON_NUMERIC: row {r_idx} ({row[0]!r}) has non-numeric cell"
                    )
                    continue
                expected = sum((v for v in vals if v is not None), Decimal("0"))
                diff = t_val - expected
                if abs(diff) > _tolerance(expected):
                    diagnostics.append(
                        f"ROW_SUM_MISMATCH: row {r_idx} ({row[0]!r}) sum({sum_cols})="
                        f"{expected:.2f} != {tot_col}={t_val:.2f} (diff {diff:+.2f})"
                    )
                else:
                    passed += 1

        elif kind == "col_sum":
            col_name = str(chk.get("col", ""))
            equals_ref = str(chk.get("equals", ""))
            c_idx = _resolve_col_index(columns, col_name)
            t_key, t_val = _resolve_total_value(totals, equals_ref)
            checked += 1
            if c_idx is None:
                diagnostics.append(f"COL_SUM_MISSING_COL: column '{col_name}' not in {columns}")
                continue
            if t_val is None:
                diagnostics.append(f"COL_SUM_MISSING_TOTAL: '{equals_ref}' not numeric in totals")
                continue
            col_vals = [to_decimal(r[c_idx]) for r in rows]
            if any(v is None for v in col_vals):
                diagnostics.append(f"COL_SUM_NON_NUMERIC: column '{col_name}' contains non-numeric cell")
                continue
            col_sum = sum((v for v in col_vals if v is not None), Decimal("0"))
            diff = col_sum - t_val
            if abs(diff) > _tolerance(t_val):
                diagnostics.append(
                    f"COL_SUM_MISMATCH: sum({col_name})={col_sum:.2f} != totals.{t_key}={t_val:.2f} "
                    f"(diff {diff:+.2f})"
                )
            else:
                passed += 1

        elif kind == "total_eq":
            expr = str(chk.get("expr", ""))
            checked += 1
            ok, err = _eval_linear_expr(expr, totals)
            if ok:
                passed += 1
            elif err:
                diagnostics.append(err)

    invariants_ok = (len(diagnostics) == 0)
    return VerificationResult(
        strict_json=is_strict,
        schema_ok=True,
        invariants_checked=checked,
        invariants_passed=passed,
        invariants_ok=invariants_ok,
        diagnostics=diagnostics,
        parsed=parsed,
    )

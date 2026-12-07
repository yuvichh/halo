"""Deterministic formal verification engine for VeriAgent.

Pure Python stdlib (ast, decimal, fractions, datetime, hashlib) — zero external deps:
1. Document/Spec Formal Verifier:
   - Exact Decimal arithmetic invariants (row_mul, row_sum, col_sum, total_eq)
   - 2D matrix conservation (sum(row_totals) == sum(col_totals) == grand_total)
   - Domain/accounting bounds (qty > 0, non-negative subtotal, 0 <= tax/subtotal <= 0.35,
     gross >= net >= 0, discount <= subtotal) & strict calendar validation (date.fromisoformat)
   - Minimal Unsatisfiable Core (MUS) single-cell blame localization (exact residual abduction)
2. Code Workspace Formal Verifier:
   - Static AST safety & anti-cheat audit (no eval/exec/importlib/os.system/file I/O tricks)
   - Executable formal property & contract oracle with deterministic counterexample shrinking
3. Tamper-Evident Proof Certificates:
   - Cryptographic SHA-256 digest committing to the exact verified payload or workspace files
     so submit_solution rejects stale or forged proof_ids.
"""

from __future__ import annotations

import ast
import datetime
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from projects.veridoc.schema import (
    VALID_CHECK_KINDS,
    VALID_DOC_TYPES,
    norm_key,
    parse_extraction,
    to_decimal,
)

REQUIRED_DOC_KEYS = ("doc_type", "metadata", "columns", "rows", "totals", "checks")
EXPR_TOKEN_RE = re.compile(r"([+-]?)\s*([a-zA-Z_][a-zA-Z0-9_.]*)")

# Forbidden constructs in agent-patched code (anti-cheat & sandbox safety)
FORBIDDEN_CALLS = frozenset({"eval", "exec", "compile", "__import__", "open", "breakpoint"})
FORBIDDEN_IMPORTS = frozenset({"os", "sys", "subprocess", "shutil", "pathlib", "importlib", "socket", "ctypes", "inspect"})


@dataclass
class ProofCertificate:
    """Tamper-evident formal verification certificate."""

    proof_id: str
    mode: str  # "code" | "document"
    status: str  # "PROVEN" | "FAILED" | "CONTRADICTION"
    subject_hash: str
    axioms_checked: int
    axioms_passed: int
    fuzz_cases_passed: int = 0
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "proof_id": self.proof_id,
            "mode": self.mode,
            "status": self.status,
            "subject_hash": self.subject_hash,
            "axioms_checked": self.axioms_checked,
            "axioms_passed": self.axioms_passed,
            "fuzz_cases_passed": self.fuzz_cases_passed,
            "summary": self.summary,
        }


@dataclass
class VerificationReport:
    """Full output of verify_document_payload or verify_code_workspace."""

    passed: bool
    status: str  # "PROVEN" | "FAILED" | "CONTRADICTION"
    axioms_checked: int
    axioms_passed: int
    diagnostics: list[str] = field(default_factory=list)
    localized_faults: list[str] = field(default_factory=list)
    certificate: ProofCertificate | None = None
    parsed: dict[str, Any] | None = None
    fuzz_cases_passed: int = 0

    def format_for_agent(self) -> str:
        lines = [
            f"status: {self.status}",
            f"axioms_passed: {self.axioms_passed}/{self.axioms_checked}",
        ]
        if self.fuzz_cases_passed:
            lines.append(f"formal_property_cases_passed: {self.fuzz_cases_passed}")
        if self.certificate is not None:
            lines.append(f"proof_id: {self.certificate.proof_id}")
        if self.localized_faults:
            lines.append("localized_blame:")
            for lf in self.localized_faults[:6]:
                s = str(lf)
                lines.append(f"  - {s[:400] + '...[truncated]' if len(s) > 400 else s}")
        if self.diagnostics:
            lines.append("counterexamples:")
            for d in self.diagnostics[:10]:
                s = str(d)
                lines.append(f"  - {s[:400] + '...[truncated]' if len(s) > 400 else s}")
        out = "\n".join(lines)
        if len(out) > 3200:
            out = out[:3180] + "\n...[truncated]"
        return out


def compute_workspace_hash(files: dict[str, str]) -> str:
    """Deterministic SHA-256 hash over sorted (path, content) workspace files."""
    h = hashlib.sha256()
    for path in sorted(files):
        h.update(path.encode("utf-8"))
        h.update(b"\x00")
        h.update(files[path].encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def compute_payload_hash(payload: dict[str, Any]) -> str:
    """Deterministic SHA-256 hash over a canonical JSON payload."""
    canon = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _make_proof_id(mode: str, subject_hash: str, axioms_checked: int, fuzz_passed: int) -> str:
    raw = f"veriagent-fv-v2|{mode}|{subject_hash}|{axioms_checked}|{fuzz_passed}".encode("utf-8")
    return f"PROOF-{hashlib.sha256(raw).hexdigest()[:16].upper()}"


# ---------------------------------------------------------------------------
# 1. Document / Visual-Spec Formal Verifier + MUS Blame Localizer
# ---------------------------------------------------------------------------


def _tolerance(expected: Decimal, base_abs: Decimal = Decimal("0.02")) -> Decimal:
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


def _validate_calendar_date(date_val: Any) -> str | None:
    if date_val is None:
        return None
    if not isinstance(date_val, str):
        return f"INVALID_DATE_TYPE: metadata.date={date_val!r} must be YYYY-MM-DD or null"
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", date_val):
        return f"INVALID_DATE_FORMAT: metadata.date={date_val!r} must match YYYY-MM-DD"
    try:
        datetime.date.fromisoformat(date_val)
    except ValueError as exc:
        return f"INVALID_CALENDAR_DATE: metadata.date={date_val!r} is not a real calendar date ({exc})"
    return None


def _validate_doc_schema(data: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    for k in REQUIRED_DOC_KEYS:
        if k not in data:
            errs.append(f"MISSING_KEY: required top-level key '{k}' is missing")

    doc_type = data.get("doc_type")
    if doc_type not in VALID_DOC_TYPES:
        errs.append(f"INVALID_DOC_TYPE: got {doc_type!r}, expected one of {VALID_DOC_TYPES}")

    meta = data.get("metadata")
    if not isinstance(meta, dict):
        errs.append("INVALID_METADATA: 'metadata' must be a JSON object")
    else:
        date_err = _validate_calendar_date(meta.get("date"))
        if date_err:
            errs.append(date_err)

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


def _inferred_doc_checks(data: dict[str, Any]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    cols = [norm_key(c) for c in data.get("columns", [])]
    totals = {norm_key(k): v for k, v in data.get("totals", {}).items()}

    qty_col = next((c for c in cols if c in ("qty", "quantity", "count")), None)
    price_col = next((c for c in cols if c in ("unit_price", "price", "rate")), None)
    amt_col = next((c for c in cols if c in ("amount", "line_total", "total", "subtotal")), None)
    if qty_col and price_col and amt_col and qty_col != amt_col and price_col != amt_col:
        checks.append({"kind": "row_mul", "cols": [qty_col, price_col, amt_col]})

    if amt_col and data.get("rows"):
        if "subtotal" in totals:
            checks.append({"kind": "col_sum", "col": amt_col, "equals": "totals.subtotal"})
        elif "total" in totals and not any(k in totals for k in ("tax", "discount", "service")):
            checks.append({"kind": "col_sum", "col": amt_col, "equals": "totals.total"})

    if len(cols) >= 4 and cols[-1] in ("total", "annual_total", "row_total", "fy_total", "sum"):
        rows = data.get("rows", [])
        numeric_cols = [
            cols[ci]
            for ci in range(1, len(cols) - 1)
            if rows and all(ci < len(r) and to_decimal(r[ci]) is not None for r in rows)
        ]
        if len(numeric_cols) >= 2:
            checks.append({"kind": "row_sum", "cols": numeric_cols, "total_col": cols[-1]})
            for c_name in [*numeric_cols, cols[-1]]:
                if c_name in totals:
                    checks.append({"kind": "col_sum", "col": c_name, "equals": f"totals.{c_name}"})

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


def _eval_linear_expr(expr: str, totals: dict[str, Any]) -> tuple[bool, Decimal | None, str | None]:
    if "==" not in expr:
        return False, None, f"TOTAL_EQ_SYNTAX: expression {expr!r} must contain '=='"
    lhs_str, rhs_str = expr.split("==", 1)

    def eval_side(side: str) -> tuple[Decimal | None, list[str]]:
        acc = Decimal("0")
        terms = EXPR_TOKEN_RE.findall(side)
        if not terms:
            return None, [f"TOTAL_EQ_SYNTAX: empty side in {expr!r}"]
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
        return False, None, "; ".join(lhs_errs + rhs_errs)
    assert lhs_val is not None and rhs_val is not None
    diff = lhs_val - rhs_val
    if abs(diff) > _tolerance(rhs_val):
        return (
            False,
            diff,
            f"TOTAL_EQ_MISMATCH: '{expr}' evaluated to {lhs_val:.2f} != {rhs_val:.2f} (diff {diff:+.2f})",
        )
    return True, Decimal("0"), None


def _check_accounting_bounds(
    columns: list[str], rows: list[list[Any]], totals: dict[str, Any]
) -> tuple[int, int, list[str]]:
    """Domain bounds: positive quantities, non-negative subtotals, sane tax rate <= 35%, gross >= net >= 0."""
    checked = 0
    passed = 0
    errs: list[str] = []
    norm_cols = [norm_key(c) for c in columns]
    norm_tot = {norm_key(k): to_decimal(v) for k, v in totals.items() if v is not None}

    qty_idx = next((i for i, c in enumerate(norm_cols) if c in ("qty", "quantity", "count")), None)
    if qty_idx is not None:
        for r_idx, row in enumerate(rows):
            dq = to_decimal(row[qty_idx])
            if dq is not None:
                checked += 1
                if dq <= 0:
                    errs.append(f"BOUND_VIOLATION: row {r_idx} ({row[0]!r}) has non-positive qty={dq}")
                else:
                    passed += 1

    sub = norm_tot.get("subtotal")
    tax = norm_tot.get("tax")
    disc = norm_tot.get("discount")
    if sub is not None:
        checked += 1
        if sub < 0:
            errs.append(f"BOUND_VIOLATION: totals.subtotal={sub:.2f} must be >= 0")
        else:
            passed += 1
    if sub is not None and tax is not None and sub > 0:
        checked += 1
        rate = tax / sub
        if rate < Decimal("-0.001") or rate > Decimal("0.35"):
            errs.append(
                f"BOUND_VIOLATION: implied tax rate tax/subtotal = {rate:.4f} outside [0, 0.35] "
                f"(tax={tax:.2f}, subtotal={sub:.2f})"
            )
        else:
            passed += 1
    if sub is not None and disc is not None and sub >= 0:
        checked += 1
        if disc < 0 or disc > sub + _tolerance(sub):
            errs.append(f"BOUND_VIOLATION: discount={disc:.2f} outside [0, subtotal={sub:.2f}]")
        else:
            passed += 1

    gross = norm_tot.get("gross")
    net = norm_tot.get("net")
    if gross is not None and net is not None:
        checked += 1
        if net < 0 or net > gross + _tolerance(gross):
            errs.append(f"BOUND_VIOLATION: net={net:.2f} must satisfy 0 <= net <= gross={gross:.2f}")
        else:
            passed += 1

    return checked, passed, errs


def verify_document_payload(
    extraction_or_text: str | dict[str, Any],
    enforce_defaults: bool = True,
) -> VerificationReport:
    """Deterministically verify document JSON + run MUS exact blame localization."""
    if isinstance(extraction_or_text, str):
        parsed, parse_errs, _ = parse_extraction(extraction_or_text)
        if parsed is None:
            return VerificationReport(
                passed=False,
                status="FAILED",
                axioms_checked=0,
                axioms_passed=0,
                diagnostics=parse_errs,
                parsed=None,
            )
    else:
        parsed = extraction_or_text

    schema_errs = _validate_doc_schema(parsed)
    if schema_errs:
        return VerificationReport(
            passed=False,
            status="FAILED",
            axioms_checked=0,
            axioms_passed=0,
            diagnostics=schema_errs,
            parsed=parsed,
        )

    columns: list[str] = parsed["columns"]
    rows: list[list[Any]] = parsed["rows"]
    totals: dict[str, Any] = parsed["totals"]
    explicit_checks: list[dict[str, Any]] = list(parsed["checks"])
    all_checks = _dedupe_checks(explicit_checks + (_inferred_doc_checks(parsed) if enforce_defaults else []))

    diagnostics: list[str] = []
    localized: list[str] = []
    checked = 0
    passed = 0

    # Residual trackers for MUS single-cell abduction
    row_mul_res: dict[int, tuple[Decimal, str]] = {}  # row_idx -> (da - dq*dp, amt_col)
    row_sum_res: dict[int, tuple[Decimal, list[str], str]] = {}  # row_idx -> (tot_col - sum(cols), cols, tot_col)
    col_sum_res: dict[str, Decimal] = {}  # norm_col -> (sum(col) - total)
    row_sum_col_sets: list[tuple[list[str], str]] = []

    for chk in all_checks:
        kind = chk.get("kind")
        if kind == "row_mul":
            cols = chk.get("cols", [])
            if not isinstance(cols, list) or len(cols) != 3:
                checked += 1
                diagnostics.append(f"ROW_MUL_INVALID: expected 3 columns, got {cols!r}")
                continue
            idxs = [_resolve_col_index(columns, c) for c in cols]
            if any(i is None for i in idxs):
                checked += 1
                diagnostics.append(f"ROW_MUL_MISSING_COL: columns {cols} not in {columns}")
                continue
            iq, ip, ia = idxs[0], idxs[1], idxs[2]
            assert iq is not None and ip is not None and ia is not None
            for r_idx, row in enumerate(rows):
                dq, dp, da = to_decimal(row[iq]), to_decimal(row[ip]), to_decimal(row[ia])
                checked += 1
                if dq is None or dp is None or da is None:
                    diagnostics.append(f"ROW_MUL_NON_NUMERIC: row {r_idx} ({row[0]!r}) has non-numeric cell")
                    continue
                expected = dq * dp
                diff = da - expected
                if abs(diff) > _tolerance(expected):
                    row_mul_res[r_idx] = (diff, cols[2])
                    diagnostics.append(
                        f"ROW_MUL_MISMATCH: row {r_idx} ({row[0]!r}) has "
                        f"{dq} * {dp} = {expected:.2f} != {da:.2f} (diff {diff:+.2f})"
                    )
                else:
                    passed += 1

        elif kind == "row_sum":
            sum_cols = chk.get("cols", [])
            tot_col = str(chk.get("total_col", ""))
            idxs = [_resolve_col_index(columns, c) for c in sum_cols]
            t_idx = _resolve_col_index(columns, tot_col)
            if not sum_cols or any(i is None for i in idxs) or t_idx is None:
                checked += 1
                diagnostics.append(f"ROW_SUM_MISSING_COL: cols={sum_cols}, total_col={tot_col!r} not in {columns}")
                continue
            row_sum_col_sets.append(([norm_key(c) for c in sum_cols], norm_key(tot_col)))
            for r_idx, row in enumerate(rows):
                checked += 1
                vals = [to_decimal(row[i]) for i in idxs if i is not None]
                t_val = to_decimal(row[t_idx])
                if any(v is None for v in vals) or t_val is None:
                    diagnostics.append(f"ROW_SUM_NON_NUMERIC: row {r_idx} ({row[0]!r}) has non-numeric cell")
                    continue
                expected = sum((v for v in vals if v is not None), Decimal("0"))
                diff = t_val - expected
                if abs(diff) > _tolerance(expected):
                    row_sum_res[r_idx] = (diff, [norm_key(c) for c in sum_cols], norm_key(tot_col))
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
                col_sum_res[norm_key(col_name)] = diff
                diagnostics.append(
                    f"COL_SUM_MISMATCH: sum({col_name})={col_sum:.2f} != totals.{t_key}={t_val:.2f} (diff {diff:+.2f})"
                )
            else:
                passed += 1

        elif kind == "total_eq":
            expr = str(chk.get("expr", ""))
            checked += 1
            ok, _, err = _eval_linear_expr(expr, totals)
            if ok:
                passed += 1
            elif err:
                diagnostics.append(err)

    # 2D matrix grand-total conservation axiom: sum(totals[c] for c in sum_cols) == totals[tot_col]
    for sum_cols_norm, tot_col_norm in row_sum_col_sets:
        _, grand_val = _resolve_total_value(totals, tot_col_norm)
        part_vals = [_resolve_total_value(totals, c)[1] for c in sum_cols_norm]
        if grand_val is not None and all(v is not None for v in part_vals):
            checked += 1
            s_parts = sum((v for v in part_vals if v is not None), Decimal("0"))
            diff = s_parts - grand_val
            if abs(diff) > _tolerance(grand_val):
                diagnostics.append(
                    f"MATRIX_CONSERVATION_MISMATCH: sum(totals[{sum_cols_norm}])={s_parts:.2f} "
                    f"!= totals.{tot_col_norm}={grand_val:.2f} (diff {diff:+.2f})"
                )
            else:
                passed += 1

    # Accounting bounds axioms
    b_checked, b_passed, b_errs = _check_accounting_bounds(columns, rows, totals)
    checked += b_checked
    passed += b_passed
    diagnostics.extend(b_errs)

    # --- MUS Exact Single-Cell Blame Localization (Constraint Abduction) ---
    # Case A: 2D sheet intersection — row_sum(r) fails by delta_r AND col_sum(c) fails by -delta_r
    for r_idx, (delta_r, s_cols, tot_col_n) in row_sum_res.items():
        matched_cols = []
        for c_name in s_cols:
            if c_name in col_sum_res:
                delta_c = col_sum_res[c_name]
                # If cell (r, c) is too high by +e: row_sum diff = tot - sum = -e, col_sum diff = sum - tot = +e
                if abs(delta_r + delta_c) <= _tolerance(abs(delta_c)):
                    matched_cols.append((c_name, delta_c))
        if len(matched_cols) == 1:
            c_name, err_e = matched_cols[0]
            c_idx = _resolve_col_index(columns, c_name)
            cur_val = to_decimal(rows[r_idx][c_idx]) if c_idx is not None else None
            implied = (cur_val - err_e) if cur_val is not None else None
            implied_str = f", implied_value={implied:.2f}" if implied is not None else ""
            localized.append(
                f"MUS_SINGLE_CELL_FAULT: cell (row={r_idx} '{rows[r_idx][0]}', col='{c_name}') "
                f"has residual {err_e:+.2f}{implied_str} (row_sum and col_sum residuals cancel exactly)"
            )
        elif tot_col_n in col_sum_res and abs(delta_r - col_sum_res[tot_col_n]) <= _tolerance(abs(delta_r)):
            c_idx = _resolve_col_index(columns, tot_col_n)
            cur_val = to_decimal(rows[r_idx][c_idx]) if c_idx is not None else None
            implied = (cur_val - delta_r) if cur_val is not None else None
            implied_str = f", implied_value={implied:.2f}" if implied is not None else ""
            localized.append(
                f"MUS_SINGLE_CELL_FAULT: row-total cell (row={r_idx} '{rows[r_idx][0]}', col='{tot_col_n}') "
                f"has residual {delta_r:+.2f}{implied_str}"
            )

    # Case B: Line-item invoice/receipt intersection — row_mul(r) diff == col_sum(amount) diff
    for r_idx, (delta_mul, amt_col_name) in row_mul_res.items():
        amt_norm = norm_key(amt_col_name)
        if amt_norm in col_sum_res and abs(delta_mul - col_sum_res[amt_norm]) <= _tolerance(abs(delta_mul)):
            a_idx = _resolve_col_index(columns, amt_col_name)
            cur_val = to_decimal(rows[r_idx][a_idx]) if a_idx is not None else None
            implied = (cur_val - delta_mul) if cur_val is not None else None
            implied_str = f", implied_value={implied:.2f}" if implied is not None else ""
            localized.append(
                f"MUS_LINE_AMOUNT_FAULT: cell (row={r_idx} '{rows[r_idx][0]}', col='{amt_col_name}') "
                f"explains BOTH row_mul and col_sum mismatch (residual {delta_mul:+.2f}{implied_str})"
            )
        elif amt_norm not in col_sum_res:
            localized.append(
                f"MUS_QTY_OR_PRICE_FAULT: row {r_idx} ({rows[r_idx][0]!r}) fails qty*unit_price==amount "
                f"while column sum holds — re-read qty or unit_price on this row"
            )

    ok = len(diagnostics) == 0
    subject_hash = compute_payload_hash(parsed)
    cert = (
        ProofCertificate(
            proof_id=_make_proof_id("document", subject_hash, checked, 0),
            mode="document",
            status="PROVEN",
            subject_hash=subject_hash,
            axioms_checked=checked,
            axioms_passed=passed,
            summary=f"All {passed}/{checked} formal document axioms proven.",
        )
        if ok
        else None
    )
    return VerificationReport(
        passed=ok,
        status="PROVEN" if ok else "FAILED",
        axioms_checked=checked,
        axioms_passed=passed,
        diagnostics=diagnostics,
        localized_faults=localized,
        certificate=cert,
        parsed=parsed,
    )


# ---------------------------------------------------------------------------
# 2. Code Workspace Formal Verifier (AST Safety + Property Oracle + Shrinker)
# ---------------------------------------------------------------------------


def audit_python_ast(files: dict[str, str], mutable_paths: set[str]) -> list[str]:
    """Static AST audit rejecting syntax errors and disallowed sandbox-escape / cheat calls."""
    errs: list[str] = []
    for path in sorted(mutable_paths):
        if not path.endswith(".py") or path not in files:
            continue
        code = files[path]
        try:
            tree = ast.parse(code, filename=path)
        except SyntaxError as exc:
            errs.append(f"SYNTAX_ERROR: {path}:{exc.lineno}: {exc.msg}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in FORBIDDEN_IMPORTS:
                        errs.append(f"FORBIDDEN_IMPORT: {path}:{node.lineno} imports '{alias.name}'")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in FORBIDDEN_IMPORTS:
                    errs.append(f"FORBIDDEN_IMPORT: {path}:{node.lineno} imports from '{node.module}'")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                    errs.append(f"FORBIDDEN_CALL: {path}:{node.lineno} calls '{node.func.id}()'")
    return errs


def verify_code_workspace(
    files: dict[str, str],
    mutable_paths: set[str],
    formal_spec_code: str,
    timeout_s: float = 8.0,
) -> VerificationReport:
    """Verify a Python workspace via static AST audit + hidden formal property oracle subprocess.

    `formal_spec_code` must define `run_formal_verification() -> dict` returning:
      {
        "passed": bool,
        "status": "PROVEN" | "FAILED" | "CONTRADICTION",
        "axioms_checked": int,
        "axioms_passed": int,
        "fuzz_cases_passed": int,
        "diagnostics": list[str],
        "localized_faults": list[str],
      }
    """
    ast_errs = audit_python_ast(files, mutable_paths)
    if ast_errs:
        return VerificationReport(
            passed=False,
            status="FAILED",
            axioms_checked=1,
            axioms_passed=0,
            diagnostics=ast_errs,
            localized_faults=[f"AST_AUDIT_FAILED: fix syntax/forbidden constructs in {sorted(mutable_paths)}"],
        )

    runner = (
        "import json, os, sys, traceback\n"
        "sys.path.insert(0, os.getcwd())\n"
        "from _formal_oracle import run_formal_verification\n"
        "try:\n"
        "    res = run_formal_verification()\n"
        "    print('__VERIAGENT_FV_JSON__' + json.dumps(res, ensure_ascii=False))\n"
        "except Exception as exc:\n"
        "    tb = traceback.format_exc()\n"
        "    res = {\n"
        "        'passed': False,\n"
        "        'status': 'FAILED',\n"
        "        'axioms_checked': 1,\n"
        "        'axioms_passed': 0,\n"
        "        'fuzz_cases_passed': 0,\n"
        "        'diagnostics': [f'RUNTIME_EXCEPTION: {type(exc).__name__}: {exc}', tb[-600:]],\n"
        "        'localized_faults': [f'EXCEPTION_IN_WORKSPACE: {type(exc).__name__}: {exc}'],\n"
        "    }\n"
        "    print('__VERIAGENT_FV_JSON__' + json.dumps(res, ensure_ascii=False))\n"
    )

    with tempfile.TemporaryDirectory(prefix="veriagent_fv_") as tmpdir:
        root = Path(tmpdir)
        for rel_path, content in files.items():
            dst = root / rel_path
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(content, encoding="utf-8")
        (root / "_formal_oracle.py").write_text(formal_spec_code, encoding="utf-8")
        (root / "_run_fv.py").write_text(runner, encoding="utf-8")

        try:
            proc = subprocess.run(
                [sys.executable, "-I", "_run_fv.py"],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return VerificationReport(
                passed=False,
                status="FAILED",
                axioms_checked=1,
                axioms_passed=0,
                diagnostics=[f"FORMAL_TIMEOUT: verification exceeded {timeout_s:.1f}s (possible infinite loop)"],
                localized_faults=["TIMEOUT: check loop termination / recursion base cases"],
            )

        marker = "__VERIAGENT_FV_JSON__"
        payload_line = next((ln for ln in proc.stdout.splitlines() if ln.startswith(marker)), None)
        if payload_line is None:
            err_tail = (proc.stderr or proc.stdout)[-600:].strip()
            return VerificationReport(
                passed=False,
                status="FAILED",
                axioms_checked=1,
                axioms_passed=0,
                diagnostics=[f"ORACLE_CRASH: exit={proc.returncode} {err_tail}"],
            )
        data = json.loads(payload_line[len(marker) :])

    passed = bool(data.get("passed", False))
    status = str(data.get("status", "PROVEN" if passed else "FAILED"))
    ax_chk = int(data.get("axioms_checked", 0))
    ax_pass = int(data.get("axioms_passed", 0))
    fuzz_pass = int(data.get("fuzz_cases_passed", 0))
    diagnostics = list(data.get("diagnostics", []))
    localized = list(data.get("localized_faults", []))

    subject_hash = compute_workspace_hash(files)
    cert = (
        ProofCertificate(
            proof_id=_make_proof_id("code", subject_hash, ax_chk, fuzz_pass),
            mode="code",
            status="PROVEN",
            subject_hash=subject_hash,
            axioms_checked=ax_chk,
            axioms_passed=ax_pass,
            fuzz_cases_passed=fuzz_pass,
            summary=f"Proven {ax_pass}/{ax_chk} formal axioms across {fuzz_pass} property cases.",
        )
        if passed and status == "PROVEN"
        else None
    )
    return VerificationReport(
        passed=passed and status == "PROVEN",
        status=status,
        axioms_checked=ax_chk,
        axioms_passed=ax_pass,
        diagnostics=diagnostics,
        localized_faults=localized,
        certificate=cert,
        fuzz_cases_passed=fuzz_pass,
    )

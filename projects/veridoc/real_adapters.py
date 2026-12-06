"""Adapters converting real public HF document datasets into canonical VeriDoc IR.

Supports:
- naver-clova-ix/cord-v2 (real receipt photos)
- katanaml-org/invoices-donut-data-v1 (real invoice scans)
"""

from __future__ import annotations

import json
import re
from decimal import Decimal
from typing import Any

from projects.veridoc.schema import VeriDocExtraction, to_decimal
from projects.veridoc.verifier import verify_extraction


def _parse_cord_number(val: Any) -> float | None:
    """Parse CORD-v2 numbers which often use dot or comma thousand separators (e.g. '15,000' or '15.000')."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        d = to_decimal(val)
        return float(d) if d is not None else None
    s = str(val).strip()
    if not s:
        return None
    # Strip currency symbols and leading/trailing punctuation
    s = re.sub(r"^(Rp\.?|IDR|USD|\$|€|£)\s*", "", s, flags=re.IGNORECASE).strip()
    s = s.replace(" ", "")
    # Handle Indonesian/European thousands separator like '15.000' or '1.250.000'
    if re.match(r"^-?\d{1,3}(\.\d{3})+$", s):
        s = s.replace(".", "")
    elif re.match(r"^-?\d{1,3}(,\d{3})+$", s):
        s = s.replace(",", "")
    elif re.match(r"^-?\d+,\d{1,2}$", s):
        s = s.replace(",", ".")
    else:
        s = s.replace(",", "")
    d = to_decimal(s)
    return float(d) if d is not None else None


def _parse_qty(val: Any) -> float | int:
    if val is None:
        return 1
    s = re.sub(r"[xX×]", "", str(val)).strip()
    n = _parse_cord_number(s)
    if n is None or n <= 0:
        return 1
    return int(n) if n == int(n) else n


def convert_cord_v2_row(ground_truth_json: str) -> VeriDocExtraction | None:
    """Convert one naver-clova-ix/cord-v2 ground_truth string to VeriDocExtraction.

    Returns None when the source receipt lacks usable numeric items or totals.
    """
    try:
        raw = json.loads(ground_truth_json)
    except json.JSONDecodeError:
        return None
    gt = raw.get("gt_parse", raw)
    if not isinstance(gt, dict):
        return None

    menu = gt.get("menu")
    if isinstance(menu, dict):
        menu = [menu]
    if not isinstance(menu, list) or not menu:
        return None

    rows: list[list[Any]] = []
    for item in menu:
        if not isinstance(item, dict):
            continue
        name = item.get("nm")
        if isinstance(name, list):
            name = " ".join(str(x) for x in name)
        name_str = str(name).strip() if name else ""
        price = _parse_cord_number(item.get("price"))
        qty = _parse_qty(item.get("cnt"))
        if not name_str or price is None:
            continue
        rows.append([name_str, qty, price])

    if not rows:
        return None

    totals: dict[str, Any] = {}
    sub_block = gt.get("sub_total") or {}
    if isinstance(sub_block, list):
        sub_block = sub_block[0] if sub_block and isinstance(sub_block[0], dict) else {}
    if isinstance(sub_block, dict):
        sub_v = _parse_cord_number(sub_block.get("subtotal_price"))
        tax_v = _parse_cord_number(sub_block.get("tax_price"))
        svc_v = _parse_cord_number(sub_block.get("service_price"))
        disc_v = _parse_cord_number(sub_block.get("discount_price"))
        if sub_v is not None:
            totals["subtotal"] = sub_v
        if tax_v is not None:
            totals["tax"] = tax_v
        if svc_v is not None:
            totals["service"] = svc_v
        if disc_v is not None:
            totals["discount"] = abs(disc_v)

    tot_block = gt.get("total") or {}
    if isinstance(tot_block, list):
        tot_block = tot_block[0] if tot_block and isinstance(tot_block[0], dict) else {}
    if isinstance(tot_block, dict):
        tot_v = _parse_cord_number(tot_block.get("total_price"))
        if tot_v is not None:
            totals["total"] = tot_v

    if "total" not in totals and "subtotal" not in totals:
        return None

    # Build formal checks ONLY for identities that genuinely hold on this real receipt
    checks: list[dict[str, Any]] = []
    row_sum = sum((Decimal(str(r[2])) for r in rows), Decimal("0"))
    if "subtotal" in totals and abs(row_sum - Decimal(str(totals["subtotal"]))) <= max(Decimal("1"), abs(row_sum) * Decimal("0.001")):
        checks.append({"kind": "col_sum", "col": "amount", "equals": "totals.subtotal"})
    elif "total" in totals and "subtotal" not in totals and abs(row_sum - Decimal(str(totals["total"]))) <= max(Decimal("1"), abs(row_sum) * Decimal("0.001")):
        checks.append({"kind": "col_sum", "col": "amount", "equals": "totals.total"})

    if "subtotal" in totals and "total" in totals:
        parts = ["subtotal"]
        lhs = Decimal(str(totals["subtotal"]))
        if "tax" in totals:
            parts.append("+ tax")
            lhs += Decimal(str(totals["tax"]))
        if "service" in totals:
            parts.append("+ service")
            lhs += Decimal(str(totals["service"]))
        if "discount" in totals:
            parts.append("- discount")
            lhs -= Decimal(str(totals["discount"]))
        rhs = Decimal(str(totals["total"]))
        if abs(lhs - rhs) <= max(Decimal("1"), abs(rhs) * Decimal("0.001")):
            checks.append({"kind": "total_eq", "expr": f"{' '.join(parts)} == total"})

    ext = VeriDocExtraction(
        doc_type="receipt",
        metadata={"entity": None, "doc_id": None, "date": None, "currency": None},
        columns=["item", "qty", "amount"],
        rows=rows,
        totals=totals,
        checks=checks,
    )
    # Only keep rows that satisfy formal invariants cleanly (filters OCR noise in source labels)
    ver = verify_extraction(ext.to_dict(), enforce_defaults=True)
    if not ver.passed:
        return None
    return ext


def _normalize_date(raw_date: Any) -> str | None:
    if not raw_date:
        return None
    s = str(raw_date).strip()
    m = re.match(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})$", s)
    if m:
        return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    m = re.match(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{4})$", s)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= a <= 12 and 1 <= b <= 31:
            return f"{y:04d}-{a:02d}-{b:02d}"
        if 1 <= b <= 12 and 1 <= a <= 31:
            return f"{y:04d}-{b:02d}-{a:02d}"
    return None


def convert_invoice_donut_row(ground_truth_json: str) -> VeriDocExtraction | None:
    """Convert one katanaml-org/invoices-donut-data-v1 ground_truth string to VeriDocExtraction."""
    try:
        raw = json.loads(ground_truth_json)
    except json.JSONDecodeError:
        return None
    gt = raw.get("gt_parse", raw)
    if not isinstance(gt, dict):
        return None

    header = gt.get("header") if isinstance(gt.get("header"), dict) else {}
    summary = gt.get("summary") if isinstance(gt.get("summary"), dict) else {}
    items = gt.get("items") or []
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list) or not items:
        return None

    rows: list[list[Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        desc = str(item.get("item_desc") or "").strip()
        qty = _parse_qty(item.get("item_qty"))
        unit_p = _parse_cord_number(item.get("item_net_price"))
        amt = _parse_cord_number(item.get("item_net_worth") or item.get("item_gross_worth"))
        if not desc or amt is None:
            continue
        if unit_p is None:
            unit_p = round(amt / float(qty), 2) if qty else amt
        rows.append([desc, qty, unit_p, amt])

    if not rows:
        return None

    totals: dict[str, Any] = {}
    sub_v = _parse_cord_number(summary.get("total_net_worth"))
    tax_v = _parse_cord_number(summary.get("total_vat"))
    tot_v = _parse_cord_number(summary.get("total_gross_worth"))
    if sub_v is not None:
        totals["subtotal"] = sub_v
    if tax_v is not None:
        totals["tax"] = tax_v
    if tot_v is not None:
        totals["total"] = tot_v

    if "total" not in totals and "subtotal" not in totals:
        return None

    checks: list[dict[str, Any]] = [
        {"kind": "row_mul", "cols": ["qty", "unit_price", "amount"]},
    ]
    if "subtotal" in totals:
        checks.append({"kind": "col_sum", "col": "amount", "equals": "totals.subtotal"})
    if "subtotal" in totals and "tax" in totals and "total" in totals:
        checks.append({"kind": "total_eq", "expr": "subtotal + tax == total"})

    ext = VeriDocExtraction(
        doc_type="invoice",
        metadata={
            "entity": str(header.get("seller") or "").strip() or None,
            "doc_id": str(header.get("invoice_no") or "").strip() or None,
            "date": _normalize_date(header.get("invoice_date")),
            "currency": None,
        },
        columns=["item", "qty", "unit_price", "amount"],
        rows=rows,
        totals=totals,
        checks=checks,
    )
    ver = verify_extraction(ext.to_dict(), enforce_defaults=True)
    if not ver.passed:
        return None
    return ext

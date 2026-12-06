"""Canonical schema, normalization, and prompt templates for VeriDoc-Gemma4."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any

VALID_DOC_TYPES = ("receipt", "invoice", "table", "form")
VALID_CHECK_KINDS = ("row_mul", "row_sum", "col_sum", "total_eq")

EXTRACTION_PROMPT = """Extract all structured data from this document image into compact canonical JSON.

Return ONLY valid JSON with these exact top-level keys:
- "doc_type": one of "receipt", "invoice", "table", "form"
- "metadata": {"entity": string|null, "doc_id": string|null, "date": "YYYY-MM-DD"|null, "currency": string|null}
- "columns": list of column header strings for the main table/line items
- "rows": list of positional value arrays matching "columns" (numbers as JSON numbers, not strings)
- "totals": object mapping summary keys (e.g. "subtotal", "tax", "service", "discount", "total", "gross", "deductions", "net", or column totals) to JSON numbers
- "checks": list of formal arithmetic invariants satisfied by this document, using:
  - {"kind": "row_mul", "cols": ["qty", "unit_price", "amount"]}
  - {"kind": "row_sum", "cols": ["q1", "q2", "q3", "q4"], "total_col": "annual_total"}
  - {"kind": "col_sum", "col": "amount", "equals": "totals.subtotal"}
  - {"kind": "total_eq", "expr": "subtotal + tax + service - discount == total"}

Do not wrap the JSON in markdown fences or add commentary."""

REPAIR_PROMPT_TEMPLATE = """Your previous structured extraction of this document image failed deterministic formal verification.

Previous JSON:
{draft_json}

Deterministic verifier counterexamples:
{diagnostics}

Re-inspect the image carefully, locate the exact misread value(s) or missing/extra row(s), and return ONLY the corrected canonical JSON."""


def to_decimal(val: Any) -> Decimal | None:
    """Convert a JSON number or clean numeric string to Decimal, rejecting bools/NaN/Inf."""
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, Decimal):
        return val if val.is_finite() else None
    if isinstance(val, (int, float)):
        try:
            d = Decimal(str(val))
        except InvalidOperation:
            return None
        return d if d.is_finite() else None
    if isinstance(val, str):
        cleaned = val.strip().replace(",", "").replace(" ", "")
        cleaned = re.sub(r"^[$€£¥₹]|^(USD|EUR|GBP|INR|IDR|JPY)\s*", "", cleaned, flags=re.IGNORECASE)
        if not cleaned:
            return None
        try:
            d = Decimal(cleaned)
        except InvalidOperation:
            return None
        return d if d.is_finite() else None
    return None


def norm_key(text: str) -> str:
    """Normalize a column/field key to lowercase snake_case."""
    s = re.sub(r"[^a-zA-Z0-9]+", "_", str(text).strip().lower()).strip("_")
    return s


def norm_text(val: Any) -> str:
    """Normalize a string cell for comparison."""
    if val is None:
        return ""
    s = str(val).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


@dataclass
class VeriDocExtraction:
    """Canonical structured extraction IR."""

    doc_type: str
    metadata: dict[str, Any] = field(default_factory=dict)
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    totals: dict[str, Any] = field(default_factory=dict)
    checks: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_type": self.doc_type,
            "metadata": self.metadata,
            "columns": self.columns,
            "rows": self.rows,
            "totals": self.totals,
            "checks": self.checks,
        }


def canonical_json(obj: VeriDocExtraction | dict[str, Any]) -> str:
    """Serialize an extraction in compact deterministic JSON to minimize tokens."""
    data = obj.to_dict() if isinstance(obj, VeriDocExtraction) else obj
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def extract_json_block(text: str) -> tuple[str | None, bool]:
    """Extract JSON payload from model output.

    Returns (json_str, is_strict_raw_json).
    """
    raw = text.strip()
    if not raw:
        return None, False

    # Strip Gemma 4 thought block if present (<|channel>thought...<channel|>)
    if "<channel|>" in raw:
        raw = raw.split("<channel|>")[-1].strip()

    if raw.startswith("{") and raw.endswith("}"):
        return raw, True

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL)
    if fenced:
        return fenced.group(1).strip(), False

    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        return raw[start : end + 1], False

    return None, False


def parse_extraction(text: str) -> tuple[dict[str, Any] | None, list[str], bool]:
    """Parse raw model output into a dict plus parse diagnostics and strict-JSON flag."""
    payload, is_strict = extract_json_block(text)
    if payload is None:
        return None, ["JSON_NOT_FOUND: output does not contain a JSON object"], False
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError as exc:
        return None, [f"JSON_PARSE_ERROR: {exc.msg} at pos {exc.pos}"], False
    if not isinstance(parsed, dict):
        return None, ["JSON_TYPE_ERROR: top-level JSON value must be an object"], False
    return parsed, [], is_strict

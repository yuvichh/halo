"""Tier-0 deterministic pre-router + Tier-1/2 VLM verify-and-repair orchestrator.

For native digital spreadsheets/CSVs/JSON, extraction runs purely deterministically
at $0 GPU cost. For visual documents (images/scans/screenshots), routes to the
compact Gemma 4 E2B model with deterministic formal verification and targeted
1-turn self-repair only when an algebraic or schema invariant fails.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from projects.veridoc.schema import (
    EXTRACTION_PROMPT,
    REPAIR_PROMPT_TEMPLATE,
    VeriDocExtraction,
    canonical_json,
    norm_key,
    to_decimal,
)
from projects.veridoc.verifier import VerificationResult, verify_extraction


@dataclass
class PipelineOutput:
    """Output of the hybrid deterministic + VLM extraction pipeline."""

    route: str  # "tier0_deterministic" | "tier1_vlm_pass1" | "tier2_vlm_repaired" | "tier2_vlm_unverified"
    raw_output: str
    verification: VerificationResult
    model_calls: int


def _parse_cell(val: str) -> Any:
    d = to_decimal(val)
    if d is not None:
        return int(d) if d == int(d) else float(d)
    return val.strip()


def extract_csv_deterministic(path: Path) -> VeriDocExtraction:
    """Zero-GPU deterministic extraction + formal check synthesis for CSV/TSV sheets."""
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = list(csv.reader(f, delimiter=delimiter))
    if not reader:
        return VeriDocExtraction(doc_type="table", metadata={"entity": path.stem})

    headers = [h.strip() for h in reader[0]]
    body = reader[1:]
    totals: dict[str, Any] = {}
    rows: list[list[Any]] = []

    for raw_row in body:
        if not any(cell.strip() for cell in raw_row):
            continue
        first = raw_row[0].strip().lower()
        if first in ("total", "grand total", "subtotal", "tax", "discount", "net"):
            for col_name, cell in zip(headers[1:], raw_row[1:]):
                d = to_decimal(cell)
                if d is not None:
                    key = norm_key(first if len(headers) == 2 else col_name)
                    totals[key] = float(d)
            continue
        rows.append([_parse_cell(c) for c in raw_row[: len(headers)]])

    checks: list[dict[str, Any]] = []
    nheaders = [norm_key(h) for h in headers]
    if len(nheaders) >= 4 and nheaders[-1] in ("total", "annual_total", "fy_total", "sum"):
        checks.append({"kind": "row_sum", "cols": nheaders[1:-1], "total_col": nheaders[-1]})
    for col_name in nheaders[1:]:
        if col_name in totals:
            checks.append({"kind": "col_sum", "col": col_name, "equals": f"totals.{col_name}"})

    return VeriDocExtraction(
        doc_type="table",
        metadata={"entity": path.stem, "doc_id": path.name, "date": None, "currency": None},
        columns=headers,
        rows=rows,
        totals=totals,
        checks=checks,
    )


def run_hybrid_pipeline(
    source: Path | Any,
    vlm_generate: Callable[[Any, str], str] | None = None,
    enable_repair: bool = True,
) -> PipelineOutput:
    """Run Tier-0 deterministic extraction when possible, else Tier-1/2 VLM + verifier."""
    if isinstance(source, (str, Path)):
        p = Path(source)
        if p.suffix.lower() in (".csv", ".tsv"):
            ext = extract_csv_deterministic(p)
            raw = canonical_json(ext)
            ver = verify_extraction(raw)
            return PipelineOutput(route="tier0_deterministic", raw_output=raw, verification=ver, model_calls=0)
        if p.suffix.lower() == ".json":
            raw = p.read_text(encoding="utf-8")
            ver = verify_extraction(raw)
            return PipelineOutput(route="tier0_deterministic", raw_output=raw, verification=ver, model_calls=0)

    if vlm_generate is None:
        raise ValueError("Visual input requires a vlm_generate callable")

    # Tier 1: Compact Gemma 4 E2B single-pass extraction
    raw1 = vlm_generate(source, EXTRACTION_PROMPT)
    ver1 = verify_extraction(raw1)
    if ver1.passed or not enable_repair:
        return PipelineOutput(
            route="tier1_vlm_pass1" if ver1.passed else "tier2_vlm_unverified",
            raw_output=raw1,
            verification=ver1,
            model_calls=1,
        )

    # Tier 2: Deterministic counterexample -> targeted 1-turn self-repair
    draft_str = canonical_json(ver1.parsed) if ver1.parsed is not None else raw1[:2000]
    repair_prompt = REPAIR_PROMPT_TEMPLATE.format(
        draft_json=draft_str,
        diagnostics=ver1.format_diagnostics(),
    )
    raw2 = vlm_generate(source, repair_prompt)
    ver2 = verify_extraction(raw2)

    # Keep the repaired output if it improved verification, otherwise keep whichever scored better
    if ver2.passed or (ver2.schema_ok and not ver1.schema_ok):
        return PipelineOutput(
            route="tier2_vlm_repaired" if ver2.passed else "tier2_vlm_unverified",
            raw_output=raw2,
            verification=ver2,
            model_calls=2,
        )
    if ver2.schema_ok and ver1.schema_ok and len(ver2.diagnostics) < len(ver1.diagnostics):
        return PipelineOutput(route="tier2_vlm_unverified", raw_output=raw2, verification=ver2, model_calls=2)
    return PipelineOutput(route="tier2_vlm_unverified", raw_output=raw1, verification=ver1, model_calls=2)

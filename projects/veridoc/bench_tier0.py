"""CPU benchmark for Tier-0 pure-deterministic CSV/TSV extraction & formal verification.

Demonstrates the zero-GPU tier of VeriDoc's hybrid router on native tabular files
(spreadsheets/CSVs/TSVs) using the exact same canonical JSON IR, Decimal formal verifier,
and deterministic scorer as the VLM tiers.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import tempfile
import time
from decimal import Decimal
from pathlib import Path

from projects.veridoc.metrics import score_extraction
from projects.veridoc.router import run_hybrid_pipeline
from projects.veridoc.schema import VeriDocExtraction, canonical_json, norm_key

TIER0_DEPARTMENTS = [
    "Core Infrastructure",
    "Applied Research",
    "Data Engineering",
    "Security Operations",
    "Customer Success",
    "Supply Chain",
    "Field Services",
    "Legal & Compliance",
    "Product Analytics",
    "Cloud Platform",
    "Financial Planning",
    "Quality Assurance",
]


def _build_csv_and_gold(path: Path, rng: random.Random, delimiter: str) -> VeriDocExtraction:
    n_rows = rng.randint(4, 10)
    depts = rng.sample(TIER0_DEPARTMENTS, k=min(n_rows, len(TIER0_DEPARTMENTS)))
    headers = ["Department", "Q1", "Q2", "Q3", "Q4", "Total"]
    rows = []
    col_sums = [Decimal("0")] * 5

    for dept in depts:
        vals = [Decimal(str(rng.randint(15, 250) * 100)) for _ in range(4)]
        row_total = sum(vals, Decimal("0"))
        for i, v in enumerate(vals):
            col_sums[i] += v
        col_sums[4] += row_total
        rows.append([dept, *[int(v) for v in vals], int(row_total)])

    totals = {
        "q1": float(col_sums[0]),
        "q2": float(col_sums[1]),
        "q3": float(col_sums[2]),
        "q4": float(col_sums[3]),
        "total": float(col_sums[4]),
    }

    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter=delimiter)
        w.writerow(headers)
        for r in rows:
            w.writerow(r)
        w.writerow(["Total", *[int(s) for s in col_sums]])

    nheaders = [norm_key(h) for h in headers]
    checks = [{"kind": "row_sum", "cols": nheaders[1:-1], "total_col": nheaders[-1]}]
    for col_name in nheaders[1:]:
        checks.append({"kind": "col_sum", "col": col_name, "equals": f"totals.{col_name}"})

    return VeriDocExtraction(
        doc_type="table",
        metadata={"entity": path.stem, "doc_id": path.name, "date": None, "currency": None},
        columns=headers,
        rows=rows,
        totals=totals,
        checks=checks,
    )


def run_benchmark(n_docs: int = 200, seed: int = 2026) -> dict:
    rng = random.Random(seed)
    vem_hits = 0
    inv_hits = 0
    tot_hits = 0
    f1_sum = 0.0
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for i in range(n_docs):
            is_tsv = i % 2 == 1
            ext = ".tsv" if is_tsv else ".csv"
            p = tmp_dir / f"sheet_{i:04d}{ext}"
            gold = _build_csv_and_gold(p, rng, "\t" if is_tsv else ",")
            out = run_hybrid_pipeline(p, vlm_generate=None)
            assert out.route == "tier0_deterministic"
            assert out.model_calls == 0
            sc = score_extraction(out.raw_output, json.loads(canonical_json(gold)))
            vem_hits += sc.verified_exact_match
            inv_hits += sc.invariants_ok
            tot_hits += sc.totals_exact
            f1_sum += sc.row_cell_f1

    elapsed_s = time.perf_counter() - t0
    return {
        "n_docs": n_docs,
        "route": "tier0_deterministic",
        "gpu_calls": 0,
        "verified_exact_match": round(vem_hits / n_docs, 4),
        "invariants_ok": round(inv_hits / n_docs, 4),
        "totals_exact": round(tot_hits / n_docs, 4),
        "row_cell_f1": round(f1_sum / n_docs, 4),
        "total_wall_s": round(elapsed_s, 4),
        "avg_latency_ms": round(1000.0 * elapsed_s / n_docs, 3),
        "docs_per_sec": round(n_docs / max(elapsed_s, 1e-9), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Tier-0 deterministic CSV/TSV pipeline.")
    parser.add_argument("--n_docs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out_json", type=Path, default=None)
    args = parser.parse_args()
    res = run_benchmark(n_docs=args.n_docs, seed=args.seed)
    print(json.dumps(res, indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

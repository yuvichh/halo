"""Unit tests for VeriDoc schema, deterministic formal verifier, metrics, router, and renderer."""

from __future__ import annotations

import json
from pathlib import Path

from projects.veridoc.metrics import score_extraction
from projects.veridoc.real_adapters import convert_cord_v2_row, convert_invoice_donut_row
from projects.veridoc.router import run_hybrid_pipeline
from projects.veridoc.schema import canonical_json
from projects.veridoc.synth_gen import (
    EVAL_COMPANIES,
    EVAL_ITEMS,
    TRAIN_COMPANIES,
    TRAIN_ITEMS,
    corrupt_extraction,
    generate_synthetic_sample,
)
from projects.veridoc.verifier import verify_extraction


def test_train_eval_vocab_strictly_disjoint() -> None:
    assert set(TRAIN_COMPANIES).isdisjoint(set(EVAL_COMPANIES))
    assert {x[0] for x in TRAIN_ITEMS}.isdisjoint({x[0] for x in EVAL_ITEMS})


def test_synthetic_generator_all_types_pass_verifier() -> None:
    for split in ("train", "eval"):
        for doc_type in ("invoice", "table", "receipt", "form"):
            for i, diff in enumerate(("clean", "scanned", "hard")):
                seed = (10000 if split == "train" else 90000) + i * 17
                sample = generate_synthetic_sample(seed=seed, split=split, doc_type=doc_type, difficulty=diff)
                assert sample.image.size[0] > 200 and sample.image.size[1] > 200
                raw = canonical_json(sample.extraction)
                ver = verify_extraction(raw)
                assert ver.strict_json
                assert ver.passed, f"{sample.sample_id} failed: {ver.diagnostics}"
                assert ver.invariants_checked >= 2
                sc = score_extraction(raw, sample.extraction.to_dict())
                assert sc.verified_exact_match
                assert sc.composite_reward == 1.0


def test_verifier_anti_gaming_default_invariants() -> None:
    """Omitting checks=[] must still trigger inferred algebraic checks and catch bad math."""
    bad_invoice = {
        "doc_type": "invoice",
        "metadata": {"entity": "Acme", "doc_id": "1", "date": "2026-01-01", "currency": "USD"},
        "columns": ["item", "qty", "unit_price", "amount"],
        "rows": [["Cable", 3, 10.0, 35.0]],  # 3*10=30 != 35
        "totals": {"subtotal": 35.0, "tax": 3.5, "discount": 0.0, "total": 40.0},  # 38.5 != 40
        "checks": [],  # Attempt to game by omitting checks
    }
    ver = verify_extraction(bad_invoice)
    assert ver.schema_ok
    assert not ver.invariants_ok
    assert any("ROW_MUL_MISMATCH" in d for d in ver.diagnostics)
    assert any("TOTAL_EQ_MISMATCH" in d for d in ver.diagnostics)


def test_corrupt_and_hybrid_repair_loop() -> None:
    sample = generate_synthetic_sample(seed=90123, split="eval", doc_type="table", difficulty="clean")
    gold_dict = sample.extraction.to_dict()
    bad_dict, diags = corrupt_extraction(gold_dict, seed=7)
    assert diags

    calls = {"n": 0}

    def fake_vlm(_img, prompt: str) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            return canonical_json(bad_dict)
        assert "Deterministic verifier counterexamples" in prompt
        return canonical_json(gold_dict)

    out = run_hybrid_pipeline(sample.image, vlm_generate=fake_vlm, enable_repair=True)
    assert out.route == "tier2_vlm_repaired"
    assert out.model_calls == 2
    assert out.verification.passed
    sc = score_extraction(out.raw_output, gold_dict)
    assert sc.verified_exact_match


def test_tier0_csv_deterministic(tmp_path: Path) -> None:
    p = tmp_path / "budget.csv"
    p.write_text(
        "department,q1,q2,q3,q4,annual_total\n"
        "Alpha,10,20,30,40,100\n"
        "Beta,5,15,25,35,80\n"
        "TOTAL,15,35,55,75,180\n",
        encoding="utf-8",
    )
    out = run_hybrid_pipeline(p, vlm_generate=None)
    assert out.route == "tier0_deterministic"
    assert out.model_calls == 0
    assert out.verification.passed


def test_real_adapters_clean_rows() -> None:
    cord = json.dumps(
        {
            "gt_parse": {
                "menu": [
                    {"nm": "Latte", "cnt": "2", "price": "50,000"},
                    {"nm": "Cake", "cnt": "1", "price": "30,000"},
                ],
                "sub_total": {"subtotal_price": "80,000", "tax_price": "8,000"},
                "total": {"total_price": "88,000"},
            }
        }
    )
    ext = convert_cord_v2_row(cord)
    assert ext is not None
    assert ext.totals["total"] == 88000.0
    assert verify_extraction(ext.to_dict()).passed

    inv = json.dumps(
        {
            "gt_parse": {
                "header": {"seller": "Beta Corp", "invoice_no": "INV-9", "invoice_date": "05/12/2025"},
                "items": [
                    {"item_desc": "Pump", "item_qty": "2", "item_net_price": "50.00", "item_net_worth": "100.00"}
                ],
                "summary": {"total_net_worth": "100.00", "total_vat": "20.00", "total_gross_worth": "120.00"},
            }
        }
    )
    ext2 = convert_invoice_donut_row(inv)
    assert ext2 is not None
    assert ext2.metadata["date"] == "2025-05-12"
    assert verify_extraction(ext2.to_dict()).passed

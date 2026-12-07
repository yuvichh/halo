"""Real-world multimodal document audit & formal verification tasks for VeriAgent.

Wraps real public HF datasets (strict official train vs test split separation):
- naver-clova-ix/cord-v2 (real receipt photos)
- katanaml-org/invoices-donut-data-v1 (real invoice scans)

Tasks use the exact same 6-tool VeriAgentEnv protocol:
  verify_formal(payload=...) -> MUS exact blame localization -> crop_zoom -> fix -> verify_formal -> submit_solution.
"""

from __future__ import annotations

import copy
import json
import random
from typing import Any

from PIL import Image

from projects.veriagent.env import VeriAgentTask
from projects.veriagent.formal_verifier import verify_document_payload
from projects.veridoc.real_adapters import convert_cord_v2_row, convert_invoice_donut_row
from projects.veridoc.synth_gen import corrupt_extraction


def _resize_image(img: Image.Image, max_edge: int = 896) -> Image.Image:
    rgb = img.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_edge:
        scale = max_edge / max(w, h)
        rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    return rgb


def make_doc_audit_task(
    task_id: str,
    domain: str,
    split: str,
    image: Image.Image,
    gold_doc: dict[str, Any],
    candidate_doc: dict[str, Any] | None = None,
) -> VeriAgentTask:
    """Create a VeriAgentTask for real-document formal audit/repair or fresh verified extraction."""
    img = _resize_image(image)
    if candidate_doc is not None:
        cand_json = json.dumps(candidate_doc, ensure_ascii=False, separators=(",", ":"))
        prompt = (
            "Audit and repair the candidate JSON extraction below against the attached real document image. "
            "First call `verify_formal(payload=...)` to check all formal arithmetic/accounting invariants and "
            "localize any failing cell, use `crop_zoom` on the image to verify the true value, fix the JSON, "
            "re-verify with `verify_formal` to get a `proof_id`, and call `submit_solution`.\n\n"
            f"Candidate JSON:\n{cand_json}"
        )
    else:
        prompt = (
            "Extract the structured line-items and totals from the attached real document image into canonical "
            "VeriDoc JSON (`doc_type`, `metadata`, `columns`, `rows`, `totals`, `checks`). "
            "Use `crop_zoom` if fine print is unclear, call `verify_formal(payload=...)` to prove all formal "
            "invariants and obtain a `proof_id`, then call `submit_solution(summary=..., proof_id=..., answer=...)`."
        )
    return VeriAgentTask(
        task_id=task_id,
        family="visual_doc_audit",
        domain=domain,
        split=split,
        prompt=prompt,
        image=img,
        gold_doc=copy.deepcopy(gold_doc),
        initial_doc_candidate=copy.deepcopy(candidate_doc) if candidate_doc is not None else None,
        max_turns=6,
    )


def build_real_doc_audit_tasks(
    split: str,
    max_cord: int = 80,
    max_invoice: int = 40,
    corrupt_fraction: float = 0.6,
    seed: int = 42,
) -> list[VeriAgentTask]:
    """Load real HF document splits (official train/test only, zero leakage) as VeriAgentTasks."""
    from datasets import load_dataset

    if split not in ("train", "eval"):
        raise ValueError(f"split must be 'train' or 'eval', got {split!r}")

    hf_split = "train" if split == "train" else "test"
    rng = random.Random(seed + (0 if split == "train" else 77_000))
    tasks: list[VeriAgentTask] = []

    # 1. CORD-v2 real receipts
    cord_ds = load_dataset("naver-clova-ix/cord-v2", split=hf_split)
    cord_count = 0
    for idx, row in enumerate(cord_ds):
        if cord_count >= max_cord:
            break
        ext = convert_cord_v2_row(row["ground_truth"])
        if ext is None:
            continue
        gold = ext.to_dict()
        if not verify_document_payload(gold, enforce_defaults=True).passed:
            continue
        cand = None
        if rng.random() < corrupt_fraction:
            corrupted, _ = corrupt_extraction(gold, seed=rng.randint(1, 10_000_000))
            if not verify_document_payload(corrupted, enforce_defaults=True).passed:
                cand = corrupted
        tasks.append(
            make_doc_audit_task(
                task_id=f"{split}_doc_cord_{idx:04d}",
                domain="real_cord_audit",
                split=split,
                image=row["image"],
                gold_doc=gold,
                candidate_doc=cand,
            )
        )
        cord_count += 1

    # 2. Invoices-donut real invoices
    inv_ds = load_dataset("katanaml-org/invoices-donut-data-v1", split=hf_split)
    inv_count = 0
    for idx, row in enumerate(inv_ds):
        if inv_count >= max_invoice:
            break
        ext = convert_invoice_donut_row(row["ground_truth"])
        if ext is None:
            continue
        gold = ext.to_dict()
        if not verify_document_payload(gold, enforce_defaults=True).passed:
            continue
        cand = None
        if rng.random() < corrupt_fraction:
            corrupted, _ = corrupt_extraction(gold, seed=rng.randint(1, 10_000_000))
            if not verify_document_payload(corrupted, enforce_defaults=True).passed:
                cand = corrupted
        tasks.append(
            make_doc_audit_task(
                task_id=f"{split}_doc_invoice_{idx:04d}",
                domain="real_invoice_audit",
                split=split,
                image=row["image"],
                gold_doc=gold,
                candidate_doc=cand,
            )
        )
        inv_count += 1

    return tasks

"""Build zero-leakage VeriDoc SFT, SMPO-prompt, and Held-Out Eval datasets.

Mixes:
1. Real public document datasets (official train splits -> train ONLY;
   official validation splits -> SMPO mining; official test splits -> eval ONLY):
   - naver-clova-ix/cord-v2 (real receipt photos)
   - katanaml-org/invoices-donut-data-v1 (real invoice scans)
2. Programmatic synthetic documents, spreadsheets, receipts, and payroll forms
   with strictly disjoint train vs eval vocabularies, layouts, and seed ranges.
3. Deterministic verifier-counterexample self-repair rows (train split only).

Output datasets follow Halo's exact SFT-VLM schema (`images` + `messages`).
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

from datasets import Dataset, Features, Image as HFImage, Sequence, Value, load_dataset
from PIL import Image

from projects.veridoc.real_adapters import convert_cord_v2_row, convert_invoice_donut_row
from projects.veridoc.schema import (
    EXTRACTION_PROMPT,
    REPAIR_PROMPT_TEMPLATE,
    VeriDocExtraction,
    canonical_json,
)
from projects.veridoc.synth_gen import corrupt_extraction, generate_synthetic_sample


def _resize_image(img: Image.Image, max_side: int = 896) -> Image.Image:
    rgb = img.convert("RGB")
    w, h = rgb.size
    if max(w, h) <= max_side:
        return rgb
    scale = max_side / float(max(w, h))
    return rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR)


def _image_to_png_bytes(img: Image.Image) -> dict[str, Any]:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return {"bytes": buf.getvalue(), "path": None}


def _make_sft_row(
    sample_id: str,
    source: str,
    doc_type: str,
    task_kind: str,
    image: Image.Image,
    user_prompt: str,
    target_json: str,
) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "source": source,
        "doc_type": doc_type,
        "task_kind": task_kind,
        "images": [_image_to_png_bytes(_resize_image(image))],
        "messages": [
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": target_json},
        ],
    }


def _make_eval_row(
    sample_id: str,
    source: str,
    doc_type: str,
    difficulty: str,
    image: Image.Image,
    extraction: VeriDocExtraction,
) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "source": source,
        "doc_type": doc_type,
        "difficulty": difficulty,
        "images": [_image_to_png_bytes(_resize_image(image))],
        "gold_json": canonical_json(extraction),
    }


SFT_FEATURES = Features(
    {
        "sample_id": Value("string"),
        "source": Value("string"),
        "doc_type": Value("string"),
        "task_kind": Value("string"),
        "images": Sequence(HFImage()),
        "messages": [{"role": Value("string"), "content": Value("string")}],
    }
)

EVAL_FEATURES = Features(
    {
        "sample_id": Value("string"),
        "source": Value("string"),
        "doc_type": Value("string"),
        "difficulty": Value("string"),
        "images": Sequence(HFImage()),
        "gold_json": Value("string"),
    }
)


def _collect_real_split(
    dataset_id: str,
    split: str,
    adapter_fn,
    source_tag: str,
    max_rows: int | None = None,
) -> list[tuple[str, Image.Image, VeriDocExtraction]]:
    ds = load_dataset(dataset_id, split=split)
    kept: list[tuple[str, Image.Image, VeriDocExtraction]] = []
    for idx, row in enumerate(ds):
        ext = adapter_fn(row["ground_truth"])
        if ext is None:
            continue
        kept.append((f"{source_tag}_{split}_{idx}", row["image"], ext))
        if max_rows is not None and len(kept) >= max_rows:
            break
    print(f"[real] {dataset_id}@{split}: kept {len(kept)}/{len(ds)} formally verified rows")
    return kept


def _collect_general_vqa_replay(docvqa_n: int, aokvqa_n: int) -> list[dict[str, Any]]:
    """Collect general non-JSON VQA replay rows from train splits disjoint from ChartQA@test."""
    rows: list[dict[str, Any]] = []
    if docvqa_n > 0:
        ds = load_dataset("nielsr/docvqa_1200_examples", split="train")
        templates = [
            "Answer the question about this document concisely.\nQuestion: {q}",
            "Read the document image and give only the short answer.\nQuestion: {q}",
            "Question: {q}\nRespond concisely with the exact answer from the document.",
        ]
        count = 0
        for idx, r in enumerate(ds):
            if count >= docvqa_n:
                break
            q_obj = r.get("query")
            q = q_obj.get("en") if isinstance(q_obj, dict) else str(q_obj or "")
            answers = r.get("answers") or []
            ans = str(answers[0]).strip() if answers else ""
            if not q or not ans or r.get("image") is None:
                continue
            prompt = templates[count % len(templates)].format(q=q.strip())
            rows.append(_make_sft_row(f"replay_docvqa_{idx}", "replay_docvqa", "vqa", "vqa", r["image"], prompt, ans))
            count += 1
        print(f"[replay] nielsr/docvqa_1200_examples@train: added {count} rows", flush=True)

    if aokvqa_n > 0:
        ds = load_dataset("HuggingFaceM4/A-OKVQA", split="train")
        templates = [
            "Answer the question about the image concisely with a short phrase.\nQuestion: {q}",
            "Look at the image and answer briefly.\nQuestion: {q}",
        ]
        count = 0
        for idx, r in enumerate(ds):
            if count >= aokvqa_n:
                break
            q = str(r.get("question") or "").strip()
            choices = r.get("choices") or []
            cidx = r.get("correct_choice_idx")
            if not q or cidx is None or not (0 <= int(cidx) < len(choices)) or r.get("image") is None:
                continue
            ans = str(choices[int(cidx)]).strip()
            if not ans:
                continue
            prompt = templates[count % len(templates)].format(q=q)
            rows.append(_make_sft_row(f"replay_aokvqa_{idx}", "replay_aokvqa", "vqa", "vqa", r["image"], prompt, ans))
            count += 1
        print(f"[replay] HuggingFaceM4/A-OKVQA@train: added {count} rows", flush=True)
    return rows


def build_all_datasets(
    out_dir: Path,
    synth_train_n: int = 1600,
    synth_repair_n: int = 480,
    synth_smpo_n: int = 360,
    synth_eval_n: int = 160,
    include_real: bool = True,
    real_cord_repeat: int = 1,
    real_invoice_repeat: int = 1,
    docvqa_replay_n: int = 0,
    aokvqa_replay_n: int = 0,
) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)

    sft_rows: list[dict[str, Any]] = []
    smpo_prompt_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. Real datasets (strict split separation: train / val / test)
    # ------------------------------------------------------------------
    if include_real:
        for sid, img, ext in _collect_real_split("naver-clova-ix/cord-v2", "train", convert_cord_v2_row, "real_cord"):
            for rep in range(real_cord_repeat):
                tag = sid if rep == 0 else f"{sid}_r{rep}"
                sft_rows.append(
                    _make_sft_row(tag, "real_cord", ext.doc_type, "extract", img, EXTRACTION_PROMPT, canonical_json(ext))
                )
            # Also create a deterministic repair turn on 25% of real receipts
            if hash(sid) % 4 == 0:
                bad_dict, diags = corrupt_extraction(ext.to_dict(), seed=abs(hash(sid)) % 100000)
                if diags:
                    rprompt = REPAIR_PROMPT_TEMPLATE.format(
                        draft_json=canonical_json(bad_dict),
                        diagnostics="\n".join(f"- {d}" for d in diags[:10]),
                    )
                    sft_rows.append(
                        _make_sft_row(
                            f"{sid}_repair", "real_cord", ext.doc_type, "repair", img, rprompt, canonical_json(ext)
                        )
                    )

        for sid, img, ext in _collect_real_split("naver-clova-ix/cord-v2", "validation", convert_cord_v2_row, "real_cord"):
            smpo_prompt_rows.append(_make_eval_row(sid, "real_cord", ext.doc_type, "real", img, ext))

        for sid, img, ext in _collect_real_split("naver-clova-ix/cord-v2", "test", convert_cord_v2_row, "real_cord"):
            eval_rows.append(_make_eval_row(sid, "real_cord", ext.doc_type, "real", img, ext))

        for sid, img, ext in _collect_real_split(
            "katanaml-org/invoices-donut-data-v1", "train", convert_invoice_donut_row, "real_invoice"
        ):
            for rep in range(real_invoice_repeat):
                tag = sid if rep == 0 else f"{sid}_r{rep}"
                sft_rows.append(
                    _make_sft_row(tag, "real_invoice", ext.doc_type, "extract", img, EXTRACTION_PROMPT, canonical_json(ext))
                )
            if real_invoice_repeat > 1 and hash(sid) % 3 == 0:
                bad_dict, diags = corrupt_extraction(ext.to_dict(), seed=abs(hash(sid)) % 100000)
                if diags:
                    rprompt = REPAIR_PROMPT_TEMPLATE.format(
                        draft_json=canonical_json(bad_dict),
                        diagnostics="\n".join(f"- {d}" for d in diags[:10]),
                    )
                    sft_rows.append(
                        _make_sft_row(
                            f"{sid}_repair", "real_invoice", ext.doc_type, "repair", img, rprompt, canonical_json(ext)
                        )
                    )

        for sid, img, ext in _collect_real_split(
            "katanaml-org/invoices-donut-data-v1", "validation", convert_invoice_donut_row, "real_invoice"
        ):
            smpo_prompt_rows.append(_make_eval_row(sid, "real_invoice", ext.doc_type, "real", img, ext))

        for sid, img, ext in _collect_real_split(
            "katanaml-org/invoices-donut-data-v1", "test", convert_invoice_donut_row, "real_invoice"
        ):
            eval_rows.append(_make_eval_row(sid, "real_invoice", ext.doc_type, "real", img, ext))

    # ------------------------------------------------------------------
    # 1b. Optional general VLM non-regression replay (never touches ChartQA)
    # ------------------------------------------------------------------
    if docvqa_replay_n > 0 or aokvqa_replay_n > 0:
        sft_rows.extend(_collect_general_vqa_replay(docvqa_replay_n, aokvqa_replay_n))

    # ------------------------------------------------------------------
    # 2. Synthetic SFT train (seeds 10000..10000+synth_train_n)
    # ------------------------------------------------------------------
    print(f"[synth] generating {synth_train_n} train + {synth_repair_n} repair + {synth_smpo_n} smpo + {synth_eval_n} eval...", flush=True)
    doc_types = ("invoice", "table", "receipt", "form")
    for i in range(synth_train_n):
        dt = doc_types[i % len(doc_types)]
        sample = generate_synthetic_sample(seed=10000 + i, split="train", doc_type=dt)
        sft_rows.append(
            _make_sft_row(
                sample.sample_id,
                f"synth_{dt}",
                dt,
                "extract",
                sample.image,
                EXTRACTION_PROMPT,
                canonical_json(sample.extraction),
            )
        )

    # 3. Synthetic Verifier-Feedback Self-Repair rows (seeds 20000..)
    for i in range(synth_repair_n):
        dt = doc_types[i % len(doc_types)]
        sample = generate_synthetic_sample(seed=20000 + i, split="train", doc_type=dt)
        gold_dict = sample.extraction.to_dict()
        bad_dict, diags = corrupt_extraction(gold_dict, seed=25000 + i)
        if not diags:
            continue
        rprompt = REPAIR_PROMPT_TEMPLATE.format(
            draft_json=canonical_json(bad_dict),
            diagnostics="\n".join(f"- {d}" for d in diags[:10]),
        )
        sft_rows.append(
            _make_sft_row(
                f"{sample.sample_id}_repair",
                f"synth_{dt}",
                dt,
                "repair",
                sample.image,
                rprompt,
                canonical_json(sample.extraction),
            )
        )

    # 4. Synthetic SMPO mining prompts (seeds 30000.., train vocab, distinct from SFT)
    for i in range(synth_smpo_n):
        dt = doc_types[i % len(doc_types)]
        diff = ("scanned", "hard", "clean")[i % 3]
        sample = generate_synthetic_sample(seed=30000 + i, split="train", doc_type=dt, difficulty=diff)
        smpo_prompt_rows.append(
            _make_eval_row(sample.sample_id, f"synth_{dt}", dt, diff, sample.image, sample.extraction)
        )

    # 5. Held-out Synthetic Eval Suite (seeds 90000.., STRICTLY DISJOINT eval vocab/palettes)
    for i in range(synth_eval_n):
        dt = doc_types[i % len(doc_types)]
        diff = ("clean", "scanned", "hard")[i % 3]
        sample = generate_synthetic_sample(seed=90000 + i, split="eval", doc_type=dt, difficulty=diff)
        eval_rows.append(
            _make_eval_row(sample.sample_id, f"synth_{dt}", dt, diff, sample.image, sample.extraction)
        )

    print(
        f"[save] converting to Arrow: sft={len(sft_rows)} smpo_prompts={len(smpo_prompt_rows)} eval={len(eval_rows)}",
        flush=True,
    )
    # Shuffle SFT train deterministically and save splits
    sft_ds = Dataset.from_list(sft_rows, features=SFT_FEATURES).shuffle(seed=42)
    smpo_prompts_ds = Dataset.from_list(smpo_prompt_rows, features=EVAL_FEATURES)
    eval_ds = Dataset.from_list(eval_rows, features=EVAL_FEATURES)

    sft_path = out_dir / "sft_train"
    smpo_prompts_path = out_dir / "smpo_prompts"
    eval_path = out_dir / "eval_suite"

    sft_ds.save_to_disk(str(sft_path))
    smpo_prompts_ds.save_to_disk(str(smpo_prompts_path))
    eval_ds.save_to_disk(str(eval_path))

    # Also write parquet exports for easy HuggingFace Hub upload / Halo local parquet load
    (out_dir / "parquet").mkdir(exist_ok=True)
    sft_ds.to_parquet(str(out_dir / "parquet" / "sft_train.parquet"))
    smpo_prompts_ds.to_parquet(str(out_dir / "parquet" / "smpo_prompts.parquet"))
    eval_ds.to_parquet(str(out_dir / "parquet" / "eval_suite.parquet"))

    summary = {
        "sft_train_rows": len(sft_ds),
        "smpo_prompts_rows": len(smpo_prompts_ds),
        "eval_suite_rows": len(eval_ds),
    }
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[build_datasets] complete:", json.dumps(summary), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build VeriDoc SFT, SMPO-prompt, and Eval datasets.")
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--synth_train_n", type=int, default=1600)
    parser.add_argument("--synth_repair_n", type=int, default=480)
    parser.add_argument("--synth_smpo_n", type=int, default=360)
    parser.add_argument("--synth_eval_n", type=int, default=160)
    parser.add_argument("--no_real", action="store_true")
    args = parser.parse_args()
    build_all_datasets(
        out_dir=args.out_dir,
        synth_train_n=args.synth_train_n,
        synth_repair_n=args.synth_repair_n,
        synth_smpo_n=args.synth_smpo_n,
        synth_eval_n=args.synth_eval_n,
        include_real=not args.no_real,
    )


if __name__ == "__main__":
    main()

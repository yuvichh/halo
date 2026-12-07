"""Build zero-leakage VeriAgent-Gemma4-E2B datasets for Halo VLM SFT, Stage-2 RL/DPO, and 3-seed Eval.

Outputs under --output_dir:
  - sft_train/     : Verified multi-turn agent trajectories (code_bugfix + visual_code + real doc_audit)
                     + zero-leakage general VQA replay (DocVQA@train, A-OKVQA@train)
                     + zero-leakage general Python replay (MBPP@train)
  - sft_val/       : Validation split from train-only domains (never touches eval domains/splits)
  - rl_prompts.json: Held-out train-domain + official val-split tasks for Stage-2 on-policy rollouts
  - eval_tasks.json: Strictly unseen eval domains + official CORD-v2/invoices-donut test splits
                     (+ images stored cleanly alongside in eval_images/)
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from datasets import Dataset, Features, Sequence, Value
from datasets import Image as ImageFeature
from PIL import Image

from projects.veriagent.env import VeriAgentTask
from projects.veriagent.tasks.code_tasks import build_code_tasks
from projects.veriagent.tasks.doc_audit_tasks import build_real_doc_audit_tasks
from projects.veriagent.tasks.visual_code_tasks import build_visual_code_tasks
from projects.veriagent.trajectory_synth import synthesize_verified_trajectory


def _resize_rgb(img: Image.Image, max_edge: int = 896) -> Image.Image:
    rgb = img.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_edge:
        scale = max_edge / max(w, h)
        rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    return rgb


def _build_general_vqa_replay(max_docvqa: int, max_aokvqa: int, rng: random.Random) -> list[dict[str, Any]]:
    """Zero-leakage general VQA replay (never touches ChartQA or any eval split)."""
    from datasets import load_dataset

    rows: list[dict[str, Any]] = []
    if max_docvqa > 0:
        ds = load_dataset("nielsr/docvqa_1200_examples", split="train")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        for idx in idxs[:max_docvqa]:
            ex = ds[idx]
            q = ex.get("query", {})
            q_text = q.get("en", "") if isinstance(q, dict) else str(q or "")
            answers = ex.get("answers") or []
            ans = str(answers[0]).strip() if answers else ""
            img = ex.get("image")
            if not q_text or not ans or img is None:
                continue
            rows.append(
                {
                    "task_id": f"replay_docvqa_{idx:04d}",
                    "family": "replay_vqa",
                    "domain": "docvqa_train",
                    "messages": [
                        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"{q_text}\nAnswer concisely."}]},
                        {"role": "assistant", "content": [{"type": "text", "text": ans}]},
                    ],
                    "images": [_resize_rgb(img)],
                    "should_escalate": False,
                }
            )

    if max_aokvqa > 0:
        ds = load_dataset("HuggingFaceM4/A-OKVQA", split="train")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        for idx in idxs[:max_aokvqa]:
            ex = ds[idx]
            q_text = str(ex.get("question") or "").strip()
            choices = ex.get("choices") or []
            ci = ex.get("correct_choice_idx")
            img = ex.get("image")
            if not q_text or img is None or not choices or ci is None or not (0 <= int(ci) < len(choices)):
                continue
            ans = str(choices[int(ci)]).strip()
            rows.append(
                {
                    "task_id": f"replay_aokvqa_{idx:05d}",
                    "family": "replay_vqa",
                    "domain": "aokvqa_train",
                    "messages": [
                        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"{q_text}\nAnswer briefly."}]},
                        {"role": "assistant", "content": [{"type": "text", "text": ans}]},
                    ],
                    "images": [_resize_rgb(img)],
                    "should_escalate": False,
                }
            )
    return rows


def _build_general_code_replay(max_mbpp: int, rng: random.Random) -> list[dict[str, Any]]:
    """Zero-leakage general Python replay from MBPP train split ONLY (never MBPP test)."""
    from datasets import load_dataset

    rows: list[dict[str, Any]] = []
    if max_mbpp <= 0:
        return rows
    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="train")
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    for idx in idxs[:max_mbpp]:
        ex = ds[idx]
        prompt = str(ex.get("prompt") or "").strip()
        code = str(ex.get("code") or "").strip()
        if not prompt or not code:
            continue
        rows.append(
            {
                "task_id": f"replay_mbpp_{idx:04d}",
                "family": "replay_code",
                "domain": "mbpp_train",
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": f"Write a clean Python solution:\n{prompt}"}],
                    },
                    {"role": "assistant", "content": [{"type": "text", "text": f"```python\n{code}\n```"}]},
                ],
                "images": [],
                "should_escalate": False,
            }
        )
    return rows


def serialize_tasks(tasks: list[VeriAgentTask], out_json: Path, img_dir: Path) -> None:
    """Serialize VeriAgentTask objects cleanly to JSON + PNG images on disk."""
    img_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for t in tasks:
        img_rel = None
        if t.image is not None:
            img_name = f"{t.task_id}.png"
            t.image.convert("RGB").save(img_dir / img_name, format="PNG")
            img_rel = f"{img_dir.name}/{img_name}"
        records.append(
            {
                "task_id": t.task_id,
                "family": t.family,
                "domain": t.domain,
                "split": t.split,
                "prompt": t.prompt,
                "should_escalate": t.should_escalate,
                "expected_contradiction_keywords": t.expected_contradiction_keywords,
                "files": t.files,
                "read_only_files": sorted(t.read_only_files),
                "formal_spec_code": t.formal_spec_code,
                "gold_patches": t.gold_patches,
                "image_rel_path": img_rel,
                "gold_doc": t.gold_doc,
                "initial_doc_candidate": t.initial_doc_candidate,
                "max_turns": t.max_turns,
            }
        )
    out_json.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


def load_serialized_tasks(json_path: Path) -> list[VeriAgentTask]:
    """Load VeriAgentTask objects serialized by serialize_tasks."""
    base_dir = json_path.parent
    records = json.loads(json_path.read_text(encoding="utf-8"))
    tasks: list[VeriAgentTask] = []
    for r in records:
        img = None
        if r.get("image_rel_path"):
            img = Image.open(base_dir / r["image_rel_path"]).convert("RGB")
        tasks.append(
            VeriAgentTask(
                task_id=r["task_id"],
                family=r["family"],
                domain=r["domain"],
                split=r["split"],
                prompt=r["prompt"],
                should_escalate=bool(r.get("should_escalate", False)),
                expected_contradiction_keywords=list(r.get("expected_contradiction_keywords") or []),
                files=dict(r.get("files") or {}),
                read_only_files=set(r.get("read_only_files") or []),
                formal_spec_code=r.get("formal_spec_code"),
                gold_patches=dict(r.get("gold_patches") or {}),
                image=img,
                gold_doc=r.get("gold_doc"),
                initial_doc_candidate=r.get("initial_doc_candidate"),
                max_turns=int(r.get("max_turns", 8)),
            )
        )
    return tasks


def _to_hf_sft_dataset(rows: list[dict[str, Any]]) -> Dataset:
    """Convert synthesized trajectories to a pinned-schema HF Dataset for Halo VLM SFT."""
    # Store messages as JSON string? No — Halo's VLMDataCollator expects list[dict] or JSON string.
    # Storing `messages` as JSON string cleanly avoids Arrow struct mismatch across text-only vs image parts,
    # and Halo's resolve_json_value() parses JSON conversation strings natively!
    clean_rows = [
        {
            "task_id": r["task_id"],
            "family": r["family"],
            "domain": r["domain"],
            "messages": json.dumps(r["messages"], ensure_ascii=False),
            "images": r["images"],
        }
        for r in rows
    ]
    features = Features(
        {
            "task_id": Value("string"),
            "family": Value("string"),
            "domain": Value("string"),
            "messages": Value("string"),
            "images": Sequence(ImageFeature()),
        }
    )
    return Dataset.from_list(clean_rows, features=features)


def build_all_datasets(
    output_dir: Path,
    seed: int = 42,
    code_per_domain: int = 40,
    visual_code_per_domain: int = 50,
    real_cord_train: int = 220,
    real_invoice_train: int = 140,
    replay_docvqa: int = 120,
    replay_aokvqa: int = 120,
    replay_mbpp: int = 120,
    eval_code_per_domain: int = 6,
    eval_visual_code_per_domain: int = 6,
    eval_real_cord: int = 30,
    eval_real_invoice: int = 20,
    skip_hf_datasets: bool = False,
) -> dict[str, Any]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    parquet_dir = out / "parquet"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # 1. Build SFT train tasks (train domains ONLY)
    train_code_tasks = build_code_tasks("train", per_domain=code_per_domain, seed=seed)
    train_vcode_tasks = build_visual_code_tasks("train", per_domain=visual_code_per_domain, seed=seed)
    train_doc_tasks = (
        []
        if skip_hf_datasets
        else build_real_doc_audit_tasks(
            "train",
            max_cord=real_cord_train,
            max_invoice=real_invoice_train,
            corrupt_fraction=0.65,
            seed=seed,
        )
    )

    sft_rows: list[dict[str, Any]] = []
    for t in train_code_tasks:
        row = synthesize_verified_trajectory(
            t,
            rng,
            inject_error_recovery=(not t.should_escalate and rng.random() < 0.55),
            use_crop_zoom=False,
        )
        if row is not None:
            sft_rows.append(row)

    for t in train_vcode_tasks:
        row = synthesize_verified_trajectory(
            t,
            rng,
            inject_error_recovery=(not t.should_escalate and rng.random() < 0.55),
            use_crop_zoom=(rng.random() < 0.50),
        )
        if row is not None:
            sft_rows.append(row)

    for t in train_doc_tasks:
        row = synthesize_verified_trajectory(
            t,
            rng,
            inject_error_recovery=False,
            use_crop_zoom=(rng.random() < 0.70),
        )
        if row is not None:
            sft_rows.append(row)

    if not skip_hf_datasets:
        sft_rows.extend(_build_general_vqa_replay(replay_docvqa, replay_aokvqa, rng))
        sft_rows.extend(_build_general_code_replay(replay_mbpp, rng))

    rng.shuffle(sft_rows)
    n_val = max(10, int(0.05 * len(sft_rows))) if len(sft_rows) > 20 else max(1, len(sft_rows) // 5)
    val_rows = sft_rows[:n_val]
    train_rows = sft_rows[n_val:]

    train_ds = _to_hf_sft_dataset(train_rows)
    val_ds = _to_hf_sft_dataset(val_rows)
    train_ds.save_to_disk(str(out / "sft_train"))
    val_ds.save_to_disk(str(out / "sft_val"))
    train_ds.to_parquet(str(parquet_dir / "sft_train.parquet"))
    val_ds.to_parquet(str(parquet_dir / "sft_val.parquet"))

    # 2. Build RL/SMPO rollout prompt set (disjoint seeds on train domains + official val splits -> ZERO eval leakage)
    rl_tasks = (
        build_code_tasks("train", per_domain=max(4, eval_code_per_domain), seed=seed + 55_555)
        + build_visual_code_tasks("train", per_domain=max(4, eval_visual_code_per_domain), seed=seed + 55_555)
    )
    if not skip_hf_datasets:
        from datasets import load_dataset
        from projects.veriagent.formal_verifier import verify_document_payload
        from projects.veriagent.tasks.doc_audit_tasks import make_doc_audit_task
        from projects.veridoc.real_adapters import convert_cord_v2_row, convert_invoice_donut_row
        from projects.veridoc.synth_gen import corrupt_extraction

        rl_rng = random.Random(seed + 88_888)
        for ds_name, conv_fn, dom, cap in [
            ("naver-clova-ix/cord-v2", convert_cord_v2_row, "real_cord_audit", 35),
            ("katanaml-org/invoices-donut-data-v1", convert_invoice_donut_row, "real_invoice_audit", 25),
        ]:
            ds = load_dataset(ds_name, split="validation")
            cnt = 0
            for idx, r in enumerate(ds):
                if cnt >= cap:
                    break
                ext = conv_fn(r["ground_truth"])
                if ext is None:
                    continue
                gold = ext.to_dict()
                if not verify_document_payload(gold).passed:
                    continue
                cand = None
                if rl_rng.random() < 0.65:
                    cor, _ = corrupt_extraction(gold, seed=rl_rng.randint(1, 10_000_000))
                    if not verify_document_payload(cor).passed:
                        cand = cor
                rl_tasks.append(make_doc_audit_task(f"rl_{dom}_{idx:04d}", dom, "train", r["image"], gold, cand))
                cnt += 1

    serialize_tasks(rl_tasks, out / "rl_tasks.json", out / "rl_images")

    # 3. Build STRICTLY HELD-OUT EVAL SUITE (100% unseen code/visual domains + official test splits)
    eval_tasks = (
        build_code_tasks("eval", per_domain=eval_code_per_domain, seed=seed)
        + build_visual_code_tasks("eval", per_domain=eval_visual_code_per_domain, seed=seed)
    )
    if not skip_hf_datasets:
        eval_tasks.extend(
            build_real_doc_audit_tasks(
                "eval",
                max_cord=eval_real_cord,
                max_invoice=eval_real_invoice,
                corrupt_fraction=0.65,
                seed=seed,
            )
        )

    # Automated zero-leakage assertions
    train_code_vcode_domains = {
        r["domain"] for r in sft_rows if r["family"] in ("code_bugfix", "visual_code")
    }
    eval_code_vcode_domains = {
        t.domain for t in eval_tasks if t.family in ("code_bugfix", "visual_code")
    }
    overlap = train_code_vcode_domains & eval_code_vcode_domains
    if overlap:
        raise AssertionError(f"Zero-leakage violation: overlapping train/eval domains {overlap}")
    rl_ids = {t.task_id for t in rl_tasks}
    eval_ids = {t.task_id for t in eval_tasks}
    if rl_ids & eval_ids:
        raise AssertionError(f"Zero-leakage violation: overlapping RL/eval task_ids {rl_ids & eval_ids}")

    serialize_tasks(eval_tasks, out / "eval_tasks.json", out / "eval_images")

    by_family: dict[str, int] = {}
    for r in train_rows:
        by_family[r["family"]] = by_family.get(r["family"], 0) + 1
    rl_by_family: dict[str, int] = {}
    for t in rl_tasks:
        rl_by_family[t.family] = rl_by_family.get(t.family, 0) + 1
    eval_by_family: dict[str, int] = {}
    for t in eval_tasks:
        eval_by_family[t.family] = eval_by_family.get(t.family, 0) + 1
    summary = {
        "sft_train_total": len(train_rows),
        "sft_val_total": len(val_rows),
        "sft_train_by_family": by_family,
        "rl_tasks_total": len(rl_tasks),
        "rl_tasks_by_family": rl_by_family,
        "eval_tasks_total": len(eval_tasks),
        "eval_tasks_by_family": eval_by_family,
        "train_domains_count": len(train_code_vcode_domains),
        "eval_domains_count": len(eval_code_vcode_domains),
        "domain_overlap": sorted(overlap),
    }
    (out / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build VeriAgent-Gemma4-E2B datasets.")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--code_per_domain", type=int, default=40)
    parser.add_argument("--visual_code_per_domain", type=int, default=50)
    parser.add_argument("--real_cord_train", type=int, default=220)
    parser.add_argument("--real_invoice_train", type=int, default=140)
    parser.add_argument("--replay_docvqa", type=int, default=120)
    parser.add_argument("--replay_aokvqa", type=int, default=120)
    parser.add_argument("--replay_mbpp", type=int, default=120)
    parser.add_argument("--eval_code_per_domain", type=int, default=6)
    parser.add_argument("--eval_visual_code_per_domain", type=int, default=6)
    parser.add_argument("--eval_real_cord", type=int, default=30)
    parser.add_argument("--eval_real_invoice", type=int, default=20)
    parser.add_argument("--skip_hf_datasets", action="store_true", help="CPU-only smoke test without downloading HF datasets.")
    args = parser.parse_args()

    build_all_datasets(
        output_dir=args.output_dir,
        seed=args.seed,
        code_per_domain=args.code_per_domain,
        visual_code_per_domain=args.visual_code_per_domain,
        real_cord_train=args.real_cord_train,
        real_invoice_train=args.real_invoice_train,
        replay_docvqa=args.replay_docvqa,
        replay_aokvqa=args.replay_aokvqa,
        replay_mbpp=args.replay_mbpp,
        eval_code_per_domain=args.eval_code_per_domain,
        eval_visual_code_per_domain=args.eval_visual_code_per_domain,
        eval_real_cord=args.eval_real_cord,
        eval_real_invoice=args.eval_real_invoice,
        skip_hf_datasets=args.skip_hf_datasets,
    )


if __name__ == "__main__":
    main()

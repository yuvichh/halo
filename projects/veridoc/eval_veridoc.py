"""One-command reproducible 3-seed deterministic evaluator for VeriDoc-Gemma4.

Evaluates:
1. VeriDoc Held-Out Suite (real CORD-v2 test + real Invoices test + disjoint synthetic
   invoices, 2D-sum spreadsheets, thermal receipts, and payroll forms) across 3 seeds,
   measuring PAIRED Pass-1 and Pass-1 + Deterministic Verifier Self-Repair.
2. General VLM Non-Regression Check on untouched HuggingFaceM4/ChartQA test[:60].

Uses batched left-padded generation for fast execution (~5 min for 3 seeds on 1x H100).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset, load_from_disk
from peft import PeftModel
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

from projects.veridoc.metrics import score_extraction
from projects.veridoc.schema import (
    EXTRACTION_PROMPT,
    REPAIR_PROMPT_TEMPLATE,
    canonical_json,
    to_decimal,
)
from projects.veridoc.verifier import verify_extraction


def load_gemma4_vlm(model_id: str, adapter_path: str | None = None):
    """Load Gemma 4 E2B (with optional LoRA adapter) safely with audio-tower eager fallback."""
    cfg = AutoConfig.from_pretrained(model_id)
    attn_impl: str | dict[str, str | None] = "sdpa"
    if getattr(cfg, "audio_config", None) is not None:
        present = [name for name in cfg.sub_configs if getattr(cfg, name, None) is not None]
        attn_impl = {"": "sdpa", **{name: (None if name == "audio_config" else "sdpa") for name in present}}

    processor = AutoProcessor.from_pretrained(adapter_path or model_id)
    if getattr(processor, "tokenizer", None) is not None:
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token_id is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token

    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        device_map="auto",
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
    model.eval()
    return model, processor


@torch.inference_mode()
def generate_batch(
    model,
    processor,
    images: list[Any],
    prompts: list[str],
    seed: int,
    max_new_tokens: int = 768,
    temperature: float = 0.2,
) -> list[tuple[str, int, float]]:
    """Run batched left-padded generation, returning [(text, gen_tokens, per_item_s), ...]."""
    assert len(images) == len(prompts)
    if not images:
        return []

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    texts = []
    for prompt_text in prompts:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        texts.append(
            processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )

    inputs = processor(text=texts, images=[[img] for img in images], padding=True, return_tensors="pt").to(model.device)
    prompt_len = inputs["input_ids"].shape[1]

    t0 = time.perf_counter()
    do_sample = temperature > 0.0
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "use_cache": True,
        "pad_token_id": processor.tokenizer.pad_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.95
    out_ids = model.generate(**inputs, **gen_kwargs)
    per_item_s = (time.perf_counter() - t0) / len(images)

    results: list[tuple[str, int, float]] = []
    eos_id = processor.tokenizer.eos_token_id
    pad_id = processor.tokenizer.pad_token_id
    for i in range(len(images)):
        new_ids = out_ids[i, prompt_len:]
        # Count non-pad generated tokens
        n_tok = int(((new_ids != pad_id) & (new_ids != eos_id)).sum().item()) + 1
        decoded = processor.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        results.append((decoded, n_tok, per_item_s))
    return results


def _chartqa_match(pred: str, gold_labels: list[str]) -> bool:
    """Standard ChartQA relaxed accuracy (5% numeric tolerance or exact normalized string)."""
    cleaned = pred.strip()
    if "<channel|>" in cleaned:
        cleaned = cleaned.split("<channel|>")[-1].strip()
    candidates = [cleaned, cleaned.splitlines()[-1].strip() if cleaned.splitlines() else cleaned]
    nums_in_pred = re.findall(r"-?\d+(?:\.\d+)?%?", cleaned)
    if nums_in_pred:
        candidates.append(nums_in_pred[-1])

    for gold in gold_labels:
        g_norm = str(gold).strip().lower().rstrip("%")
        g_dec = to_decimal(g_norm)
        for cand in candidates:
            c_norm = cand.strip().lower().strip(".").rstrip("%")
            if c_norm == g_norm:
                return True
            if g_dec is not None:
                c_dec = to_decimal(c_norm)
                if c_dec is not None:
                    if g_dec == 0:
                        if abs(c_dec) <= 1e-6:
                            return True
                    elif abs(c_dec - g_dec) / abs(g_dec) <= 0.05:
                        return True
    return False


def eval_chartqa_non_regression(
    model,
    processor,
    n_samples: int = 60,
    seed: int = 42,
    batch_size: int = 8,
) -> dict[str, Any]:
    ds = load_dataset("HuggingFaceM4/ChartQA", split=f"test[:{n_samples}]")
    hits = 0
    for start in range(0, len(ds), batch_size):
        chunk = [ds[i] for i in range(start, min(start + batch_size, len(ds)))]
        imgs = [r["image"].convert("RGB") for r in chunk]
        prompts = [
            f"Answer the following question about the chart concisely with only the final value or short answer.\nQuestion: {r['query']}"
            for r in chunk
        ]
        outs = generate_batch(model, processor, imgs, prompts, seed=seed + start, max_new_tokens=64, temperature=0.0)
        for row, (pred, _, _) in zip(chunk, outs):
            labels = row["label"] if isinstance(row["label"], list) else [row["label"]]
            if _chartqa_match(pred, labels):
                hits += 1
    acc = hits / len(ds) if len(ds) else 0.0
    return {"dataset": "HuggingFaceM4/ChartQA@test", "n": len(ds), "relaxed_accuracy": round(acc, 4)}


def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(len(items), 1)
    return {
        "n": len(items),
        "strict_json": round(sum(r["strict_json"] for r in items) / n, 4),
        "schema_ok": round(sum(r["schema_ok"] for r in items) / n, 4),
        "invariants_ok": round(sum(r["invariants_ok"] for r in items) / n, 4),
        "totals_exact": round(sum(r["totals_exact"] for r in items) / n, 4),
        "row_cell_f1": round(sum(r["row_cell_f1"] for r in items) / n, 4),
        "numeric_exact_acc": round(sum(r["numeric_exact_acc"] for r in items) / n, 4),
        "verified_exact_match": round(sum(r["verified_exact_match"] for r in items) / n, 4),
        "composite_reward": round(sum(r["composite_reward"] for r in items) / n, 4),
        "pass1_verified_rate": round(sum(1 for r in items if r["route"] == "tier1_vlm_pass1") / n, 4),
        "repaired_rate": round(sum(1 for r in items if r["route"] == "tier2_vlm_repaired") / n, 4),
        "avg_model_calls": round(sum(r["model_calls"] for r in items) / n, 4),
        "avg_output_tokens": round(sum(r["output_tokens"] for r in items) / n, 1),
        "avg_latency_s": round(sum(r["latency_s"] for r in items) / n, 3),
    }


def _make_record(row: dict[str, Any], raw: str, route: str, calls: int, tokens: int, latency_s: float) -> dict[str, Any]:
    gold = json.loads(row["gold_json"])
    sc = score_extraction(raw, gold)
    return {
        "sample_id": row["sample_id"],
        "source": row["source"],
        "doc_type": row["doc_type"],
        "difficulty": row["difficulty"],
        "route": route,
        "model_calls": calls,
        "output_tokens": tokens,
        "latency_s": round(latency_s, 4),
        "strict_json": sc.strict_json,
        "schema_ok": sc.schema_ok,
        "invariants_ok": sc.invariants_ok,
        "totals_exact": sc.totals_exact,
        "row_cell_f1": round(sc.row_cell_f1, 4),
        "numeric_exact_acc": round(sc.numeric_exact_acc, 4),
        "metadata_acc": round(sc.metadata_acc, 4),
        "verified_exact_match": sc.verified_exact_match,
        "composite_reward": sc.composite_reward,
    }


def evaluate_seed_paired(
    model,
    processor,
    eval_ds,
    seed: int,
    batch_size: int,
    temperature: float,
    max_new_tokens: int,
    enable_repair: bool,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Run Pass-1 once in batches, then optionally run deterministic verify-and-repair on failures."""
    n = len(eval_ds)
    pass1_raws: list[str] = []
    pass1_toks: list[int] = []
    pass1_lats: list[float] = []
    images_cache: list[Any] = []
    rows_meta: list[dict[str, Any]] = []

    for start in range(0, n, batch_size):
        chunk = [eval_ds[i] for i in range(start, min(start + batch_size, n))]
        imgs = [r["images"][0].convert("RGB") for r in chunk]
        prompts = [EXTRACTION_PROMPT] * len(chunk)
        outs = generate_batch(
            model,
            processor,
            imgs,
            prompts,
            seed=seed * 10000 + start,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        for row, img, (txt, ntok, dt) in zip(chunk, imgs, outs):
            rows_meta.append(row)
            images_cache.append(img)
            pass1_raws.append(txt)
            pass1_toks.append(ntok)
            pass1_lats.append(dt)
        print(
            f"  [seed={seed} pass1 {min(start + batch_size, n)}/{n}] "
            f"batch_dt={outs[0][2] * len(chunk):.1f}s avg_tok={sum(o[1] for o in outs)/len(outs):.0f}",
            flush=True,
        )

    # Score Pass-1 and identify items needing Tier-2 deterministic repair
    p1_records: list[dict[str, Any]] = []
    p1_by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    repair_indices: list[int] = []
    repair_prompts: list[str] = []
    p1_vers = []

    for i, (row, raw, tok, lat) in enumerate(zip(rows_meta, pass1_raws, pass1_toks, pass1_lats)):
        ver1 = verify_extraction(raw)
        p1_vers.append(ver1)
        route1 = "tier1_vlm_pass1" if ver1.passed else "tier2_vlm_unverified"
        rec = _make_record(row, raw, route1, 1, tok, lat)
        p1_records.append(rec)
        p1_by_src[row["source"]].append(rec)

        if enable_repair and not ver1.passed:
            draft_str = canonical_json(ver1.parsed) if ver1.parsed is not None else raw[:2000]
            repair_indices.append(i)
            repair_prompts.append(
                REPAIR_PROMPT_TEMPLATE.format(
                    draft_json=draft_str,
                    diagnostics=ver1.format_diagnostics(),
                )
            )

    pass1_report = {
        "seed": seed,
        "enable_repair": False,
        "overall": _agg(p1_records),
        "by_source": {src: _agg(items) for src, items in sorted(p1_by_src.items())},
    }

    if not enable_repair:
        return pass1_report, None

    # Run batched Tier-2 repair ONLY on failed items
    print(f"  [seed={seed} repair] running on {len(repair_indices)}/{n} failed items ...", flush=True)
    repaired_outputs: dict[int, tuple[str, int, float]] = {}
    for start in range(0, len(repair_indices), batch_size):
        sub_idx = repair_indices[start : start + batch_size]
        sub_imgs = [images_cache[idx] for idx in sub_idx]
        sub_prompts = repair_prompts[start : start + batch_size]
        outs = generate_batch(
            model,
            processor,
            sub_imgs,
            sub_prompts,
            seed=seed * 10000 + 5000 + start,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        for idx, out in zip(sub_idx, outs):
            repaired_outputs[idx] = out
        print(
            f"  [seed={seed} repair {min(start + batch_size, len(repair_indices))}/{len(repair_indices)}] "
            f"batch_dt={outs[0][2] * len(sub_idx):.1f}s",
            flush=True,
        )

    rep_records: list[dict[str, Any]] = []
    rep_by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for i, row in enumerate(rows_meta):
        if i not in repaired_outputs:
            rec = p1_records[i]
        else:
            ver1 = p1_vers[i]
            raw2, tok2, lat2 = repaired_outputs[i]
            ver2 = verify_extraction(raw2)
            tot_tok = pass1_toks[i] + tok2
            tot_lat = pass1_lats[i] + lat2
            if ver2.passed:
                chosen_raw, route = raw2, "tier2_vlm_repaired"
            elif (ver2.schema_ok and not ver1.schema_ok) or (
                ver2.schema_ok and ver1.schema_ok and len(ver2.diagnostics) < len(ver1.diagnostics)
            ):
                chosen_raw, route = raw2, "tier2_vlm_unverified"
            else:
                chosen_raw, route = pass1_raws[i], "tier2_vlm_unverified"
            rec = _make_record(row, chosen_raw, route, 2, tot_tok, tot_lat)
        rep_records.append(rec)
        rep_by_src[row["source"]].append(rec)

    repair_report = {
        "seed": seed,
        "enable_repair": True,
        "overall": _agg(rep_records),
        "by_source": {src: _agg(items) for src, items in sorted(rep_by_src.items())},
    }
    return pass1_report, repair_report


def _mean_over_seeds(seed_runs: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [
        "strict_json",
        "schema_ok",
        "invariants_ok",
        "totals_exact",
        "row_cell_f1",
        "numeric_exact_acc",
        "verified_exact_match",
        "composite_reward",
        "pass1_verified_rate",
        "repaired_rate",
        "avg_model_calls",
        "avg_output_tokens",
        "avg_latency_s",
    ]
    return {
        k: round(sum(r["overall"][k] for r in seed_runs) / len(seed_runs), 4)
        for k in keys
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic 3-seed VeriDoc evaluator.")
    parser.add_argument("--model_id", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--eval_data", type=str, required=True, help="Local dataset dir, parquet file, or HF Hub repo")
    parser.add_argument("--eval_config", type=str, default=None, help="Optional HF dataset config name")
    parser.add_argument("--eval_split", type=str, default="test")
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--batch_size", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max_new_tokens", type=int, default=768)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--skip_repair", action="store_true")
    parser.add_argument("--chartqa_n", type=int, default=60)
    parser.add_argument("--out_json", type=Path, required=True)
    args = parser.parse_args()

    eval_p = Path(args.eval_data)
    if eval_p.is_dir():
        eval_ds = load_from_disk(str(eval_p))
    elif eval_p.is_file() and eval_p.suffix == ".parquet":
        eval_ds = load_dataset("parquet", data_files=str(eval_p), split="train")
    else:
        eval_ds = load_dataset(args.eval_data, args.eval_config, split=args.eval_split)

    if args.max_samples is not None:
        eval_ds = eval_ds.select(range(min(args.max_samples, len(eval_ds))))

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    print(
        f"[eval] Loading model={args.model_id} adapter={args.adapter_path} "
        f"items={len(eval_ds)} seeds={seeds} bs={args.batch_size}",
        flush=True,
    )
    model, processor = load_gemma4_vlm(args.model_id, args.adapter_path)

    p1_runs: list[dict[str, Any]] = []
    rep_runs: list[dict[str, Any]] = []

    for s in seeds:
        t0 = time.perf_counter()
        p1, rep = evaluate_seed_paired(
            model,
            processor,
            eval_ds,
            seed=s,
            batch_size=args.batch_size,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            enable_repair=not args.skip_repair,
        )
        dt = time.perf_counter() - t0
        p1_runs.append(p1)
        print(
            f"  [seed={s} {dt:.1f}s] Pass-1: VEM={p1['overall']['verified_exact_match']:.4f} "
            f"inv={p1['overall']['invariants_ok']:.4f} f1={p1['overall']['row_cell_f1']:.4f} "
            f"tot={p1['overall']['totals_exact']:.4f}",
            flush=True,
        )
        if rep is not None:
            rep_runs.append(rep)
            print(
                f"  [seed={s}] +Repair: VEM={rep['overall']['verified_exact_match']:.4f} "
                f"inv={rep['overall']['invariants_ok']:.4f} f1={rep['overall']['row_cell_f1']:.4f} "
                f"calls={rep['overall']['avg_model_calls']:.2f}",
                flush=True,
            )

    modes: dict[str, Any] = {
        "pass1_only": {"mean": _mean_over_seeds(p1_runs), "seeds": p1_runs},
    }
    if rep_runs:
        modes["with_verifier_repair"] = {"mean": _mean_over_seeds(rep_runs), "seeds": rep_runs}

    chartqa_res = None
    if args.chartqa_n > 0:
        print(f"[eval] Running ChartQA non-regression check (n={args.chartqa_n}) ...", flush=True)
        chartqa_res = eval_chartqa_non_regression(
            model, processor, n_samples=args.chartqa_n, seed=seeds[0], batch_size=args.batch_size
        )
        print(f"  -> ChartQA relaxed_accuracy={chartqa_res['relaxed_accuracy']:.4f}", flush=True)

    payload = {
        "model_id": args.model_id,
        "adapter_path": args.adapter_path,
        "eval_data": args.eval_data,
        "num_eval_items": len(eval_ds),
        "seeds": seeds,
        "temperature": args.temperature,
        "modes": modes,
        "non_regression_chartqa": chartqa_res,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[eval] Wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()

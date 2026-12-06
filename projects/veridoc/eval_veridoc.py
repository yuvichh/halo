"""One-command reproducible 3-seed deterministic evaluator for VeriDoc-Gemma4.

Evaluates:
1. VeriDoc Held-Out Suite (real CORD-v2 test + real Invoices test + disjoint synthetic
   invoices, 2D-sum spreadsheets, thermal receipts, and payroll forms) across 3 seeds,
   measuring BOTH Pass-1 and Pass-1 + Deterministic Verifier Self-Repair.
2. General VLM Non-Regression Check on untouched HuggingFaceM4/ChartQA test[:60].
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
from projects.veridoc.router import run_hybrid_pipeline
from projects.veridoc.schema import to_decimal


def load_gemma4_vlm(model_id: str, adapter_path: str | None = None):
    """Load Gemma 4 E2B (with optional LoRA adapter) safely with audio-tower eager fallback."""
    cfg = AutoConfig.from_pretrained(model_id)
    # Mirror Halo's resolve_build_attn_implementation (#411): audio tower uses eager, rest SDPA
    attn_impl: str | dict[str, str | None] = "sdpa"
    if getattr(cfg, "audio_config", None) is not None:
        present = [name for name in cfg.sub_configs if getattr(cfg, name, None) is not None]
        attn_impl = {"": "sdpa", **{name: (None if name == "audio_config" else "sdpa") for name in present}}

    processor = AutoProcessor.from_pretrained(adapter_path or model_id)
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
def generate_one(
    model,
    processor,
    image,
    prompt_text: str,
    seed: int,
    max_new_tokens: int = 768,
    temperature: float = 0.2,
) -> tuple[str, int, float]:
    """Generate one response deterministically seeded and return (text, gen_tokens, elapsed_s)."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
    prompt_len = inputs["input_ids"].shape[1]

    t0 = time.perf_counter()
    do_sample = temperature > 0.0
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": processor.tokenizer.pad_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.95
    out_ids = model.generate(**inputs, **gen_kwargs)
    elapsed = time.perf_counter() - t0

    new_ids = out_ids[0, prompt_len:]
    decoded = processor.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    return decoded, int(new_ids.shape[0]), elapsed


def _chartqa_match(pred: str, gold_labels: list[str]) -> bool:
    """Standard ChartQA relaxed accuracy (5% numeric tolerance or exact normalized string)."""
    cleaned = pred.strip()
    if "<channel|>" in cleaned:
        cleaned = cleaned.split("<channel|>")[-1].strip()
    # Check final line or full answer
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


def eval_chartqa_non_regression(model, processor, n_samples: int = 60, seed: int = 42) -> dict[str, Any]:
    ds = load_dataset("HuggingFaceM4/ChartQA", split=f"test[:{n_samples}]")
    hits = 0
    for i, row in enumerate(ds):
        prompt = f"Answer the following question about the chart concisely with only the final value or short answer.\nQuestion: {row['query']}"
        pred, _, _ = generate_one(model, processor, row["image"].convert("RGB"), prompt, seed=seed + i, max_new_tokens=64, temperature=0.0)
        labels = row["label"] if isinstance(row["label"], list) else [row["label"]]
        if _chartqa_match(pred, labels):
            hits += 1
    acc = hits / len(ds) if len(ds) else 0.0
    return {"dataset": "HuggingFaceM4/ChartQA@test", "n": len(ds), "relaxed_accuracy": round(acc, 4)}


def evaluate_once(
    model,
    processor,
    eval_ds,
    seed: int,
    enable_repair: bool,
    temperature: float,
    max_new_tokens: int,
) -> dict[str, Any]:
    per_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    records: list[dict[str, Any]] = []

    for idx, row in enumerate(eval_ds):
        img = row["images"][0].convert("RGB")
        gold = json.loads(row["gold_json"])
        row_seed = seed * 10000 + idx
        tok_total = 0
        lat_total = 0.0
        call_i = 0

        def _gen(image_obj, prompt_str: str) -> str:
            nonlocal tok_total, lat_total, call_i
            txt, n_tok, dt = generate_one(
                model,
                processor,
                image_obj,
                prompt_str,
                seed=row_seed + call_i * 97,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
            tok_total += n_tok
            lat_total += dt
            call_i += 1
            return txt

        pipe_out = run_hybrid_pipeline(img, vlm_generate=_gen, enable_repair=enable_repair)
        sc = score_extraction(pipe_out.raw_output, gold)
        rec = {
            "sample_id": row["sample_id"],
            "source": row["source"],
            "doc_type": row["doc_type"],
            "difficulty": row["difficulty"],
            "route": pipe_out.route,
            "model_calls": pipe_out.model_calls,
            "output_tokens": tok_total,
            "latency_s": round(lat_total, 4),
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
        records.append(rec)
        per_source[row["source"]].append(rec)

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

    return {
        "seed": seed,
        "enable_repair": enable_repair,
        "overall": _agg(records),
        "by_source": {src: _agg(items) for src, items in sorted(per_source.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic 3-seed VeriDoc evaluator.")
    parser.add_argument("--model_id", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--eval_data", type=str, required=True, help="Local dataset dir, parquet file, or HF Hub repo")
    parser.add_argument("--eval_split", type=str, default="test")
    parser.add_argument("--seeds", type=str, default="42,43,44")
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
        eval_ds = load_dataset(args.eval_data, split=args.eval_split)

    if args.max_samples is not None:
        eval_ds = eval_ds.select(range(min(args.max_samples, len(eval_ds))))

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    print(f"[eval] Loading model={args.model_id} adapter={args.adapter_path} on {len(eval_ds)} items, seeds={seeds}")
    model, processor = load_gemma4_vlm(args.model_id, args.adapter_path)

    modes = [False] if args.skip_repair else [False, True]
    results_by_mode: dict[str, Any] = {}

    for enable_repair in modes:
        mode_key = "with_verifier_repair" if enable_repair else "pass1_only"
        seed_runs = []
        for s in seeds:
            print(f"[eval] Running mode={mode_key} seed={s} ...")
            run = evaluate_once(
                model,
                processor,
                eval_ds,
                seed=s,
                enable_repair=enable_repair,
                temperature=args.temperature,
                max_new_tokens=args.max_new_tokens,
            )
            print(f"  -> seed={s} VEM={run['overall']['verified_exact_match']:.4f} inv={run['overall']['invariants_ok']:.4f} f1={run['overall']['row_cell_f1']:.4f} tot={run['overall']['totals_exact']:.4f}")
            seed_runs.append(run)

        # Mean across seeds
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
        mean_overall = {
            k: round(sum(r["overall"][k] for r in seed_runs) / len(seed_runs), 4)
            for k in keys
        }
        results_by_mode[mode_key] = {"mean": mean_overall, "seeds": seed_runs}

    chartqa_res = None
    if args.chartqa_n > 0:
        print(f"[eval] Running ChartQA non-regression check (n={args.chartqa_n}) ...")
        chartqa_res = eval_chartqa_non_regression(model, processor, n_samples=args.chartqa_n, seed=seeds[0])
        print(f"  -> ChartQA relaxed_accuracy={chartqa_res['relaxed_accuracy']:.4f}")

    payload = {
        "model_id": args.model_id,
        "adapter_path": args.adapter_path,
        "eval_data": args.eval_data,
        "num_eval_items": len(eval_ds),
        "seeds": seeds,
        "temperature": args.temperature,
        "modes": results_by_mode,
        "non_regression_chartqa": chartqa_res,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[eval] Wrote {args.out_json}")


if __name__ == "__main__":
    main()

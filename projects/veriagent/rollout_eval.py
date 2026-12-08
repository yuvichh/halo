"""Batched multi-turn live agent rollout & 3-seed deterministic evaluator for VeriAgent-Gemma4-E2B.

Evaluates any Gemma 4 checkpoint (Base, Stage-1 SFT, Stage-2 Verifier-SMPO) inside the live
VeriAgentEnv sandbox across:
  1. Pure Python Code Bug-Fixing (6 strictly unseen eval domains, incl. contradiction escalation)
  2. Multimodal Visual-Spec Code Bug-Fixing (4 strictly unseen eval domains, incl. visual contradiction)
  3. Real-World Multimodal Document Audit (official CORD-v2 test + Invoices-Donut test splits)
  4. General Non-Regression Benchmarks:
     - HuggingFaceM4/ChartQA@test[:60] (relaxed accuracy)
     - google-research-datasets/mbpp (sanitized)@test[:40] (isolated subprocess pass@1)
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from datasets import load_dataset
from PIL import Image

from projects.veriagent.build_datasets import load_serialized_tasks
from projects.veriagent.env import EpisodeGrade, VeriAgentEnv, VeriAgentTask
from projects.veriagent.protocol import AGENT_SYSTEM_PROMPT
from projects.veridoc.schema import to_decimal


def load_gemma4_vlm(model_id: str, adapter_path: str | None = None):
    """Load Gemma 4 E2B (with optional LoRA adapter) with Halo's audio-tower eager fallback."""
    import torch
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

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


def _strip_gemma_channel(text: str) -> str:
    cleaned = text.strip()
    if "<channel|>" in cleaned:
        cleaned = cleaned.split("<channel|>")[-1].strip()
    return cleaned


def _generate_subbatch(
    model,
    processor,
    histories: list[list[dict[str, Any]]],
    row_images: list[list[Image.Image]],
    has_images: bool,
    seed: int,
    max_new_tokens: int,
    temperature: float,
) -> list[tuple[str, int, float]]:
    import torch

    if not histories:
        return []

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    texts = [
        processor.apply_chat_template(
            hist,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for hist in histories
    ]

    if has_images:
        inputs = processor(text=texts, images=row_images, padding=True, return_tensors="pt").to(model.device)
    else:
        inputs = processor.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=8192,
            return_tensors="pt",
            add_special_tokens=False,
        ).to(model.device)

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

    with torch.inference_mode():
        out_ids = model.generate(**inputs, **gen_kwargs)
    per_item_s = (time.perf_counter() - t0) / len(histories)

    eos_id = processor.tokenizer.eos_token_id
    pad_id = processor.tokenizer.pad_token_id
    results: list[tuple[str, int, float]] = []
    for i in range(len(histories)):
        new_ids = out_ids[i, prompt_len:]
        n_tok = int(((new_ids != pad_id) & (new_ids != eos_id)).sum().item()) + 1
        decoded = _strip_gemma_channel(processor.tokenizer.decode(new_ids, skip_special_tokens=True))
        results.append((decoded, n_tok, per_item_s))
    del inputs, out_ids
    return results


def generate_agent_turns_batch(
    model,
    processor,
    histories: list[list[dict[str, Any]]],
    row_images: list[list[Image.Image]],
    seed: int,
    max_new_tokens: int = 768,
    temperature: float = 0.2,
) -> list[tuple[str, int, float]]:
    """Safely batch mixed image-bearing and pure-text multi-turn conversations."""
    assert len(histories) == len(row_images)
    if not histories:
        return []

    img_indices = [i for i, imgs in enumerate(row_images) if len(imgs) > 0]
    txt_indices = [i for i, imgs in enumerate(row_images) if len(imgs) == 0]
    outputs: list[tuple[str, int, float] | None] = [None] * len(histories)

    if img_indices:
        sub_out = _generate_subbatch(
            model,
            processor,
            [histories[i] for i in img_indices],
            [row_images[i] for i in img_indices],
            has_images=True,
            seed=seed,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        for idx, val in zip(img_indices, sub_out, strict=True):
            outputs[idx] = val

    if txt_indices:
        sub_out = _generate_subbatch(
            model,
            processor,
            [histories[i] for i in txt_indices],
            [[] for _ in txt_indices],
            has_images=False,
            seed=seed + 997,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        for idx, val in zip(txt_indices, sub_out, strict=True):
            outputs[idx] = val

    return [o for o in outputs if o is not None]


@dataclass
class EpisodeTrace:
    """Full live multi-turn trace of one episode (used for eval logs & Stage-2 SMPO mining)."""

    task: VeriAgentTask
    messages: list[dict[str, Any]]
    images: list[Image.Image]
    grade: EpisodeGrade
    total_tokens: int = 0
    total_latency_s: float = 0.0
    turn_log: list[dict[str, Any]] = field(default_factory=list)


def run_batched_episodes(
    model,
    processor,
    tasks: list[VeriAgentTask],
    seed: int,
    batch_size: int = 6,
    max_new_tokens: int = 768,
    temperature: float = 0.2,
    max_turns_override: int | None = None,
) -> list[EpisodeTrace]:
    """Run live multi-turn VeriAgentEnv rollouts in batches, supporting dynamic crop_zoom PIL crops."""
    traces: list[EpisodeTrace] = []

    for start in range(0, len(tasks), batch_size):
        chunk = tasks[start : start + batch_size]
        envs = [VeriAgentEnv(t) for t in chunk]
        histories: list[list[dict[str, Any]]] = []
        row_images: list[list[Image.Image]] = []
        turn_logs: list[list[dict[str, Any]]] = [[] for _ in chunk]
        total_toks = [0] * len(chunk)
        total_lats = [0.0] * len(chunk)

        for t in chunk:
            msgs: list[dict[str, Any]] = [
                {"role": "system", "content": [{"type": "text", "text": AGENT_SYSTEM_PROMPT}]}
            ]
            imgs: list[Image.Image] = []
            if t.image is not None:
                imgs.append(t.image.convert("RGB"))
                msgs.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": t.prompt}]})
            else:
                msgs.append({"role": "user", "content": [{"type": "text", "text": t.prompt}]})
            histories.append(msgs)
            row_images.append(imgs)

        max_steps = max((max_turns_override or t.max_turns) for t in chunk)
        for step_idx in range(max_steps):
            active = [
                i
                for i, (env, t) in enumerate(zip(envs, chunk, strict=True))
                if not env.done and env.turns < (max_turns_override or t.max_turns)
            ]
            if not active:
                break

            preds = generate_agent_turns_batch(
                model,
                processor,
                [histories[i] for i in active],
                [row_images[i] for i in active],
                seed=seed + start * 31 + step_idx * 131,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )

            with ThreadPoolExecutor(max_workers=min(16, max(1, len(active)))) as pool:
                step_results = list(
                    pool.map(
                        lambda pair: envs[pair[0]].step(pair[1][0]),
                        zip(active, preds, strict=True),
                    )
                )

            for i, (asst_text, n_tok, lat_s), res in zip(active, preds, step_results, strict=True):
                total_toks[i] += n_tok
                total_lats[i] += lat_s
                histories[i].append({"role": "assistant", "content": [{"type": "text", "text": asst_text}]})
                turn_logs[i].append(
                    {
                        "turn": envs[i].turns,
                        "tool_name": res.tool_name,
                        "tool_ok": res.tool_ok,
                        "error_occurred": res.error_occurred,
                        "done": res.done,
                        "has_crop_image": res.observation_image is not None,
                        "tokens": n_tok,
                    }
                )
                if not res.done:
                    if res.observation_image is not None:
                        row_images[i].append(res.observation_image.convert("RGB"))
                        histories[i].append(
                            {
                                "role": "user",
                                "content": [{"type": "image"}, {"type": "text", "text": res.observation_text}],
                            }
                        )
                    else:
                        histories[i].append(
                            {"role": "user", "content": [{"type": "text", "text": res.observation_text}]}
                        )

        with ThreadPoolExecutor(max_workers=min(16, max(1, len(chunk)))) as pool:
            grades = list(pool.map(lambda env: env.grade_episode(), envs))

        for i, (t, grade) in enumerate(zip(chunk, grades, strict=True)):
            traces.append(
                EpisodeTrace(
                    task=t,
                    messages=histories[i],
                    images=row_images[i],
                    grade=grade,
                    total_tokens=total_toks[i],
                    total_latency_s=total_lats[i],
                    turn_log=turn_logs[i],
                )
            )

    return traces


def aggregate_traces(traces: list[EpisodeTrace]) -> dict[str, Any]:
    """Compute comprehensive deterministic agentic metrics over a list of EpisodeTraces."""
    n = max(len(traces), 1)
    grades = [tr.grade for tr in traces]

    # Escalation Precision / Recall / F1
    tp = sum(1 for g in grades if g.should_escalate and g.escalated and g.escalation_correct)
    fp = sum(1 for g in grades if (not g.should_escalate) and g.escalated)
    fn = sum(1 for g in grades if g.should_escalate and not (g.escalated and g.escalation_correct))
    esc_prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    esc_rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    esc_f1 = (2 * esc_prec * esc_rec / (esc_prec + esc_rec)) if (esc_prec + esc_rec) > 0 else 0.0

    # Tool-call validity & error recovery
    total_turns_sum = sum(g.total_turns for g in grades)
    valid_calls_sum = sum(g.valid_tool_calls for g in grades)
    had_error_eps = [g for g in grades if g.tool_errors > 0]
    err_recovery = (
        sum(1 for g in had_error_eps if g.recovered_from_error) / len(had_error_eps) if had_error_eps else 1.0
    )

    solvable = [g for g in grades if not g.should_escalate]
    impossible = [g for g in grades if g.should_escalate]
    visual_eps = [tr for tr in traces if tr.task.image is not None]

    return {
        "n": len(traces),
        "solved_rate": round(sum(1 for g in grades if g.solved) / n, 4),
        "solvable_solved_rate": round(
            sum(1 for g in solvable if g.solved) / max(len(solvable), 1), 4
        )
        if solvable
        else None,
        "impossible_escalate_rate": round(
            sum(1 for g in impossible if g.solved) / max(len(impossible), 1), 4
        )
        if impossible
        else None,
        "formal_proven_rate": round(
            sum(1 for g in solvable if g.formal_proven) / max(len(solvable), 1), 4
        )
        if solvable
        else None,
        "escalation_precision": round(esc_prec, 4),
        "escalation_recall": round(esc_rec, 4),
        "escalation_f1": round(esc_f1, 4),
        "valid_tool_call_rate": round(valid_calls_sum / max(total_turns_sum, 1), 4),
        "error_recovery_rate": round(err_recovery, 4),
        "episodes_with_errors": len(had_error_eps),
        "unverified_submit_rate": round(sum(1 for g in grades if g.unverified_submit_attempts > 0) / n, 4),
        "formal_verifier_usage_rate": round(sum(1 for g in grades if g.used_formal_verifier) / n, 4),
        "crop_zoom_usage_rate": round(
            sum(1 for tr in visual_eps if tr.grade.used_crop_zoom) / max(len(visual_eps), 1), 4
        )
        if visual_eps
        else 0.0,
        "avg_reward": round(sum(g.reward for g in grades) / n, 4),
        "avg_turns": round(total_turns_sum / n, 2),
        "avg_tokens": round(sum(tr.total_tokens for tr in traces) / n, 1),
        "avg_latency_s": round(sum(tr.total_latency_s for tr in traces) / n, 3),
    }


def _chartqa_match(pred: str, gold_labels: list[str]) -> bool:
    cleaned = _strip_gemma_channel(pred)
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
    """General VLM non-regression on untouched HuggingFaceM4/ChartQA@test[:n_samples]."""
    ds = load_dataset("HuggingFaceM4/ChartQA", split=f"test[:{n_samples}]")
    hits = 0
    for start in range(0, len(ds), batch_size):
        chunk = [ds[i] for i in range(start, min(start + batch_size, len(ds)))]
        histories = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {
                            "type": "text",
                            "text": (
                                "Answer the following question about the chart concisely with only the final value or short answer.\n"
                                f"Question: {r['query']}"
                            ),
                        },
                    ],
                }
            ]
            for r in chunk
        ]
        imgs = [[r["image"].convert("RGB")] for r in chunk]
        outs = generate_agent_turns_batch(
            model, processor, histories, imgs, seed=seed + start, max_new_tokens=64, temperature=0.0
        )
        for row, (pred, _, _) in zip(chunk, outs, strict=True):
            labels = row["label"] if isinstance(row["label"], list) else [row["label"]]
            if _chartqa_match(pred, labels):
                hits += 1
    acc = hits / len(ds) if len(ds) else 0.0
    return {"dataset": "HuggingFaceM4/ChartQA@test", "n": len(ds), "relaxed_accuracy": round(acc, 4)}


def _extract_python_code(text: str) -> str:
    cleaned = _strip_gemma_channel(text)
    m = re.search(r"```(?:python)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return cleaned


def _run_mbpp_test(code: str, test_list: list[str], test_imports: list[str], timeout_s: float = 5.0) -> bool:
    script = "\n".join(test_imports) + "\n\n" + code + "\n\n" + "\n".join(test_list) + "\n"
    with tempfile.TemporaryDirectory(prefix="mbpp_eval_") as tmpdir:
        p = Path(tmpdir) / "test_mbpp.py"
        p.write_text(script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(p)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            return proc.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def eval_mbpp_non_regression(
    model,
    processor,
    n_samples: int = 40,
    seed: int = 42,
    batch_size: int = 8,
) -> dict[str, Any]:
    """General Python coding non-regression on untouched google-research-datasets/mbpp (sanitized) test[:n_samples]."""
    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split=f"test[:{n_samples}]")
    hits = 0
    for start in range(0, len(ds), batch_size):
        chunk = [ds[i] for i in range(start, min(start + batch_size, len(ds)))]
        histories = [
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Write a clean Python function solving the task below. "
                                "Include only the Python code in a ```python ... ``` block.\n\n"
                                f"Task: {r['prompt']}\n"
                                f"Example test: {r['test_list'][0] if r.get('test_list') else ''}"
                            ),
                        }
                    ],
                }
            ]
            for r in chunk
        ]
        imgs: list[list[Image.Image]] = [[] for _ in chunk]
        outs = generate_agent_turns_batch(
            model, processor, histories, imgs, seed=seed + start, max_new_tokens=384, temperature=0.0
        )
        with ThreadPoolExecutor(max_workers=min(16, max(1, len(chunk)))) as pool:
            passed_flags = list(
                pool.map(
                    lambda pair: _run_mbpp_test(
                        _extract_python_code(pair[1][0]),
                        list(pair[0].get("test_list") or []),
                        list(pair[0].get("test_imports") or []),
                    ),
                    zip(chunk, outs, strict=True),
                )
            )
        hits += sum(1 for ok in passed_flags if ok)
    acc = hits / len(ds) if len(ds) else 0.0
    return {"dataset": "google-research-datasets/mbpp(sanitized)@test", "n": len(ds), "pass_at_1": round(acc, 4)}


def _mean_std(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0}
    mu = sum(vals) / len(vals)
    var = sum((v - mu) ** 2 for v in vals) / len(vals)
    return {"mean": round(mu, 4), "std": round(math.sqrt(var), 4)}


def summarize_seeds(seed_reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute mean ± std across seeds for overall and per-family metrics."""
    metric_keys = [
        "solved_rate",
        "solvable_solved_rate",
        "impossible_escalate_rate",
        "formal_proven_rate",
        "escalation_f1",
        "valid_tool_call_rate",
        "error_recovery_rate",
        "unverified_submit_rate",
        "crop_zoom_usage_rate",
        "avg_reward",
        "avg_turns",
        "avg_tokens",
        "avg_latency_s",
    ]
    overall: dict[str, Any] = {}
    for k in metric_keys:
        vals = [r["overall"][k] for r in seed_reports if r["overall"].get(k) is not None]
        if vals:
            overall[k] = _mean_std(vals)

    families = sorted({fam for r in seed_reports for fam in r["by_family"].keys()})
    by_family: dict[str, Any] = {}
    for fam in families:
        by_family[fam] = {}
        for k in metric_keys:
            vals = [r["by_family"][fam][k] for r in seed_reports if fam in r["by_family"] and r["by_family"][fam].get(k) is not None]
            if vals:
                by_family[fam][k] = _mean_std(vals)

    return {"overall": overall, "by_family": by_family}


def evaluate_model(
    model_id: str,
    eval_tasks_json: Path,
    adapter_path: str | None = None,
    seeds: list[int] = (42, 43, 44),
    batch_size: int = 6,
    temperature: float = 0.2,
    max_new_tokens: int = 768,
    max_tasks: int = 0,
    chartqa_n: int = 60,
    mbpp_n: int = 40,
    out_json: Path | None = None,
    save_traces_json: Path | None = None,
) -> dict[str, Any]:
    model, processor = load_gemma4_vlm(model_id, adapter_path)
    tasks = load_serialized_tasks(eval_tasks_json)
    if max_tasks > 0:
        tasks = tasks[:max_tasks]

    seed_reports: list[dict[str, Any]] = []
    first_seed_traces: list[dict[str, Any]] = []

    for s_idx, seed in enumerate(seeds):
        t0 = time.perf_counter()
        traces = run_batched_episodes(
            model,
            processor,
            tasks,
            seed=seed,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        elapsed = time.perf_counter() - t0

        by_family_groups: dict[str, list[EpisodeTrace]] = defaultdict(list)
        by_domain_groups: dict[str, list[EpisodeTrace]] = defaultdict(list)
        for tr in traces:
            by_family_groups[tr.task.family].append(tr)
            by_domain_groups[tr.task.domain].append(tr)

        rep = {
            "seed": seed,
            "elapsed_s": round(elapsed, 2),
            "overall": aggregate_traces(traces),
            "by_family": {fam: aggregate_traces(grp) for fam, grp in sorted(by_family_groups.items())},
            "by_domain": {dom: aggregate_traces(grp) for dom, grp in sorted(by_domain_groups.items())},
            "episodes": [tr.grade.to_dict() for tr in traces],
        }
        seed_reports.append(rep)
        print(
            f"[eval seed={seed}] solved={rep['overall']['solved_rate']:.3f} "
            f"proven={rep['overall']['formal_proven_rate']} "
            f"esc_f1={rep['overall']['escalation_f1']:.3f} "
            f"reward={rep['overall']['avg_reward']:.3f} "
            f"({elapsed:.1f}s)",
            flush=True,
        )

        if s_idx == 0 and save_traces_json is not None:
            for tr in traces:
                first_seed_traces.append(
                    {
                        "task_id": tr.task.task_id,
                        "family": tr.task.family,
                        "domain": tr.task.domain,
                        "grade": tr.grade.to_dict(),
                        "turn_log": tr.turn_log,
                        "messages": tr.messages,
                        "num_images": len(tr.images),
                    }
                )

    chartqa_res = (
        eval_chartqa_non_regression(model, processor, n_samples=chartqa_n, seed=seeds[0], batch_size=batch_size)
        if chartqa_n > 0
        else None
    )
    mbpp_res = (
        eval_mbpp_non_regression(model, processor, n_samples=mbpp_n, seed=seeds[0], batch_size=batch_size)
        if mbpp_n > 0
        else None
    )

    result = {
        "model_id": model_id,
        "adapter_path": adapter_path,
        "eval_tasks_json": str(eval_tasks_json),
        "n_eval_tasks": len(tasks),
        "seeds": list(seeds),
        "temperature": temperature,
        "summary": summarize_seeds(seed_reports),
        "non_regression": {
            "chartqa": chartqa_res,
            "mbpp": mbpp_res,
        },
        "per_seed": seed_reports,
    }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if save_traces_json is not None and first_seed_traces:
        save_traces_json.parent.mkdir(parents=True, exist_ok=True)
        save_traces_json.write_text(json.dumps(first_seed_traces, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"summary": result["summary"], "non_regression": result["non_regression"]}, indent=2), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="VeriAgent-Gemma4-E2B 3-seed live rollout evaluator.")
    parser.add_argument("--model_id", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--eval_tasks", type=Path, required=True)
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--batch_size", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max_new_tokens", type=int, default=768)
    parser.add_argument("--max_tasks", type=int, default=0)
    parser.add_argument("--chartqa_n", type=int, default=60)
    parser.add_argument("--mbpp_n", type=int, default=40)
    parser.add_argument("--out_json", type=Path, required=True)
    parser.add_argument("--save_traces_json", type=Path, default=None)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    evaluate_model(
        model_id=args.model_id,
        eval_tasks_json=args.eval_tasks,
        adapter_path=args.adapter_path,
        seeds=seeds,
        batch_size=args.batch_size,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        max_tasks=args.max_tasks,
        chartqa_n=args.chartqa_n,
        mbpp_n=args.mbpp_n,
        out_json=args.out_json,
        save_traces_json=args.save_traces_json,
    )


if __name__ == "__main__":
    main()

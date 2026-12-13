"""Self-contained 3-seed competition evaluation entrypoint for Gemma-4-26B-A4B SWE.

Runs cleanly from a fresh Halo checkout on 1x H200 (public Halo image, zero private
tokens or paths, public HuggingFace datasets only). Starts a local vLLM server for
``--model``, evaluates all 7 execution-verified suites across ``--seeds`` (default
``42,100,2026`` at ``temperature=0.2``), computes mean and std across seeds, and
writes a structured JSON summary.

Usage:
    python3 projects/gemma4_swe/run_competition_eval.py \
        --model google/gemma-4-26B-A4B-it \
        --seeds 42,100,2026 \
        --temperature 0.2 \
        --out projects/gemma4_swe/results/comp_3seed_base_26b.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

# Allow invoking as `python3 projects/gemma4_swe/run_competition_eval.py` from repo root
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.gemma4_swe.eval_opencode_real import run_opencode_real_eval
from projects.gemma4_swe.eval_suite import run_full_eval


def _wait_for_vllm(base_url: str, proc: subprocess.Popen[bytes], timeout_s: int = 420) -> None:
    url = base_url.rstrip("/") + "/models"
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    print(f"[comp_eval] vLLM ready at {base_url} in {time.time() - t0:.1f}s", flush=True)
                    return
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"vLLM failed to become ready within {timeout_s}s")


def _mean_std(vals: list[float]) -> dict[str, float]:
    mean = statistics.mean(vals)
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"mean": round(mean, 2), "std": round(std, 2), "values": [round(v, 2) for v in vals]}


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproducible 3-seed Gemma-4-26B-A4B SWE competition evaluator")
    ap.add_argument("--model", required=True, help="HuggingFace model ID or local merged checkpoint path")
    ap.add_argument("--adapter", default="", help="Optional LoRA adapter path (if evaluating unmerged adapter)")
    ap.add_argument("--tag", default="", help="Short label for logs and output metadata")
    ap.add_argument("--seeds", default="42,100,2026", help="Comma-separated random seeds (default: 42,100,2026)")
    ap.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature across seeds (default: 0.2)")
    ap.add_argument("--bcb-tasks", type=int, default=80, help="Number of BigCodeBench v0.1.4 tasks (default: 80)")
    ap.add_argument("--gsm8k-n", type=int, default=40, help="Number of GSM8K test problems (default: 40)")
    ap.add_argument("--bcb-skip", type=int, default=0, help="Skip this many runnable BigCodeBench tasks first (default: 0)")
    ap.add_argument("--gsm8k-start", type=int, default=0, help="Index of the first GSM8K test problem (default: 0)")
    ap.add_argument("--max-model-len", type=int, default=32768, help="vLLM max_model_len (default: 32768)")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument(
        "--chat-template",
        default=str(REPO_ROOT / "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"),
        help="Path to Gemma-4 chat template",
    )
    ap.add_argument("--skip-opencode-real", action="store_true", help="Run only the 3-suite SWE/coding benchmark")
    ap.add_argument("--out", required=True, help="Output JSON path for aggregated 3-seed results")
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        raise ValueError("--seeds must contain at least one integer")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tag = args.tag or Path(args.model).name

    served_name = "eval-model"
    cmd = [
        "vllm",
        "serve",
        args.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--served-model-name",
        served_name,
        "--moe-backend",
        "triton",
        "--max-model-len",
        str(args.max_model_len),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gemma4",
        "--reasoning-parser",
        "gemma4",
        "--chat-template",
        args.chat_template,
    ]
    eval_model_name = served_name
    if args.adapter:
        cmd.extend(["--enable-lora", "--max-lora-rank", "64", "--lora-modules", f"eval-lora={args.adapter}"])
        eval_model_name = "eval-lora"

    print(f"[comp_eval] Starting vLLM for {args.model} (seeds={seeds}, temp={args.temperature})", flush=True)
    vllm_log = out_path.with_suffix(".vllm.log")
    t_start = time.time()
    with open(vllm_log, "wb") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=os.environ.copy())

    base_url = f"http://127.0.0.1:{args.port}/v1"
    seed_runs: list[dict[str, Any]] = []
    try:
        _wait_for_vllm(base_url, proc)

        for seed in seeds:
            seed_t0 = time.time()
            print(f"\n[comp_eval] ===== {tag} | seed={seed} | temp={args.temperature} =====", flush=True)
            swe_json = out_path.with_name(f"{out_path.stem}_seed{seed}_swe.json")
            swe_rep = run_full_eval(
                base_url,
                eval_model_name,
                f"{tag}_seed{seed}",
                swe_json,
                bcb_tasks=args.bcb_tasks,
                temperature=args.temperature,
                seed=seed,
                bcb_skip=args.bcb_skip,
            )

            entry: dict[str, Any] = {
                "seed": seed,
                "swe_macro_pct": round(swe_rep["macro_avg"] * 100.0, 2),
                "hard_ood_pct": round(swe_rep["hard_ood_probes"]["pass_rate"] * 100.0, 2),
                "hard_ood_passed": swe_rep["hard_ood_probes"]["passed"],
                "hard_ood_total": swe_rep["hard_ood_probes"]["total"],
                "live_repos_pct": round(swe_rep["live_tool_repos"]["solve_rate"] * 100.0, 2),
                "live_repos_solved": swe_rep["live_tool_repos"]["solved"],
                "live_repos_total": swe_rep["live_tool_repos"]["total"],
                "bigcodebench_pct": round(swe_rep["bigcodebench"]["pass_rate"] * 100.0, 2),
                "bigcodebench_passed": swe_rep["bigcodebench"]["passed"],
                "bigcodebench_total": swe_rep["bigcodebench"]["total"],
            }

            if not args.skip_opencode_real:
                oc_json = out_path.with_name(f"{out_path.stem}_seed{seed}_opencode.json")
                oc_rep = run_opencode_real_eval(
                    base_url,
                    eval_model_name,
                    f"{tag}_seed{seed}",
                    oc_json,
                    gsm8k_n=args.gsm8k_n,
                    temperature=args.temperature,
                    seed=seed,
                    gsm8k_start=args.gsm8k_start,
                )
                suite_a = oc_rep["opencode_longctx_action"]
                suite_b = oc_rep["longctx_live_repos"]
                suite_c = oc_rep["general_no_regression"]
                entry.update(
                    {
                        "opencode_action_pct": round(suite_a["score"] * 100.0, 2),
                        "opencode_action_passed": suite_a["passed"],
                        "opencode_fake_narration_pct": round(suite_a["fake_narration_rate"] * 100.0, 2),
                        "longctx_repos_pct": round(suite_b["score"] * 100.0, 2),
                        "longctx_repos_solved": suite_b["solved"],
                        "gsm8k_pct": round(suite_c["gsm8k_score"] * 100.0, 2),
                        "gsm8k_passed": suite_c["gsm8k_passed"],
                        "ifeval_pct": round(suite_c["ifeval_score"] * 100.0, 2),
                        "ifeval_passed": suite_c["ifeval_passed"],
                        "opencode_real_macro_pct": round(oc_rep["opencode_real_macro_avg"] * 100.0, 2),
                        "all_7suite_macro_pct": round(
                            (
                                swe_rep["macro_avg"] * 100.0
                                + oc_rep["opencode_real_macro_avg"] * 100.0
                            )
                            / 2.0,
                            2,
                        ),
                    }
                )

            entry["elapsed_s"] = round(time.time() - seed_t0, 1)
            seed_runs.append(entry)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()

    metric_keys = [
        "swe_macro_pct",
        "hard_ood_pct",
        "live_repos_pct",
        "bigcodebench_pct",
    ]
    if not args.skip_opencode_real:
        metric_keys.extend(
            [
                "opencode_action_pct",
                "opencode_fake_narration_pct",
                "longctx_repos_pct",
                "gsm8k_pct",
                "ifeval_pct",
                "opencode_real_macro_pct",
                "all_7suite_macro_pct",
            ]
        )

    summary = {k: _mean_std([r[k] for r in seed_runs]) for k in metric_keys}
    report = {
        "tag": tag,
        "model": args.model,
        "adapter": args.adapter,
        "seeds": seeds,
        "repeats": len(seeds),
        "temperature": args.temperature,
        "max_model_len": args.max_model_len,
        "bcb_skip": args.bcb_skip,
        "gsm8k_start": args.gsm8k_start,
        "chat_template": args.chat_template,
        "elapsed_total_s": round(time.time() - t_start, 1),
        "summary": summary,
        "seed_runs": seed_runs,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n================ COMPETITION 3-SEED SUMMARY ================", flush=True)
    print(f"Model: {args.model} | Seeds: {seeds} | Temp: {args.temperature} | Total: {report['elapsed_total_s']}s", flush=True)
    for k, v in summary.items():
        print(f"  {k:28s}: {v['mean']:6.2f}% ± {v['std']:4.2f}%  {v['values']}", flush=True)
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

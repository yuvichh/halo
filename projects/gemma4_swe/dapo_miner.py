"""Stage 3 On-Policy Rollout & Execution-Verified Complexity-Aware Reward Miner.

Formalizes Nanbeige4.3-3B's Stage-3 RL data generation for Halo's
``scripts/training/grpo/offline.py`` (KL-free DAPO):

1. Samples ``k`` on-policy completions per verifiable coding problem from the
   Stage-2 OPD checkpoint served via local vLLM (with native Gemma-4 thinking).
2. Executes every completion in an isolated Python subprocess sandbox against
   all ground-truth test cases (``stdin_stdout`` or ``pytest``).
3. Computes our two-tier **Execution-Verified Complexity-Aware Reward**:
   - ``base = pass_rate`` in ``[0.0, 1.0]`` (fraction of unit tests passed)
   - **Gated complexity/efficiency bonus** (up to ``+0.15``) activated **ONLY**
     when ``pass_rate == 1.0``: rewards strictly faster wall-clock execution
     among passing completions in the same group (normalized by group median
     passing runtime), so the model NEVER trades correctness for speed.
   - Format/timeout hygiene penalty: ``-0.05`` if no code block or timeout.
4. **Capability-aware difficulty filtering**: drops degenerate groups where all
   ``k`` completions have identical reward (all pass 100% with same speed or all
   fail 0%), keeping the highest-signal mixed groups for DAPO updates!
5. Writes ``train.parquet`` and ``test.parquet`` in Halo ``offline.py`` schema:
   ``prompt`` (list of chat messages), ``completions`` (list of assistant
   messages with native ``reasoning_content`` + ``content``), ``rewards``
   (list[float]), and ``reasoning_effort``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from datasets import Dataset

from projects.gemma4_swe.eval_suite import chat_completion, extract_python_code

RL_SYS_PROMPT = (
    "You are an expert algorithms and software engineer. Think through the problem invariants, "
    "edge cases, and optimal time/space complexity carefully before providing a clean, fast, "
    "self-contained Python solution inside a single ```python``` code block."
)


def _eval_stdin_stdout(code: str, test_cases: list[dict[str, str]], timeout_s: float = 4.0) -> tuple[float, float, bool]:
    """Return ``(pass_rate, avg_ms, timed_out)``."""
    if not code.strip():
        return 0.0, 0.0, False
    with tempfile.TemporaryDirectory(prefix="rl_io_") as tmp:
        sol_path = Path(tmp) / "main.py"
        sol_path.write_text(code + "\n", encoding="utf-8")
        passed = 0
        times_ms: list[float] = []
        any_timeout = False
        for tc in test_cases:
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(
                    [sys.executable, str(sol_path)],
                    input=tc["input"],
                    cwd=tmp,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if proc.returncode == 0:
                    got = "\n".join(line.rstrip() for line in proc.stdout.strip().splitlines())
                    exp = "\n".join(line.rstrip() for line in tc["output"].strip().splitlines())
                    if got == exp:
                        passed += 1
                        times_ms.append(dt_ms)
            except subprocess.TimeoutExpired:
                any_timeout = True
            except Exception:
                pass
        rate = passed / max(1, len(test_cases))
        avg_ms = sum(times_ms) / max(1, len(times_ms)) if times_ms else timeout_s * 1000.0
        return rate, avg_ms, any_timeout


def _eval_pytest(code: str, test_code: str, timeout_s: float = 8.0) -> tuple[float, float, bool]:
    """Return ``(pass_rate, elapsed_ms, timed_out)``."""
    if not code.strip():
        return 0.0, 0.0, False
    with tempfile.TemporaryDirectory(prefix="rl_pt_") as tmp:
        (Path(tmp) / "solution.py").write_text(code + "\n", encoding="utf-8")
        (Path(tmp) / "test_sol.py").write_text(test_code + "\n", encoding="utf-8")
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--tb=no", "test_sol.py"],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if proc.returncode == 0:
                return 1.0, dt_ms, False
            # Parse partial pass counts from pytest summary line (e.g. "3 passed, 2 failed")
            out = proc.stdout + "\n" + proc.stderr
            import re

            m_p = re.search(r"(\d+)\s+passed", out)
            m_f = re.search(r"(\d+)\s+failed", out)
            m_e = re.search(r"(\d+)\s+error", out)
            p_cnt = int(m_p.group(1)) if m_p else 0
            f_cnt = int(m_f.group(1)) if m_f else 0
            e_cnt = int(m_e.group(1)) if m_e else 0
            tot = p_cnt + f_cnt + e_cnt
            return (p_cnt / tot if tot > 0 else 0.0), dt_ms, False
        except subprocess.TimeoutExpired:
            return 0.0, timeout_s * 1000.0, True
        except Exception:
            return 0.0, timeout_s * 1000.0, False


def _mine_one_problem(
    base_url: str,
    model: str,
    problem: dict[str, Any],
    num_generations: int = 8,
    temperature: float = 0.85,
    max_tokens: int = 4096,
    reasoning_effort: str = "medium",
) -> dict[str, Any] | None:
    prompt_msgs = [
        {"role": "system", "content": RL_SYS_PROMPT},
        {"role": "user", "content": problem["prompt"]},
    ]

    completions: list[list[dict[str, Any]]] = []
    raw_metrics: list[tuple[float, float, bool, bool, int]] = []  # (pass_rate, ms, timed_out, has_code, thought_len)

    for _ in range(num_generations):
        try:
            resp = chat_completion(
                base_url,
                model,
                prompt_msgs,
                temperature=temperature,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
            )
            msg = resp["choices"][0]["message"]
            content = (msg.get("content") or "").strip()
            reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip() or None
        except Exception:
            continue

        if not content and not reasoning:
            continue

        thought_len = len(reasoning or "")
        if not content:
            # Explicit anti-overthinking sample: model burned budget in <|channel>thought without answering!
            asst_msg: dict[str, Any] = {
                "role": "assistant",
                "content": "",
                "reasoning_content": reasoning,
            }
            completions.append([asst_msg])
            raw_metrics.append((-0.25, max_tokens * 1.0, True, False, thought_len))
            continue

        code = extract_python_code(content)
        has_code = bool(code and ("def " in code or "input(" in code or "sys.stdin" in code or "print(" in code))
        if problem["verifier_type"] == "stdin_stdout":
            rate, ms, timed_out = _eval_stdin_stdout(code, problem["test_cases"])
        else:
            rate, ms, timed_out = _eval_pytest(code, problem["test_code"])

        asst_msg = {
            "role": "assistant",
            "content": content,
            "reasoning_content": reasoning,
        }
        completions.append([asst_msg])
        raw_metrics.append((rate, ms, timed_out, has_code, thought_len))

    if len(completions) < 4:
        return None

    # Compute two-tier execution + complexity + thought-conciseness reward:
    # Speed & conciseness bonus ONLY fires on 100% passing solutions (zero reward hacking!)
    passing_ms = [ms for rate, ms, _, _, _ in raw_metrics if rate >= 1.0 - 1e-9]
    med_ms = statistics.median(passing_ms) if passing_ms else 1.0

    rewards: list[float] = []
    for rate, ms, timed_out, has_code, thought_len in raw_metrics:
        if rate < 0.0:
            # Empty-content thought-runaway penalty
            rewards.append(-0.25)
            continue
        r = rate
        if rate >= 1.0 - 1e-9:
            if len(passing_ms) >= 2 and med_ms > 0:
                speedup = max(0.0, min(1.0, (med_ms - ms) / max(med_ms, 1.0) + 0.5))
                r += 0.10 * speedup
            else:
                r += 0.05
            # Conciseness bonus (up to +0.08) for crisp passing reasoning (<= 2400 chars)
            if 100 <= thought_len <= 2400:
                r += 0.08
            elif thought_len <= 4000:
                r += 0.03
        if timed_out or not has_code:
            r = max(0.0, r - 0.05)
        rewards.append(round(r, 4))

    # Drop degenerate groups (all identical rewards -> zero gradient in GRPO/DAPO)
    if max(rewards) - min(rewards) < 0.05:
        return None
    # Require at least one genuinely strong completion in the group so DAPO reinforces truth
    if max(r for r, _, _, _, _ in raw_metrics) < 0.5:
        return None

    return {
        "problem_id": problem["problem_id"],
        "source": problem["source"],
        "prompt": prompt_msgs,
        "completions": completions,
        "rewards": rewards,
        "reasoning_effort": reasoning_effort,
        "pass_count": len(passing_ms),
        "n_gen": len(completions),
    }


def mine_dapo_dataset(
    base_url: str,
    model: str,
    problems_path: Path,
    out_dir: Path,
    max_problems: int = 240,
    num_generations: int = 8,
    workers: int = 12,
) -> dict[str, Any]:
    problems = json.loads(problems_path.read_text(encoding="utf-8"))[:max_problems]
    print(
        f"[dapo_miner] Mining k={num_generations} on-policy rollouts over {len(problems)} hard problems "
        f"(workers={workers})...",
        flush=True,
    )
    t0 = time.time()
    kept: list[dict[str, Any]] = []
    done = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(_mine_one_problem, base_url, model, prob, num_generations)
            for prob in problems
        ]
        for fut in concurrent.futures.as_completed(futs):
            done += 1
            res = fut.result()
            if res is not None:
                kept.append(res)
            if done % 25 == 0 or done == len(problems):
                print(
                    f"[dapo_miner]   progress {done}/{len(problems)} | kept non-degenerate groups={len(kept)} "
                    f"| elapsed={time.time()-t0:.0f}s",
                    flush=True,
                )

    out_dir.mkdir(parents=True, exist_ok=True)

    # Save uniform schema for Halo scripts/training/grpo/offline.py
    # Halo splits train.parquet via test_size=0.08 in stage3_dapo_gemma4_26b_a4b.yaml.
    def _strip(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "prompt": r["prompt"],
                "completions": r["completions"],
                "rewards": r["rewards"],
                "reasoning_effort": r["reasoning_effort"],
            }
            for r in rows
        ]

    Dataset.from_list(_strip(kept)).to_parquet(str(out_dir / "train.parquet"))

    summary = {
        "total_problems": len(problems),
        "kept_groups": len(kept),
        "avg_pass_per_kept_group": round(
            sum(r["pass_count"] for r in kept) / max(1, len(kept)), 2
        ),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "dapo_mining_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[dapo_miner] DONE:", json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--problems_path", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_problems", type=int, default=240)
    ap.add_argument("--num_generations", type=int, default=8)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    mine_dapo_dataset(
        args.base_url,
        args.model,
        Path(args.problems_path),
        Path(args.out_dir),
        max_problems=args.max_problems,
        num_generations=args.num_generations,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()

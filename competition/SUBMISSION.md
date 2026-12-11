# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category: n/a
- Reference row: n/a
- Best-use tracks: `modal`
- Team lead: `@yuvichh`
- Branch of the public fork that holds the final code: `work`

## What changed and why

Base `google/gemma-4-26B-A4B-it` exhausts its token budget on long reasoning loops before emitting code. I post-trained it with Halo on 1x NVIDIA H200 using two stages in `projects/gemma4_swe/`. Stage 1 runs attention-only LoRA SFT (`r=64, alpha=128`) on 657 thought-calibrated execution-verified traces (`stage1_v2_sft_gemma4_26b_a4b.yaml`). Stage 2 runs Halo privileged Reverse-KL self-distillation (`scripts/training/distillation/self_distill.py`) on 260 strictly disjoint traces (`stage2_v2_opd_gemma4_26b_a4b.yaml`). Leaving all 128 MoE experts and the router frozen prevented routing collapse and removed overthinking truncation while raising coding, long-context tool use, math and instruction following together.

## Result

Overall 7-suite execution-verified macro pass rate rose from 51.87% to 65.32%, a gain of 13.45 percentage points, while 3-seed evaluation time fell from 53.77 minutes to 18.95 minutes. Both models were measured on 1x H200 with vLLM (`--enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4`, `jinja-templates/gemma4/gemma4-reasoning-effort.jinja`, `max_model_len=32768`), 3 repeats across seeds 42, 100 and 2026 at temperature 0.2 and 190 tasks per seed.

| Measured point | Baseline | Halo v2 OPD |
|---|---:|---:|
| 7-suite overall macro (190 tasks, 3-seed mean) | 51.87% | 65.32% |
| 3-suite SWE/coding macro (104 tasks, 3-seed mean) | 36.48% | 47.13% |
| Hard OOD engineering probes (12 tasks, 3-seed mean) | 30.55% | 61.11% |
| Live multi-file coding repos (12 repos, 3-seed mean) | 38.89% | 36.11% |
| BigCodeBench v0.1.4 Instruct (80 tasks, 3-seed mean) | 40.00% | 44.17% |
| 4-suite long-context tool and general macro (86 tasks, 3-seed mean) | 67.27% | 83.52% |
| Long-context 18K Turn-1 native tool action (20 probes, 3-seed mean) | 100.00% | 100.00% |
| Long-context 20K live coding repos (6 repos, 3-seed mean) | 55.55% | 72.22% |
| GSM8K unseen test math (40 problems, 3-seed mean) | 42.50% | 85.00% |
| IFEval deterministic instruction following (20 checks, 3-seed mean) | 50.00% | 71.67% |
| 3-seed evaluation wall-clock time (minutes) | 53.77 | 18.95 |
| Greedy 3-suite SWE/coding macro (temperature 0.0, 1 run) | 28.75% | 54.72% |
| Greedy 7-suite overall macro (temperature 0.0, 1 run) | 51.80% | 61.67% |

## How to reproduce

```bash
python3 projects/gemma4_swe/run_competition_eval.py --model YuvrajBiswal/gemma-4-26B-A4B-swe-halo --seeds 42,100,2026 --temperature 0.2 --out results_eval.json
```

Needs 1x NVIDIA H200 GPU on the public Halo image. Runs in about 19 minutes for the fine-tuned checkpoint and 54 minutes for `google/gemma-4-26B-A4B-it`.

## What it builds on

- `google/gemma-4-26B-A4B-it`
- `nvidia/Open-SWE-Traces`
- `KodCode/KodCode-V1`
- `PrimeIntellect/verifiable-coding-problems`
- `bigcode/bigcodebench`
- `openai/gsm8k`

## Limits

- Live multi-file coding repos averaged 36.11% vs 38.89% for base at temperature 0.2 across 3 seeds, even though greedy decoding was higher at 41.67% vs 33.33%.
- Stage 3 offline DAPO lowered greedy 3-suite coding from 54.72% to 38.8% and was discarded.
- Single-H200 attention-only LoRA (`r=64`) only; full-parameter fine-tuning and multi-node expert parallelism were not tested.
- BigCodeBench evaluates the first 80 v0.1.4 Instruct tasks whose Python libraries are installed in the container.

## Acknowledgment

- Rules read and accepted by: @yuvichh, 2026-12-06

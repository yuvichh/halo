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

Base Gemma sometimes ran out of tokens before writing code. I trained attention-only LoRA adapters on concise examples and kept the router and experts frozen. The SFT input had 657 rows. After merging that adapter, I used 260 separate rows for reverse-KL self-distillation. Only the teacher saw the reference solution.

## Result

The grouped score rose from 51.87% to 65.32% across seeds 42, 100 and 2026 on one H200. Each seed covers 190 tasks at temperature 0.2, except first-turn actions at 0.7. Coding and tool/general each contribute half the score. The latter averages first-turn actions, long-context repos and the mean of GSM8K and instruction checks.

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

A clean-checkout rerun on Dec 13 scored the published Hugging Face checkpoint at 62.41% ± 2.21% overall and 48.43% ± 3.57% on coding over the same three seeds. Its weights are byte-identical to the checkpoint above. Most of the overall gap is the 6-task long-context repo suite, at 3 of 6 on every rerun seed. Every rerun seed (59.87%, 63.89%, 63.48%) still beats every base seed. The writeup has the full table, and the reports are `projects/gemma4_swe/results/comp_3seed_repro_clean_hf_*.json`.

A word 13-gram audit (`projects/gemma4_swe/contamination_audit.py`, report in `results/contamination_audit.json`) finds no overlap between the 917 training rows and 187 of the 190 eval items. The other three are BigCodeBench tasks that share only the alphabet or a run of consecutive numbers. GSM8K runs with a 1,024-token cap that includes reasoning, so its gain mostly reflects answering within a budget, not new math skill.

On items that played no part in training or checkpoint choice, the 80 next runnable BigCodeBench tasks and GSM8K test problems 41 to 240, one run at seed 42 raised the scores from 36.25% to 48.75% and from 44.00% to 80.50%. The audit finds no 13-gram overlap with training for these 280 items. Rerun with `--seeds 42 --bcb-skip 80 --gsm8k-start 40 --gsm8k-n 200`.

## PR-review follow-up (not the judged model)

After v2, I applied the same recipe to pull-request review in a separate checkpoint, measured in one run and not published. On `Qodo/PR-Review-Bench` (100 PRs, 580 defects), `Qwen/Qwen2.5-32B-Instruct` judge F1 rose from 2.4% for the base model to 26.0%, mostly because the base model ran out of tokens on 95 of 100 PRs. The writeup has the details, and the reports are in `projects/gemma4_swe/results/pr_review_*.json`.

## Links

- X post: https://x.com/yuvicodes/status/2132032999835521440
- Agent trajectories: https://huggingface.co/datasets/yuvich/gemma4-swe-halo-trajectories

## How to reproduce

Run from the root of the `work` checkout. On Modal, with no Hugging Face token needed, this is the exact command behind every number above:

```bash
modal run projects/gemma4_swe/modal_app.py::eval_comp_3seed --tag v2 --model-path yuvich/gemma-4-26B-A4B-swe-halo
modal run projects/gemma4_swe/modal_app.py::eval_comp_3seed --tag base --model-path google/gemma-4-26B-A4B-it
```

On your own H200 with Docker, `reproduce_eval.sh` runs the same evaluation in `halo:vllm-0.32.0-1.3.0` with the pinned libraries in `projects/gemma4_swe/eval-requirements.txt`:

```bash
bash projects/gemma4_swe/reproduce_eval.sh
bash projects/gemma4_swe/reproduce_eval.sh google/gemma-4-26B-A4B-it
```

Both run `python3 projects/gemma4_swe/run_competition_eval.py --model <model> --seeds 42,100,2026 --temperature 0.2 --out <json>`. Expect scores within the seed spread above. To retrain, run `bash projects/gemma4_swe/train_v2.sh` in `hopper-1.3.0` with fresh scratch mounted at `/mnt/halo`.

## What it builds on

- `google/gemma-4-26B-A4B-it`
- `nvidia/Open-SWE-Traces`
- `KodCode/KodCode-V1`
- `PrimeIntellect/verifiable-coding-problems`
- `bigcode/bigcodebench`
- `openai/gsm8k`
- PR-review follow-up only: `nebius/SWE-rebench-V2-PRs`, `SWE-bench/SWE-smith-trajectories`, `Qodo/PR-Review-Bench`, `Qwen/Qwen2.5-32B-Instruct`

## Limits

- Live multi-file coding repos averaged 36.11% vs 38.89% for base at temperature 0.2 across 3 seeds, even though greedy decoding was higher at 41.67% vs 33.33%.
- In the clean-checkout rerun, long-context repos scored 50.00% on every seed, below the base model's 55.55%, and live multi-file repos fell to 30.56%.
- Stage 3 offline DAPO lowered greedy 3-suite coding from 54.72% to 38.8% and was discarded.
- Single-H200 attention-only LoRA (`r=64`) only; full-parameter fine-tuning and multi-node expert parallelism were not tested.
- The same seven suites were used to choose among the 14 checkpoints, so they are not a fresh test of the final pick. The fresh-item check covers BigCodeBench and GSM8K only, in one run.
- BigCodeBench evaluates the first 80 v0.1.4 Instruct tasks whose Python libraries are installed in the container.

## Acknowledgment

- Rules read and accepted by: @yuvichh, 2026-12-06

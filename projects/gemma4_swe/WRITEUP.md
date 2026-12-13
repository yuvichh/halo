# Thought-calibrated SFT and Reverse-KL self-distillation for Gemma-4-26B-A4B software engineering

Team lead: `@yuvichh`
Track: `ft-gemma` · Partner track: `modal` · Base model: `google/gemma-4-26B-A4B-it`

## What I built and why

Base `google/gemma-4-26B-A4B-it` writes long reasoning traces that exhaust token budgets before emitting code. Under greedy decoding at `reasoning_effort="medium"`, it truncates 9 of 12 hard out-of-distribution engineering probes at 8,192 tokens and emits empty code on 28 of 80 BigCodeBench v0.1.4 tasks at 6,144 tokens. Its three-suite software engineering macro pass rate is 28.75%, and its seven-suite average is 51.8%.

I post-trained `google/gemma-4-26B-A4B-it` with Halo into a concise software engineering and agentic tool-use model on a single NVIDIA H200 GPU. Stage 1 runs attention-only LoRA supervised fine-tuning (`r=64, alpha=128`) on 657 thought-calibrated examples. Stage 2 runs Halo's privileged Reverse-KL self-distillation (`scripts/training/distillation/self_distill.py`) on 260 strictly disjoint examples with gold patches injected only into the teacher context.

The Stage 2 checkpoint (`stage2-v2-opd`) eliminates truncation on both coding benchmarks: 0 of 12 OOD probes and 0 of 80 BigCodeBench tasks truncate. It raises the three-suite software engineering macro pass rate from 28.75% to 54.72% under greedy decoding on 1x H200, a gain of 26.0 percentage points. Across all seven execution-verified suites (190 tasks total), the overall average climbs from 51.8% to 61.7%. General math rises from 37.5% to 75.0% on GSM8K, and instruction following rises from 45.0% to 70.0% on IFEval.

A second 24K-context, 100% on-policy checkpoint (`stage2-v6-opd`) trained with zero missing-reasoning turns reaches 87.5% on GSM8K under greedy decoding, though `stage2-v2-opd` outperforms it across three seeds (`65.32%` vs `52.94%`, including `72.22%` vs `16.67%` on 20K long-context repos) and serves live at 256K context on Modal for interactive coding agents.

## Method

The v2 runs kept the 128 MoE experts and router frozen. LoRA (`r=64, alpha=128, dropout=0.0`) targeted `q_proj`, `k_proj`, `v_proj` and `o_proj` with `moe_balancing: none`, `attn_implementation: sdpa`, `bf16: true` and `train_on_completions_only: true`. Both stages used `jinja-templates/gemma4/gemma4-reasoning-effort.jinja`.

### Thought-budget calibration

In v1, mixing 562 `open-r1/codeforces-cots` DeepSeek-R1 trajectories with a median thought length of 12,961 characters caused Gemma-4 to overthink on every prompt. All 12 OOD probes truncated with empty answers and 77 of 80 BigCodeBench tasks emitted no code. The three-suite macro fell from 28.75% to 4.0%.

In v2 (`projects/gemma4_swe/data_pipeline_v2.py`), I removed the DeepSeek-R1 traces. The source counts below include train and test rows. I set aside 34 of 691 SFT rows and 20 of 280 OPD rows, leaving 657 and 260 input rows respectively.

- 295 SFT and 75 OPD concise multi-harness tool trajectories from `nvidia/Open-SWE-Traces` v2.0, filtered to `resolved == 1` Python repos, capped at 1,800 characters per thought turn and normalized to native Gemma-4 tool calls.
- 372 SFT and 205 OPD on-policy execution-verified coding completions harvested from `google/gemma-4-26B-A4B-it` at `reasoning_effort="low"` over `KodCode/KodCode-V1` and `PrimeIntellect/verifiable-coding-problems`, filtered by sandbox unit tests at an 82.7% SFT and 82.0% OPD pass rate, then distilled into `reasoning_effort="medium"`.
- 24 concise epistemic honesty and mathematical impossibility refusal examples disjoint from the two evaluation impossibility probes.

Median thought length across the v2 SFT set is 197 characters, with a maximum of 2,081 characters.

### Two-stage Halo training

Stage 1 (`projects/gemma4_swe/configs/stage1_v2_sft_gemma4_26b_a4b.yaml`) runs `scripts/training/sft.py` for 2 epochs at `lr=5e-5` with a cosine schedule, effective batch size 16 and `max_length=10240` on 1x H200. I then merge the LoRA adapter into bf16 weights.

Stage 2 (`projects/gemma4_swe/configs/stage2_v2_opd_gemma4_26b_a4b.yaml`) runs `scripts/training/distillation/self_distill.py` for 1 epoch at `lr=3e-5` on the merged Stage 1 weights. It uses `sdpg_loss: reverse_kl`, `sdpg_beta_base: 1.0`, `opd_exclude_eos: true`, `use_chunked_distillation_loss: true`, `confidence_weight_opd: true` and `confidence_power: 1.5`. The teacher receives the reference patch or verified solution in a privileged hint appended to the final user turn while the student sees only the unhinted prompt.

Adding a third offline DAPO stage (`stage3-v2-dapo`) on top of Stage 2 dropped the three-suite macro from 54.72% to 38.8%, so I stopped at Stage 2 OPD.

### Long-context tool-use ablations and serving fix

Real agentic coding clients send about 18,200 prompt tokens on Turn 1 and omit `reasoning_effort`. Across v3, v4, v5 and v6 at 24,576-token context on 1x H200, I isolated four behaviors:

- Uncalibrated long-context turns with missing reasoning channels (`no_rc`) reintroduced OOD and BigCodeBench truncation in v3 and v4.
- Lowering LoRA rank to `r=32` at `lr=3.5e-5` with 225 `medium` rows in v5 collapsed BigCodeBench to 9 of 80 with 65 empty-code truncations. Halo Stage 2 Reverse-KL OPD alone still lifted v5 live multi-file repos from 1 of 12 to 4 of 12 and long-context repos from 1 of 6 to 4 of 6.
- Restoring `r=64`, `lr=5e-5` and all 418 `medium` rows with zero `no_rc` turns across 1,580 assistant turns in v6 eliminated OOD truncation at 0 of 12, raised BigCodeBench to 35 of 80 after SFT and 33 of 80 after OPD, and reached 35 of 40 on GSM8K.
- Setting `effective_effort = reasoning_effort or "medium"` and removing the post-tool-response `<|channel>thought\n` prefill in the serving chat template keeps vLLM's streaming Gemma-4 reasoning and tool parsers aligned across multi-turn tool loops when clients omit `reasoning_effort`.

## Results

### Controlled 14-checkpoint ablation on 1x H200

All 14 checkpoints were scored on 1x H200 using vLLM with `--enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4` and `jinja-templates/gemma4/gemma4-reasoning-effort.jinja`. Every task is execution-verified in isolated Python or pytest harnesses, except IFEval, which uses deterministic programmatic checkers.

| Checkpoint | Hard OOD (12) | OOD trunc | Live repos (12) | BigCodeBench (80) | BCB no code | 3-suite avg | 18K action (20) | LongCtx repos (6) | GSM8K (40) | IFEval (20) | 7-suite all |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base 26B | 2/12 (16.7%) | 9 | 4/12 (33.3%) | 29/80 (36.3%) | 28 | 28.8% | 20/20 | 5/6 | 15/40 (37.5%) | 9/20 (45.0%) | 51.8% |
| v1 SFT (R1 CoT) | 0/12 (0.0%) | 12 | 1/12 (8.3%) | 3/80 (3.8%) | 77 | 4.0% | n/a | n/a | n/a | n/a | n/a |
| v1 OPD (R1 CoT) | 0/12 (0.0%) | 12 | 2/12 (16.7%) | 2/80 (2.5%) | 78 | 6.4% | n/a | n/a | n/a | n/a | n/a |
| v2 Stage 1 SFT | 7/12 (58.3%) | 2 | 4/12 (33.3%) | 36/80 (45.0%) | 0 | 45.6% | n/a | n/a | n/a | n/a | n/a |
| v2 Stage 2 OPD | 9/12 (75.0%) | 0 | 5/12 (41.7%) | 38/80 (47.5%) | 0 | 54.7% | 20/20 | 2/6 | 30/40 (75.0%) | 14/20 (70.0%) | 61.7% |
| v2 Stage 3 DAPO | 6/12 (50.0%) | 0 | 3/12 (25.0%) | 33/80 (41.3%) | 3 | 38.8% | n/a | n/a | n/a | n/a | n/a |
| v3 Stage 1 SFT | 4/12 (33.3%) | 5 | 2/12 (16.7%) | 28/80 (35.0%) | 25 | 28.3% | 20/20 | 3/6 | 18/40 (45.0%) | 13/20 (65.0%) | 48.3% |
| v3 Stage 2 OPD | 4/12 (33.3%) | 5 | 4/12 (33.3%) | 31/80 (38.8%) | 25 | 35.1% | 20/20 | 2/6 | 24/40 (60.0%) | 11/20 (55.0%) | 49.4% |
| v4 Stage 1 SFT | n/a | n/a | n/a | n/a | n/a | n/a | 20/20 | 2/6 | 23/40 (57.5%) | 11/20 (55.0%) | n/a |
| v4 Stage 2 OPD | n/a | n/a | n/a | n/a | n/a | n/a | 20/20 | 2/6 | 29/40 (72.5%) | 12/20 (60.0%) | n/a |
| v5 Stage 1 SFT (r=32) | 4/12 (33.3%) | 7 | 1/12 (8.3%) | 9/80 (11.3%) | 65 | 17.6% | 20/20 | 1/6 | 28/40 (70.0%) | 12/20 (60.0%) | 39.1% |
| v5 Stage 2 OPD (r=32) | 5/12 (41.7%) | 6 | 4/12 (33.3%) | 9/80 (11.3%) | 60 | 28.7% | 20/20 | 4/6 | 30/40 (75.0%) | 12/20 (60.0%) | 53.4% |
| v6 Stage 1 SFT (r=64) | 7/12 (58.3%) | 0 | 3/12 (25.0%) | 35/80 (43.8%) | 1 | 42.4% | 20/20 | 3/6 | 28/40 (70.0%) | 12/20 (60.0%) | 57.0% |
| v6 Stage 2 OPD (r=64) | 6/12 (50.0%) | 0 | 4/12 (33.3%) | 33/80 (41.3%) | 1 | 41.5% | 20/20 | 3/6 | 35/40 (87.5%) | 12/20 (60.0%) | 58.1% |

### Three-seed competition evaluation

Running `projects/gemma4_swe/run_competition_eval.py` across seeds 42, 100 and 2026 at temperature 0.2 on 1x H200 (190 tasks per seed, 570 runs per model) shows a 13.45-point overall gain and a 2.84x wall-clock speedup for `stage2-v2-opd` over `google/gemma-4-26B-A4B-it`. Every `v2 OPD` seed (67.43%, 66.04%, 62.50%) exceeds every base seed (51.25%, 56.25%, 48.12%).

| Suite (tasks per seed) | Base 26B (mean ± std) | Halo v2 OPD (mean ± std) | Halo v6 OPD (mean ± std) | v2 OPD vs Base |
|---|---:|---:|---:|---:|
| 7-suite overall macro (190) | 51.87% ± 4.10% | 65.32% ± 2.54% | 52.94% ± 4.42% | +13.45 pts |
| 3-suite SWE/coding macro (104) | 36.48% ± 1.26% | 47.13% ± 1.03% | 44.21% ± 7.40% | +10.65 pts |
| Hard OOD engineering probes (12) | 30.55% ± 4.81% | 61.11% ± 4.82% | 61.11% ± 9.62% | +30.56 pts |
| Live multi-file coding repos (12) | 38.89% ± 4.82% | 36.11% ± 4.82% | 27.78% ± 12.73% | -2.78 pts |
| BigCodeBench v0.1.4 (80) | 40.00% ± 1.25% | 44.17% ± 1.91% | 43.75% ± 1.25% | +4.17 pts |
| 4-suite long-context tool and general macro (86) | 67.27% ± 8.65% | 83.52% ± 5.61% | 61.67% ± 1.74% | +16.25 pts |
| Long-context 18K Turn-1 tool action (20) | 100.00% ± 0.00% | 100.00% ± 0.00% | 100.00% ± 0.00% | 0.00 pts |
| Long-context 20K live coding repos (6) | 55.55% ± 25.46% | 72.22% ± 19.24% | 16.67% ± 0.00% | +16.67 pts |
| GSM8K test math (40) | 42.50% ± 4.33% | 85.00% ± 4.33% | 75.00% ± 8.66% | +42.50 pts |
| IFEval instruction checks (20) | 50.00% ± 0.00% | 71.67% ± 2.89% | 61.67% ± 2.89% | +21.67 pts |
| Wall-clock time for 3 seeds | 53.8 min | 19.0 min | 21.3 min | 2.84x faster |

### Clean-checkout rerun

On Dec 13, I cloned the public fork's `work` branch and ran the same command against the published Hugging Face checkpoint, on one Modal H200. Its 11 weight files are byte-identical to the checkpoint scored above, and the eval code had not changed. The overall score came out 2.9 points lower, about one standard deviation, and most of the gap is in the 6-task long-context repo suite.

| Suite (tasks per seed) | Base 26B | v2 OPD, published run | v2 OPD, clean rerun |
|---|---:|---:|---:|
| 7-suite overall macro (190) | 51.87% | 65.32% | 62.41% ± 2.21% |
| 3-suite SWE/coding macro (104) | 36.48% | 47.13% | 48.43% ± 3.57% |
| Hard OOD engineering probes (12) | 30.55% | 61.11% | 72.22% |
| Live multi-file coding repos (12) | 38.89% | 36.11% | 30.56% |
| BigCodeBench v0.1.4 (80) | 40.00% | 44.17% | 42.50% |
| 4-suite long-context tool and general macro (86) | 67.27% | 83.52% | 76.39% |
| Long-context 18K Turn-1 tool action (20) | 100.00% | 100.00% | 100.00% |
| Long-context 20K live coding repos (6) | 55.55% | 72.22% | 50.00% |
| GSM8K test math (40) | 42.50% | 85.00% | 85.00% |
| IFEval instruction checks (20) | 50.00% | 71.67% | 73.33% |

Every rerun seed (59.87%, 63.89%, 63.48%) still beats every base seed, the best of which is 56.25%. One task moves the long-context repo suite by 16.7 points and the live repo suite by 8.3. The reports are `projects/gemma4_swe/results/comp_3seed_repro_clean_hf_s42.json` and `comp_3seed_repro_clean_hf_s100_2026.json`.

### Contamination check

`projects/gemma4_swe/contamination_audit.py` compares every word 13-gram in the 917 training rows of the published dataset (revision `dd1db70`) with every eval item. That covers prompts, repo files, hidden tests, BigCodeBench solutions and tests, and GSM8K answers. 187 of the 190 items share no 13-gram with training. The other three are BigCodeBench tasks 2, 3 and 38, and their shared 13-grams are the alphabet `a b c ... m` and the count `10 11 12 ... 22`. The report is `projects/gemma4_swe/results/contamination_audit.json`, and this command reruns it on CPU:

```bash
python3 projects/gemma4_swe/contamination_audit.py --out /tmp/contamination_audit.json
```

GSM8K and the instruction checks run with a 1,024-token cap that includes reasoning. The base model's 42.5% on GSM8K is low for a model of its size, so read that gain as answering within a budget, the same effect as on the coding suites, rather than new math skill.

### Fresh items

The suites above also chose among the 14 checkpoints. To test on items that played no part in that choice, I ran the 81st to 160th runnable BigCodeBench tasks (IDs 113 to 205) and GSM8K test problems 41 to 240, once each at seed 42 and temperature 0.2. The audit finds no 13-gram overlap between these 280 items and the training rows (`projects/gemma4_swe/results/contamination_audit_fresh.json`).

| Fresh suite | Base 26B | v2 OPD |
|---|---:|---:|
| BigCodeBench v0.1.4, 80 new tasks | 29/80 (36.25%) | 39/80 (48.75%) |
| GSM8K test, 200 new problems | 88/200 (44.00%) | 161/200 (80.50%) |

The same runs repeated the other five suites on their usual items. `comp_3seed_fresh_base_s42.json` and `comp_3seed_fresh_v2_s42.json` hold every number, and this command reruns the check:

```bash
modal run projects/gemma4_swe/modal_app.py::eval_comp_3seed --tag fresh --model-path yuvich/gemma-4-26B-A4B-swe-halo --seeds 42 --bcb-skip 80 --gsm8k-start 40 --gsm8k-n 200
```

## Limitations and regressions

- At temperature 0.2 across 3 seeds, live multi-file coding repos (12 repos) averaged 36.11% ± 4.82% vs 38.89% ± 4.82% for Base 26B (-2.78 points), even though greedy decoding was higher (41.67% vs 33.33%).
- Under greedy decoding, long-context Suite B (`longctx_live_repos`, 6 repos) dropped from 5 of 6 on Base 26B to 2 of 6 on `v2 OPD` and 3 of 6 on `v6 OPD` (while at temperature 0.2 across 3 seeds `v2 OPD` outperformed Base 26B at 72.22% vs 55.55%). Turn-by-turn traces showed that the long-context harness told the agent `Working directory: /workspace/project` and stripped `/workspace/project/` in `read`, `edit` and `write`, whereas `bash` did not rewrite `/workspace/project` to the temporary workspace path. Fine-tuned checkpoints followed the `<env>` directive and lost turns hitting `No such file or directory` inside `bash`. I kept the harness unchanged so all 14 checkpoints remained comparable.
- In the clean-checkout rerun, long-context repos scored 50.00% on every seed, below the base model's 55.55%, and live multi-file repos fell to 30.56%.
- Stage 3 offline DAPO (`stage3-v2-dapo`) reduced performance across all three coding suites compared with Stage 2 OPD, dropping from 54.7% to 38.8%.
- All training and evaluation ran on a single NVIDIA H200 GPU with LoRA on attention projections only; full-parameter fine-tuning and multi-node expert parallelism were not tested.
- The same seven suites were used to choose among the 14 checkpoints, so they are not a fresh test of the final pick. The fresh-item check covers BigCodeBench and GSM8K only, in one run.
- BigCodeBench evaluation covers the first 80 v0.1.4 Instruct tasks whose Python libraries are installed in the evaluation container, rather than all 1,140 tasks.

## Pull-request review follow-up

After the v2 submission, I pointed the same recipe at code review: read a pull request and list its defects as JSON, the job of a review bot. This is a separate checkpoint (`stage1-v7b-sft`), measured in one run and not published. It is not the submitted model.

The base model failed here for the same reason it failed on coding. On 95 of 100 PRs, it ran out of tokens before giving an answer.

The SFT data holds 514 multi-file PRs with 4 to 8 defects each. Real bug fixes from `nebius/SWE-rebench-V2-PRs` are reversed back into bugs, and repository-rule violations are added. Base Gemma 4 wrote each review with the answer key in its prompt, and a review was kept only if it reached F1 0.70 and recall 0.65 against the injected defects, caught half the rule violations and did not quote the key. Repositories in the benchmark were filtered out. With 260 resolved `SWE-bench/SWE-smith-trajectories` and 313 v2 rows, the set has 1,044 training rows.

I measured on `Qodo/PR-Review-Bench`: 100 merged PRs with 580 labelled defects across 8 repositories and 7 languages. A deterministic matcher and `Qwen/Qwen2.5-32B-Instruct` as judge each graded the findings.

| Model | F1, matcher | F1, judge | Judge precision / recall | No answer |
|---|---:|---:|---:|---:|
| Base `gemma-4-26B-A4B-it` | 2.7% | 2.4% | 87.5% / 1.2% | 95% |
| v2 OPD (submitted) | 10.2% | 9.2% | 60.4% / 5.0% | 69% |
| PR-review SFT | 29.2% | 26.0% | 56.3% / 16.9% | 4% |

Offline DAPO on top of the PR-review SFT left the judge F1 at 26.1% and solved one fewer fresh coding repo (5 of 10 against 6), so I stopped there. Recall is the weak point, at about one labelled defect found in six. The reports are `projects/gemma4_swe/results/pr_review_*.json`. The code is `data_pipeline_v7b.py`, `eval_frontier_v7.py` and the `*_v7b_*` configs.

## How to reproduce

Run every command from the root of the `work` checkout. Scores move between runs at temperature 0.2. Over three seeds, expect the fine-tuned model to land between about 62% and 65% overall and the base model near 52%.

### Evaluate on Modal

Every number above was measured this way, and the clean rerun used exactly this command. It needs a Modal account and `pip install modal`, and no Hugging Face token. It builds the vLLM image with the pinned libraries in `projects/gemma4_swe/eval-requirements.txt`, creates a Modal Volume named `veridoc-halo-runs` for caches and reports, and prints the summary at the end. Three seeds take about 20 minutes for the fine-tuned model and about 55 for the base model, plus the first download.

```bash
pip install modal && modal setup
modal run projects/gemma4_swe/modal_app.py::eval_comp_3seed --tag v2 --model-path yuvich/gemma-4-26B-A4B-swe-halo
modal run projects/gemma4_swe/modal_app.py::eval_comp_3seed --tag base --model-path google/gemma-4-26B-A4B-it
```

### Evaluate on your own H200

`projects/gemma4_swe/reproduce_eval.sh` runs the same evaluation with Docker in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, after installing the same pinned libraries. Set `HF_CACHE` to a host directory with about 60 GB free. The report goes to `~/halo-eval`, outside the checkout, or to `OUT_DIR`.

```bash
bash projects/gemma4_swe/reproduce_eval.sh
bash projects/gemma4_swe/reproduce_eval.sh google/gemma-4-26B-A4B-it
```

In a container that already has the libraries, the underlying command is:

```bash
python3 projects/gemma4_swe/run_competition_eval.py \
  --model yuvich/gemma-4-26B-A4B-swe-halo \
  --seeds 42,100,2026 \
  --temperature 0.2 \
  --out /tmp/gemma4_v2_eval.json
```

The installed libraries decide which BigCodeBench tasks run. The task IDs are in `projects/gemma4_swe/results/base_26b.json` under `bigcodebench.items`. The overall score averages the coding and tool/general groups equally. The tool/general group averages first-turn actions, long-context repos and the mean of GSM8K and instruction checks. First-turn actions use temperature 0.7 regardless of `--temperature`.

### Retrain

Use `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with fresh scratch mounted at `/mnt/halo`. The script downloads the two public training files, trains each adapter and merges it into its parent in bfloat16. Stage 2 starts from the merged Stage 1 weights.

```bash
bash projects/gemma4_swe/train_v2.sh
```

## Platforms used

- **Modal:** Ran every GPU and CPU workload in `projects/gemma4_swe/modal_app.py`. This included six dataset-building and on-policy harvesting runs, 14 Halo SFT, Reverse-KL OPD and DAPO training and adapter-merge jobs on 1x NVIDIA H200 GPUs (about 15 minutes per SFT run and 4 minutes per OPD run), 22 single-seed and three-seed vLLM evaluations across seven suites on 1x H200, and the live scale-to-zero 256K-context vLLM endpoint. A shared Modal Volume (`veridoc-halo-runs`) stored datasets, merged checkpoints and evaluation JSONs across ephemeral H200 containers.
- **Modal, PR-review follow-up:** Data synthesis, five training runs, evaluations and `Qwen/Qwen2.5-32B-Instruct` judging, each on 1x H200.
- **Hugging Face:** Hosted the base model, source datasets, [checkpoint](https://huggingface.co/yuvich/gemma-4-26B-A4B-swe-halo), [training data](https://huggingface.co/datasets/yuvich/gemma4-swe-halo-data-v2) and [writeup](https://huggingface.co/spaces/yuvich/gemma4-26b-swe-halo-writeup) and [agent trajectories](https://huggingface.co/datasets/yuvich/gemma4-swe-halo-trajectories).

## Third-party materials

- Base model: `google/gemma-4-26B-A4B-it` under the Gemma Terms of Use.
- Training framework and chat template: White Circle Halo (`scripts/training/sft.py`, `scripts/training/distillation/self_distill.py`, `jinja-templates/gemma4/gemma4-reasoning-effort.jinja`).
- Source datasets: `nvidia/Open-SWE-Traces` v2.0, `KodCode/KodCode-V1`, `PrimeIntellect/verifiable-coding-problems`, `open-r1/codeforces-cots` in the v1 ablation only, `bigcode/bigcodebench` v0.1.4 and `openai/gsm8k`.
- PR-review follow-up: `nebius/SWE-rebench-V2-PRs`, `SWE-bench/SWE-smith-trajectories`, `Qodo/PR-Review-Bench` for evaluation and `Qwen/Qwen2.5-32B-Instruct` as judge.
- Inference server: vLLM with native Gemma-4 tool-call and reasoning parsers.

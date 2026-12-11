I post-trained google/gemma-4-26B-A4B-it with White Circle Halo on a single Modal H200 for software engineering and OpenCode tool use.

Base Gemma-4-26B-A4B-it burns through token budgets on long reasoning loops before writing code. Under greedy decoding it truncates 9 of 12 hard OOD engineering probes at 8,192 tokens and emits empty code on 28 of 80 BigCodeBench tasks at 6,144 tokens.

Training on DeepSeek-R1 long traces in v1 made truncation total and collapsed coding to 4.0%. Switching to concise execution-verified on-policy trajectories with attention-only LoRA SFT (r=64) and Halo's privileged Reverse-KL self-distillation removed truncation completely.

Across 3 seeds (570 execution-verified runs per model on 1x H200), our Halo v2 OPD checkpoint lifts 7-suite accuracy from 51.87% to 65.32% (+13.45 points) and cuts evaluation wall-clock time from 53.8 minutes to 19.0 minutes (2.84x faster). Hard OOD doubles from 30.55% to 61.11%, LongCtx OpenCode repos rise from 55.55% to 72.22%, GSM8K doubles from 42.50% to 85.00% and IFEval climbs from 50.00% to 71.67%.

All 14 checkpoints, data pipelines and one-command 3-seed reproduction code are in the writeup: https://huggingface.co/spaces/YuvrajBiswal/gemma4-26b-swe-halo-writeup

Attach image: projects/gemma4_swe/figures/three_seed_results.png

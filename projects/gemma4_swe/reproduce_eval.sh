#!/usr/bin/env bash
# Score a model on the 7-suite eval inside the pinned vLLM image, on one H200 with Docker.
# Usage, from the checkout root:
#   bash projects/gemma4_swe/reproduce_eval.sh                                # fine-tuned, seeds 42,100,2026
#   bash projects/gemma4_swe/reproduce_eval.sh google/gemma-4-26B-A4B-it      # base model
# Optional: OUT_DIR=<host dir for the report, outside the checkout>, SEEDS=<comma list>,
# HF_CACHE=<host dir with ~60 GB free>.
set -euo pipefail

model=${1:-yuvich/gemma-4-26B-A4B-swe-halo}
seeds=${SEEDS:-42,100,2026}
out_dir=${OUT_DIR:-$HOME/halo-eval}
out_name=repro_${model##*/}.json
hf_cache=${HF_CACHE:-$HOME/.cache/huggingface}
image=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0

if [[ ! -f projects/gemma4_swe/run_competition_eval.py ]]; then
    echo "Run this from the root of the halo checkout." >&2
    exit 1
fi
mkdir -p "$hf_cache" "$out_dir"

docker run --rm --gpus all --ipc=host --shm-size=32g \
    -e HF_HOME=/hf -e TOKENIZERS_PARALLELISM=false -e MPLBACKEND=Agg \
    -v "$hf_cache:/hf" -v "$out_dir:/out" -v "$PWD:/workspace" -w /workspace \
    --entrypoint bash "$image" -c "
        set -euo pipefail
        ln -sf \"\$(which python3)\" /usr/local/bin/python
        python3 -m pip install --no-cache-dir -q -r projects/gemma4_swe/eval-requirements.txt
        python3 projects/gemma4_swe/run_competition_eval.py \
            --model '$model' --seeds '$seeds' --temperature 0.2 --out '/out/$out_name'"

echo "Scores: $out_dir/$out_name. Compare with projects/gemma4_swe/results/comp_3seed_stage2_v2_opd.json"
echo "and the clean reruns in projects/gemma4_swe/results/comp_3seed_repro_clean_hf_*.json."

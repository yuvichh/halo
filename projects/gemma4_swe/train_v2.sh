#!/usr/bin/env bash
# Run from the checkout root in halo:hopper-1.3.0 with fresh scratch mounted at /mnt/halo.
set -euo pipefail

root=/mnt/halo/gemma4_swe
ckpt=$root/checkpoints
configs=projects/gemma4_swe/configs
for path in "$root/data_v2" "$ckpt"/stage{1-v2-sft,2-v2-opd}{,-merged}; do
    if [[ -e $path ]]; then
        echo "Refusing to reuse $path. Mount fresh scratch at /mnt/halo." >&2
        exit 1
    fi
done

export HF_HOME=/mnt/halo/hf
hf download yuvich/gemma4-swe-halo-data-v2 sft/train.parquet opd/train.parquet \
    --repo-type dataset --revision dd1db70b313ed4f0994f1c0cc0bce6b1256ff3bd --local-dir "$root/data_v2"

merge() {
    python3 scripts/after_training/merge_peft_adapters.py \
        --adapter_dir "$ckpt/$1/checkpoint-$2" --output_dir "$ckpt/$1-merged" \
        --streaming --dtype bfloat16
}

python3 scripts/training/sft.py "$configs/stage1_v2_sft_gemma4_26b_a4b.yaml" \
    --model_revision=4d7ae4984b7db7de8f8457170b3f1a419ee76d52
merge stage1-v2-sft 78
python3 scripts/training/distillation/self_distill.py "$configs/stage2_v2_opd_gemma4_26b_a4b.yaml"
merge stage2-v2-opd 16

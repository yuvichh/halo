"""CPU-only Modal uploader for publishing the merged Gemma-4-26B-A4B SWE checkpoint
and the data_v2 training dataset directly from Modal Volume `veridoc-halo-runs` to Hugging Face.

Usage:
    modal run projects/gemma4_swe/hf_upload_modal.py
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import modal

APP_NAME = "gemma4-26b-swe-hf-upload"
VOLUME_NAME = "veridoc-halo-runs"

MODEL_REPO_ID = "yuvich/gemma-4-26B-A4B-swe-halo"
DATASET_REPO_ID = "yuvich/gemma4-swe-halo-data-v2"
SPACE_REPO_ID = "yuvich/gemma4-26b-swe-halo-writeup"
SPACE_URL = f"https://huggingface.co/spaces/{SPACE_REPO_ID}"
MODAL_ENDPOINT = "https://yuvraj-cyborg--gemma4-26b-swe-halo-serve-opencode.modal.run/v1"

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/workspace")

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, version=2)

upload_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub>=0.30.0", "hf_transfer>=0.1.9")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_file(
        str(REPO_ROOT / "projects" / "gemma4_swe" / "gemma4-opencode-serve.jinja"),
        "/workspace/gemma4-opencode-serve.jinja",
    )
    .add_local_file(
        str(REPO_ROOT / "projects" / "gemma4_swe" / "space" / "README.md"),
        "/workspace/space/README.md",
    )
    .add_local_file(
        str(REPO_ROOT / "projects" / "gemma4_swe" / "space" / "index.html"),
        "/workspace/space/index.html",
    )
    .add_local_file(
        str(REPO_ROOT / "projects" / "gemma4_swe" / "figures" / "three_seed_results.png"),
        "/workspace/space/three_seed_results.png",
    )
    .add_local_file(
        str(REPO_ROOT / "projects" / "gemma4_swe" / "figures" / "truncation_collapse.png"),
        "/workspace/space/truncation_collapse.png",
    )
    .add_local_file(
        str(REPO_ROOT / "projects" / "gemma4_swe" / "figures" / "ablation_matrix.png"),
        "/workspace/space/ablation_matrix.png",
    )
)

MODEL_CARD = f"""---
base_model: google/gemma-4-26B-A4B-it
license: gemma
library_name: transformers
pipeline_tag: text-generation
language:
  - en
tags:
  - gemma4
  - moe
  - halo
  - software-engineering
  - tool-calling
  - self-distillation
  - reverse-kl
datasets:
  - {DATASET_REPO_ID}
---

# Gemma-4-26B-A4B-SWE (Halo v2 OPD)

I post-trained `google/gemma-4-26B-A4B-it` for the White Circle Halo Competition with [Halo](https://github.com/whitecircle/halo) on one NVIDIA H200. The model targets software engineering and native tool calling.

- **Writeup & Figures:** {SPACE_URL}
- **Training Dataset:** [{DATASET_REPO_ID}](https://huggingface.co/datasets/{DATASET_REPO_ID})
- **Live 256K vLLM Endpoint (Modal, scale-to-zero):** `{MODAL_ENDPOINT}`

## Method

Two-stage attention-only LoRA post-training keeping all 128 MoE experts and the router frozen:

1. **Stage 1 — Thought-calibrated LoRA SFT** (`r=64, alpha=128` on `q_proj, k_proj, v_proj, o_proj`, `lr=5e-5`, 2 epochs, `max_length=10240`) on 657 execution-verified traces (`nvidia/Open-SWE-Traces` v2.0 + on-policy `google/gemma-4-26B-A4B-it` unit-test-verified coding completions over `KodCode/KodCode-V1` and `PrimeIntellect/verifiable-coding-problems`, plus 24 epistemic honesty refusals).
2. **Stage 2 — Privileged Reverse-KL Self-Distillation (Halo SDPG)** (`lr=3e-5`, 1 epoch, `sdpg_loss=reverse_kl`, `sdpg_beta_base=1.0`, `opd_exclude_eos=true`, `confidence_weight_opd=true`, `confidence_power=1.5`) on 260 strictly disjoint examples with gold patches injected only into the teacher context.

Merged into standalone BF16 weights (`stage2-v2-opd-merged`).

## Verified 3-Seed Results (`seeds = 42, 100, 2026`, `temperature = 0.2`, 1× H200)

Each seed covers 190 tasks on vLLM, with temperature 0.7 for first-turn actions. Coding and tool/general each contribute half the score. The latter averages first-turn actions, long-context repos and the mean of GSM8K and instruction checks.

| Suite (tasks per seed) | Base 26B (mean ± std) | **Halo v2 OPD (mean ± std)** | Delta |
|---|---:|---:|---:|
| **7-suite overall macro (190)** | `51.87% ± 4.10%` | **`65.32% ± 2.54%`** | **`+13.45 pts`** |
| **3-suite SWE/coding macro (104)** | `36.48% ± 1.26%` | **`47.13% ± 1.03%`** | **`+10.65 pts`** |
| Hard OOD engineering probes (12) | `30.55% ± 4.81%` | **`61.11% ± 4.82%`** | **`+30.56 pts`** |
| Live multi-file coding repos (12) | `38.89% ± 4.82%` | `36.11% ± 4.82%` | `-2.78 pts` *(greedy: `41.7%` vs `33.3%`)* |
| BigCodeBench v0.1.4 (80) | `40.00% ± 1.25%` | **`44.17% ± 1.91%`** | **`+4.17 pts`** |
| **4-suite long-context tool & general (86)** | `67.27% ± 8.65%` | **`83.52% ± 5.61%`** | **`+16.25 pts`** |
| Long-context 18K Turn-1 tool action (20) | `100.00% ± 0.00%` | **`100.00% ± 0.00%`** | `0.00 pts` |
| Long-context 20K live coding repos (6) | `55.55% ± 25.46%` | **`72.22% ± 19.24%`** | **`+16.67 pts`** |
| GSM8K test math (40) | `42.50% ± 4.33%` | **`85.00% ± 4.33%`** | **`+42.50 pts`** |
| IFEval instruction checks (20) | `50.00% ± 0.00%` | **`71.67% ± 2.89%`** | **`+21.67 pts`** |
| **Wall-clock time for 3 seeds** | `53.8 min` | **`19.0 min`** | **`2.84× faster`** |

Under greedy decoding (`temperature = 0.0`), 3-suite SWE/coding rises from `28.75%` to `54.72%` (`+26.0 pts`) with `0/12` OOD truncations (vs `9/12` base) and `0/80` BigCodeBench empty-code truncations (vs `28/80` base).

## Serving with vLLM (Native Tool Calling & Reasoning)

```bash
vllm serve {MODEL_REPO_ID} \\
  --moe-backend triton \\
  --max-model-len 262144 \\
  --gpu-memory-utilization 0.90 \\
  --enable-auto-tool-choice \\
  --tool-call-parser gemma4 \\
  --reasoning-parser gemma4 \\
  --chat-template gemma4-serve.jinja
```

`gemma4-serve.jinja` is included in this repository so OpenAI-compatible clients that omit `reasoning_effort` default cleanly to `medium` and multi-turn streaming tool loops parse cleanly without leaking raw tool tokens.

## License

Derived from `google/gemma-4-26B-A4B-it` and distributed under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
"""

DATASET_CARD = f"""---
license: other
task_categories:
  - text-generation
language:
  - en
tags:
  - gemma4
  - halo
  - software-engineering
  - tool-calling
  - self-distillation
configs:
  - config_name: sft
    data_files:
      - split: train
        path: sft/train.parquet
      - split: test
        path: sft/test.parquet
  - config_name: opd
    data_files:
      - split: train
        path: opd/train.parquet
      - split: test
        path: opd/test.parquet
---

# Gemma-4-26B-A4B SWE Halo Dataset (`data_v2`)

I built this dataset for the White Circle Halo Competition with `projects/gemma4_swe/data_pipeline_v2.py` to train [`{MODEL_REPO_ID}`](https://huggingface.co/{MODEL_REPO_ID}) with [Halo](https://github.com/whitecircle/halo).

- **Model Checkpoint:** [{MODEL_REPO_ID}](https://huggingface.co/{MODEL_REPO_ID})
- **Writeup & Figures:** {SPACE_URL}

## Splits

The source counts below include both train and test rows. Training uses only the two `train.parquet` files with `reasoning_effort="medium"`.

- **`sft`** (657 train and 34 test rows): Stage 1 attention-only LoRA SFT.
  - 295 concise multi-harness tool trajectories from `nvidia/Open-SWE-Traces` v2.0 (`resolved == 1` Python repos, capped at 1,800 chars/thought, normalized to native Gemma-4 tool calls).
  - 372 on-policy execution-verified coding completions harvested from `google/gemma-4-26B-A4B-it` (`reasoning_effort="low"`) over `KodCode/KodCode-V1` and `PrimeIntellect/verifiable-coding-problems`, filtered by sandbox unit tests, then distilled into `reasoning_effort="medium"`.
  - 24 concise epistemic honesty and mathematical impossibility refusal examples (disjoint from all evaluation probes).
  - Median thought length: **197 characters** (max 2,081 characters).
- **`opd`** (260 train and 20 test rows): Stage 2 Halo privileged reverse-KL self-distillation.
  - 75 `nvidia/Open-SWE-Traces` trajectories + 205 on-policy execution-verified coding problems with privileged teacher hints.

## Upstream Sources

- `nvidia/Open-SWE-Traces` (v2.0)
- `KodCode/KodCode-V1`
- `PrimeIntellect/verifiable-coding-problems`
- On-policy completions generated with `google/gemma-4-26B-A4B-it` on Modal
"""


@app.function(
    image=upload_image,
    cpu=8.0,
    memory=16384,
    timeout=45 * 60,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def upload_dataset() -> str:
    from huggingface_hub import HfApi

    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    api.create_repo(repo_id=DATASET_REPO_ID, repo_type="dataset", private=False, exist_ok=True)

    src = Path("/mnt/halo/gemma4_swe/data_v2")
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "dataset"
        (stage / "sft").mkdir(parents=True)
        (stage / "opd").mkdir(parents=True)

        for rel in [
            "sft/train.parquet",
            "sft/test.parquet",
            "opd/train.parquet",
            "opd/test.parquet",
            "dataset_v2_summary.json",
            "v2_prep_summary.json",
        ]:
            p = src / rel
            if p.exists():
                shutil.copy2(p, stage / rel)
                print(f"[dataset] staged {rel} ({p.stat().st_size:,} bytes)", flush=True)

        (stage / "README.md").write_text(DATASET_CARD, encoding="utf-8")

        api.upload_folder(
            repo_id=DATASET_REPO_ID,
            repo_type="dataset",
            folder_path=str(stage),
            commit_message="Upload thought-calibrated execution-verified data_v2 (SFT + disjoint OPD splits)",
        )
    url = f"https://huggingface.co/datasets/{DATASET_REPO_ID}"
    print(f"[dataset] DONE -> {url}", flush=True)
    return url


@app.function(
    image=upload_image,
    cpu=8.0,
    memory=16384,
    timeout=60 * 60,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def upload_checkpoint() -> str:
    from huggingface_hub import HfApi

    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    api.create_repo(repo_id=MODEL_REPO_ID, repo_type="model", private=False, exist_ok=True)

    ckpt_dir = Path("/mnt/halo/gemma4_swe/checkpoints/stage2-v2-opd-merged")
    files = sorted(p.name for p in ckpt_dir.iterdir())
    print(f"[model] source files ({len(files)}): {files}", flush=True)

    # Upload all model files (excluding base README.md and any hidden cache/temp subdirs)
    api.upload_folder(
        repo_id=MODEL_REPO_ID,
        repo_type="model",
        folder_path=str(ckpt_dir),
        ignore_patterns=["README.md", ".cache/**", "**/.cache/**", "*.tmp", "tmp/**"],
        commit_message="Upload merged BF16 stage2-v2-opd weights (Gemma-4-26B-A4B SWE Halo)",
    )

    # Upload README.md model card and streaming chat template
    api.upload_file(
        repo_id=MODEL_REPO_ID,
        repo_type="model",
        path_or_fileobj=MODEL_CARD.encode("utf-8"),
        path_in_repo="README.md",
        commit_message="Update model card with verified 3-seed Halo evaluation results",
    )
    api.upload_file(
        repo_id=MODEL_REPO_ID,
        repo_type="model",
        path_or_fileobj="/workspace/gemma4-opencode-serve.jinja",
        path_in_repo="gemma4-serve.jinja",
        commit_message="Add streaming-safe multi-turn Gemma-4 chat template",
    )
    url = f"https://huggingface.co/{MODEL_REPO_ID}"
    print(f"[model] DONE -> {url}", flush=True)
    return url


@app.function(
    image=upload_image,
    cpu=2.0,
    memory=4096,
    timeout=10 * 60,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def update_cards() -> str:
    from huggingface_hub import HfApi

    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    api.upload_file(
        repo_id=MODEL_REPO_ID,
        repo_type="model",
        path_or_fileobj=MODEL_CARD.encode("utf-8"),
        path_in_repo="README.md",
        commit_message="Clean model card wording and document streaming serve template",
    )
    api.upload_file(
        repo_id=MODEL_REPO_ID,
        repo_type="model",
        path_or_fileobj="/workspace/gemma4-opencode-serve.jinja",
        path_in_repo="gemma4-serve.jinja",
        commit_message="Upload streaming-safe multi-turn gemma4-serve.jinja",
    )
    try:
        api.delete_file(
            repo_id=MODEL_REPO_ID,
            repo_type="model",
            path_in_repo="gemma4-opencode-serve.jinja",
            commit_message="Rename serving template to gemma4-serve.jinja",
        )
    except Exception:
        pass
    api.upload_file(
        repo_id=DATASET_REPO_ID,
        repo_type="dataset",
        path_or_fileobj=DATASET_CARD.encode("utf-8"),
        path_in_repo="README.md",
        commit_message="Clean dataset card tags and wording",
    )
    return "CARDS_UPDATED"


@app.function(
    image=upload_image,
    cpu=2.0,
    memory=4096,
    timeout=10 * 60,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def upload_space() -> str:
    from huggingface_hub import HfApi

    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    api.create_repo(
        repo_id=SPACE_REPO_ID,
        repo_type="space",
        space_sdk="static",
        private=False,
        exist_ok=True,
    )
    api.upload_folder(
        repo_id=SPACE_REPO_ID,
        repo_type="space",
        folder_path="/workspace/space",
        commit_message="Publish Halo Gemma-4-26B-A4B SWE writeup and high-DPI figures",
    )
    print(f"[space] DONE -> {SPACE_URL}", flush=True)
    return SPACE_URL


@app.local_entrypoint()
def main(target: str = "all"):
    handles = []
    if target == "meta":
        handles.append(("SPACE_URL", upload_space.spawn()))
        handles.append(("CARDS", update_cards.spawn()))
    else:
        if target in ("all", "space"):
            handles.append(("SPACE_URL", upload_space.spawn()))
        if target in ("all", "dataset"):
            handles.append(("DATASET_URL", upload_dataset.spawn()))
        if target in ("all", "model"):
            handles.append(("MODEL_URL", upload_checkpoint.spawn()))
    for label, h in handles:
        print(f"{label}: {h.get()}", flush=True)

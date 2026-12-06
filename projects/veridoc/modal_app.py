"""Modal execution harness for VeriDoc-Gemma4 (ft-gemma + modal partner track).

Mounts this checkout's `halo/`, `scripts/`, and `projects/veridoc/` over `/workspace`
inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` so Halo's Gemma 4 E2B audio-tower
fix (#411, commit 70cd62be) is active on every GPU run.

Typical flow:
  1. modal run projects/veridoc/modal_app.py::build_data        (CPU-only, ~$0.01)
  2. modal run projects/veridoc/modal_app.py::smoke_sft         (1x H100, 5 steps, ~2 min)
  3. modal run projects/veridoc/modal_app.py::eval_model --tag base
  4. modal run projects/veridoc/modal_app.py::train_sft         (1x H100, Stage 1 VLM SFT)
  5. modal run projects/veridoc/modal_app.py::eval_model --tag sft --adapter /mnt/halo/checkpoints/veridoc-gemma4-e2b-sft
  6. modal run projects/veridoc/modal_app.py::mine_smpo         (1x H100, on-policy verifier mining)
  7. modal run projects/veridoc/modal_app.py::train_smpo        (1x H100, Stage 2 VLM SMPO)
  8. modal run projects/veridoc/modal_app.py::eval_model --tag smpo --model-id /mnt/halo/checkpoints/veridoc-gemma4-e2b-sft-merged --adapter /mnt/halo/checkpoints/veridoc-gemma4-e2b-smpo
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/workspace")
APP_NAME = "veridoc-gemma4-halo"
VOLUME_NAME = "veridoc-halo-runs"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

COMMON_ENV = {
    "PYTHONPATH": "/workspace",
    "HALO_IN_CONTAINER": "1",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TMPDIR": "/mnt/halo/tmp",
    "HALO_DATA_ROOT": "/mnt/halo",
    "TOKENIZERS_PARALLELISM": "false",
}

# Lightweight CPU image for dataset construction & verification ($0 GPU cost)
cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("fonts-dejavu-core")
    .pip_install("datasets>=3.0.0", "pillow>=11.0.0", "pyarrow>=18.0.0")
    .env(COMMON_ENV)
    .add_local_dir(str(REPO_ROOT / "projects" / "veridoc"), "/workspace/projects/veridoc")
)

# Halo Hopper 1.3.0 GPU image overlaid with our checkout's halo/ + scripts/ + projects/veridoc/
gpu_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(COMMON_ENV)
    .add_local_dir(str(REPO_ROOT / "halo"), "/workspace/halo")
    .add_local_dir(str(REPO_ROOT / "scripts"), "/workspace/scripts")
    .add_local_dir(str(REPO_ROOT / "projects" / "veridoc"), "/workspace/projects/veridoc")
)


def _ensure_dirs() -> None:
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "veridoc_data", "veridoc_smpo", "eval_results"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)


def _run_cmd(cmd: list[str]) -> None:
    print("[modal] exec:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd="/workspace", check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {proc.returncode}: {' '.join(cmd)}")


@app.function(
    image=cpu_image,
    cpu=4.0,
    memory=16384,
    volumes={"/mnt/halo": volume},
    timeout=30 * 60,
)
def build_data(
    out_dir: str = "/mnt/halo/veridoc_data",
    synth_train_n: int = 1600,
    synth_repair_n: int = 480,
    synth_smpo_n: int = 360,
    synth_eval_n: int = 160,
    real_cord_repeat: int = 1,
    real_invoice_repeat: int = 1,
    docvqa_replay_n: int = 0,
    aokvqa_replay_n: int = 0,
) -> dict:
    _ensure_dirs()
    from projects.veridoc.build_datasets import build_all_datasets

    summary = build_all_datasets(
        out_dir=Path(out_dir),
        synth_train_n=synth_train_n,
        synth_repair_n=synth_repair_n,
        synth_smpo_n=synth_smpo_n,
        synth_eval_n=synth_eval_n,
        include_real=True,
        real_cord_repeat=real_cord_repeat,
        real_invoice_repeat=real_invoice_repeat,
        docvqa_replay_n=docvqa_replay_n,
        aokvqa_replay_n=aokvqa_replay_n,
    )
    volume.commit()
    return summary


@app.function(
    image=gpu_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    timeout=30 * 60,
)
def smoke_sft() -> str:
    """5-step VLM SFT smoke test proving Gemma 4 E2B loads, trains, and saves cleanly in Halo."""
    _ensure_dirs()
    _run_cmd(
        [
            "python",
            "scripts/training/sft.py",
            "projects/veridoc/configs/sft_gemma4_e2b_veridoc.yaml",
            "--max_steps=5",
            "--eval_strategy=no",
            "--save_strategy=no",
            "--logging_steps=1",
            "--output_dir=/mnt/halo/checkpoints/smoke-sft",
            "--report_to=none",
        ]
    )
    volume.commit()
    return "smoke_sft OK"


@app.function(
    image=gpu_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    timeout=3 * 3600,
)
def train_sft(
    dataset: str = "/mnt/halo/veridoc_data/parquet/sft_train.parquet",
    num_train_epochs: float = 2.0,
    learning_rate: float = 1e-4,
    max_steps: int = -1,
    output_dir: str = "/mnt/halo/checkpoints/veridoc-gemma4-e2b-sft",
) -> str:
    """Stage 1: Halo VLM SFT (all-linear LoRA on google/gemma-4-E2B-it)."""
    _ensure_dirs()
    cmd = [
        "python",
        "scripts/training/sft.py",
        "projects/veridoc/configs/sft_gemma4_e2b_veridoc.yaml",
        f"--dataset={dataset}",
        f"--num_train_epochs={num_train_epochs}",
        f"--learning_rate={learning_rate}",
        f"--output_dir={output_dir}",
        "--report_to=none",
    ]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    _run_cmd(cmd)
    volume.commit()
    return output_dir


@app.function(
    image=gpu_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    timeout=30 * 60,
)
def merge_adapter(
    base_model: str = "google/gemma-4-E2B-it",
    adapter_dir: str = "/mnt/halo/checkpoints/veridoc-gemma4-e2b-sft",
    merged_dir: str = "/mnt/halo/checkpoints/veridoc-gemma4-e2b-sft-merged",
) -> str:
    """Merge a LoRA adapter into a standalone HF checkpoint for Stage-2 SMPO or Hub export."""
    _ensure_dirs()
    from projects.veridoc.eval_veridoc import load_gemma4_vlm

    model, processor = load_gemma4_vlm(base_model, adapter_dir)
    out = Path(merged_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    processor.save_pretrained(str(out))
    volume.commit()
    print(f"[merge_adapter] Saved merged checkpoint to {merged_dir}", flush=True)
    return merged_dir


@app.function(
    image=gpu_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    timeout=2 * 3600,
)
def mine_smpo(
    model_id: str = "google/gemma-4-E2B-it",
    adapter_path: str = "/mnt/halo/checkpoints/veridoc-gemma4-e2b-sft",
    prompts_dir: str = "/mnt/halo/veridoc_data/smpo_prompts",
    out_dir: str = "/mnt/halo/veridoc_smpo",
    k_samples: int = 4,
    max_prompts: int = 300,
    invariant_negatives: int = 80,
) -> dict:
    """Stage 2a: Sample on-policy extractions & mine deterministic-verifier SMPO preference pairs."""
    _ensure_dirs()
    from projects.veridoc.mine_smpo import mine_smpo_pairs

    stats = mine_smpo_pairs(
        model_id=model_id,
        adapter_path=adapter_path or None,
        prompts_dir=Path(prompts_dir),
        out_dir=Path(out_dir),
        k_samples=k_samples,
        max_prompts=max_prompts,
        invariant_negatives=invariant_negatives,
    )
    volume.commit()
    return stats


@app.function(
    image=gpu_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    timeout=2 * 3600,
)
def train_smpo(
    model_name_or_path: str = "/mnt/halo/checkpoints/veridoc-gemma4-e2b-sft-merged",
    dataset: str = "/mnt/halo/veridoc_smpo/smpo_train.parquet",
    num_train_epochs: float = 3.0,
    learning_rate: float = 3e-5,
    beta: float = 1.0,
    chosen_sft_ratio: float = 0.85,
    output_dir: str = "/mnt/halo/checkpoints/veridoc-gemma4-e2b-smpo",
) -> str:
    """Stage 2b: Verifier-Guided Halo VLM SMPO."""
    _ensure_dirs()
    _run_cmd(
        [
            "python",
            "scripts/training/preference/smpo.py",
            "projects/veridoc/configs/smpo_gemma4_e2b_veridoc.yaml",
            f"--model_name_or_path={model_name_or_path}",
            f"--dataset={dataset}",
            f"--num_train_epochs={num_train_epochs}",
            f"--learning_rate={learning_rate}",
            f"--beta={beta}",
            f"--chosen_sft_ratio={chosen_sft_ratio}",
            f"--output_dir={output_dir}",
            "--report_to=none",
        ]
    )
    volume.commit()
    return output_dir


@app.function(
    image=gpu_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    timeout=2 * 3600,
)
def eval_model(
    tag: str = "base",
    model_id: str = "google/gemma-4-E2B-it",
    adapter: str = "",
    seeds: str = "42,43,44",
    max_samples: int = 0,
    chartqa_n: int = 60,
    temperature: float = 0.2,
) -> dict:
    """Run deterministic 3-seed VeriDoc eval (+ verifier repair + ChartQA non-regression)."""
    _ensure_dirs()
    out_json = Path(f"/mnt/halo/eval_results/{tag}.json")
    cmd = [
        "python",
        "-m",
        "projects.veridoc.eval_veridoc",
        f"--model_id={model_id}",
        "--eval_data=/mnt/halo/veridoc_data/eval_suite",
        f"--seeds={seeds}",
        f"--temperature={temperature}",
        f"--chartqa_n={chartqa_n}",
        f"--out_json={out_json}",
    ]
    if adapter:
        cmd.append(f"--adapter_path={adapter}")
    if max_samples > 0:
        cmd.append(f"--max_samples={max_samples}")
    _run_cmd(cmd)
    volume.commit()
    return json.loads(out_json.read_text(encoding="utf-8"))

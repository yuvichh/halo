"""Modal execution harness for VeriAgent-Gemma4-E2B (ft-gemma + modal partner track).

Mounts this checkout's `halo/`, `scripts/`, `projects/veriagent/`, and `projects/veridoc/`
(for real CORD-v2/invoice adapters) over `/workspace` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
Stores all VeriAgent artifacts cleanly under `/mnt/halo/veriagent/` on Volume v2 `veridoc-halo-runs`.

Pipeline:
  1. modal run projects/veriagent/modal_app.py::build_data
  2. modal run projects/veriagent/modal_app.py::smoke_sft
  3. modal run --detach projects/veriagent/modal_app.py::eval_model --tag base
  4. modal run --detach projects/veriagent/modal_app.py::train_sft
  5. modal run --detach projects/veriagent/modal_app.py::eval_model --tag sft --adapter /mnt/halo/veriagent/checkpoints/veriagent-gemma4-e2b-sft
  6. modal run --detach projects/veriagent/modal_app.py::merge_adapter
  7. modal run --detach projects/veriagent/modal_app.py::mine_smpo
  8. modal run --detach projects/veriagent/modal_app.py::train_smpo
  9. modal run --detach projects/veriagent/modal_app.py::eval_model --tag smpo --model-id /mnt/halo/veriagent/checkpoints/veriagent-gemma4-e2b-sft-merged --adapter /mnt/halo/veriagent/checkpoints/veriagent-gemma4-e2b-smpo
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/workspace")
APP_NAME = "veriagent-gemma4-halo"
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

cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("fonts-dejavu-core")
    .pip_install("datasets>=3.0.0", "pillow>=11.0.0", "pyarrow>=18.0.0")
    .env(COMMON_ENV)
    .add_local_dir(str(REPO_ROOT / "projects" / "veridoc"), "/workspace/projects/veridoc")
    .add_local_dir(str(REPO_ROOT / "projects" / "veriagent"), "/workspace/projects/veriagent")
)

gpu_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(COMMON_ENV)
    .add_local_dir(str(REPO_ROOT / "halo"), "/workspace/halo")
    .add_local_dir(str(REPO_ROOT / "scripts"), "/workspace/scripts")
    .add_local_dir(str(REPO_ROOT / "projects" / "veridoc"), "/workspace/projects/veridoc")
    .add_local_dir(str(REPO_ROOT / "projects" / "veriagent"), "/workspace/projects/veriagent")
)


def _ensure_dirs() -> None:
    for sub in (
        "hf",
        "hf/datasets",
        "tmp",
        "veriagent/data",
        "veriagent/smpo",
        "veriagent/checkpoints",
        "veriagent/eval_results",
    ):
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
    out_dir: str = "/mnt/halo/veriagent/data",
    seed: int = 42,
    code_per_domain: int = 40,
    visual_code_per_domain: int = 50,
    real_cord_train: int = 220,
    real_invoice_train: int = 140,
    replay_docvqa: int = 120,
    replay_aokvqa: int = 120,
    replay_mbpp: int = 120,
    eval_code_per_domain: int = 6,
    eval_visual_code_per_domain: int = 6,
    eval_real_cord: int = 30,
    eval_real_invoice: int = 20,
) -> dict:
    """CPU-only zero-leakage dataset builder."""
    _ensure_dirs()
    from projects.veriagent.build_datasets import build_all_datasets

    summary = build_all_datasets(
        output_dir=Path(out_dir),
        seed=seed,
        code_per_domain=code_per_domain,
        visual_code_per_domain=visual_code_per_domain,
        real_cord_train=real_cord_train,
        real_invoice_train=real_invoice_train,
        replay_docvqa=replay_docvqa,
        replay_aokvqa=replay_aokvqa,
        replay_mbpp=replay_mbpp,
        eval_code_per_domain=eval_code_per_domain,
        eval_visual_code_per_domain=eval_visual_code_per_domain,
        eval_real_cord=eval_real_cord,
        eval_real_invoice=eval_real_invoice,
        skip_hf_datasets=False,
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
    """5-step mixed multimodal + pure-text multi-turn agent SFT smoke test."""
    _ensure_dirs()
    _run_cmd(
        [
            "python",
            "scripts/training/sft.py",
            "projects/veriagent/configs/sft_gemma4_e2b_veriagent.yaml",
            "--max_steps=5",
            "--eval_strategy=no",
            "--save_strategy=no",
            "--logging_steps=1",
            "--output_dir=/mnt/halo/veriagent/checkpoints/smoke-sft",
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
    config_path: str = "projects/veriagent/configs/sft_gemma4_e2b_veriagent.yaml",
    num_train_epochs: float = 2.0,
    learning_rate: float = 1e-4,
    max_steps: int = -1,
    output_dir: str = "/mnt/halo/veriagent/checkpoints/veriagent-gemma4-e2b-sft",
) -> str:
    """Stage 1: Halo VLM SFT (all-linear LoRA r=32, alpha=64 on google/gemma-4-E2B-it)."""
    _ensure_dirs()
    cmd = [
        "python",
        "scripts/training/sft.py",
        config_path,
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
    adapter_dir: str = "/mnt/halo/veriagent/checkpoints/veriagent-gemma4-e2b-sft",
    merged_dir: str = "/mnt/halo/veriagent/checkpoints/veriagent-gemma4-e2b-sft-merged",
) -> str:
    """Merge a LoRA adapter into a standalone HF checkpoint for Stage-2 SMPO or Hub export."""
    _ensure_dirs()
    from projects.veriagent.rollout_eval import load_gemma4_vlm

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
    timeout=3 * 3600,
)
def mine_smpo(
    model_id: str = "google/gemma-4-E2B-it",
    adapter_path: str = "/mnt/halo/veriagent/checkpoints/veriagent-gemma4-e2b-sft",
    rl_tasks: str = "/mnt/halo/veriagent/data/rl_tasks.json",
    out_dir: str = "/mnt/halo/veriagent/smpo",
    k_samples: int = 4,
    batch_size: int = 8,
    temperature: float = 0.70,
    max_tasks: int = 0,
    safety_anchor_cap: int = 40,
) -> dict:
    """Stage 2a: On-policy multi-turn VeriAgentEnv rollouts & verifier-guided SMPO pair mining."""
    _ensure_dirs()
    from projects.veriagent.mine_smpo import mine_smpo_pairs

    stats = mine_smpo_pairs(
        model_id=model_id,
        adapter_path=adapter_path or None,
        rl_tasks_json=Path(rl_tasks),
        out_dir=Path(out_dir),
        k_samples=k_samples,
        batch_size=batch_size,
        temperature=temperature,
        max_tasks=max_tasks,
        safety_anchor_cap=safety_anchor_cap,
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
    config_path: str = "projects/veriagent/configs/smpo_gemma4_e2b_veriagent.yaml",
    model_name_or_path: str = "/mnt/halo/veriagent/checkpoints/veriagent-gemma4-e2b-sft-merged",
    num_train_epochs: float = 3.0,
    learning_rate: float = 3e-5,
    beta: float = 1.0,
    chosen_sft_ratio: float = 0.80,
    output_dir: str = "/mnt/halo/veriagent/checkpoints/veriagent-gemma4-e2b-smpo",
) -> str:
    """Stage 2b: Verifier-Guided Halo VLM SMPO."""
    _ensure_dirs()
    _run_cmd(
        [
            "python",
            "scripts/training/preference/smpo.py",
            config_path,
            f"--model_name_or_path={model_name_or_path}",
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
    batch_size: int = 8,
    max_tasks: int = 0,
    chartqa_n: int = 60,
    mbpp_n: int = 40,
    temperature: float = 0.2,
) -> dict:
    """Run deterministic 3-seed live multi-turn VeriAgent eval (+ ChartQA & MBPP non-regression)."""
    _ensure_dirs()
    out_json = Path(f"/mnt/halo/veriagent/eval_results/{tag}.json")
    traces_json = Path(f"/mnt/halo/veriagent/eval_results/{tag}_traces_seed0.json")
    cmd = [
        "python",
        "-m",
        "projects.veriagent.rollout_eval",
        f"--model_id={model_id}",
        "--eval_tasks=/mnt/halo/veriagent/data/eval_tasks.json",
        f"--seeds={seeds}",
        f"--batch_size={batch_size}",
        f"--temperature={temperature}",
        f"--chartqa_n={chartqa_n}",
        f"--mbpp_n={mbpp_n}",
        f"--out_json={out_json}",
        f"--save_traces_json={traces_json}",
    ]
    if adapter:
        cmd.append(f"--adapter_path={adapter}")
    if max_tasks > 0:
        cmd.append(f"--max_tasks={max_tasks}")
    _run_cmd(cmd)
    volume.commit()
    return json.loads(out_json.read_text(encoding="utf-8"))["summary"]


@app.function(
    image=gpu_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    timeout=30 * 60,
)
def run_live_probe(
    tag: str = "sft_v3",
    base_model: str = "google/gemma-4-E2B-it",
    adapter: str = "/mnt/halo/veriagent/checkpoints/veriagent-gemma4-e2b-sft-v3/checkpoint-730",
    max_new_tokens: int = 1200,
) -> dict:
    """Head-to-head hard OOD live prompt probe: Base Gemma-4-E2B-it vs fine-tuned checkpoint."""
    _ensure_dirs()
    out_json = Path(f"/mnt/halo/veriagent/eval_results/live_probe_{tag}.json")
    cmd = [
        "python",
        "-m",
        "projects.veriagent.live_probe",
        f"--base_model={base_model}",
        f"--adapter_path={adapter}",
        f"--tag={tag}",
        f"--max_new_tokens={max_new_tokens}",
        f"--out_json={out_json}",
    ]
    _run_cmd(cmd)
    volume.commit()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    return {
        "tag": data["tag"],
        "n_probes": data["n_probes"],
        "base_passed": data["base_passed"],
        "ft_passed": data["ft_passed"],
    }


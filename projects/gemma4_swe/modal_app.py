"""Modal execution harness for Gemma4-26B-A4B-SWE (ft-gemma + modal track).

End-to-end 3-stage post-training & evaluation pipeline on Modal Volume v2 `veridoc-halo-runs`:
  - `build_datasets` (CPU): builds Stage-1 SFT, Stage-2 Privileged OPD, Stage-3 RL pool.
  - `eval_vllm` (1x H200, vllm-0.32.0-1.3.0): starts local vLLM with native Gemma-4 tool &
    reasoning parsers, runs Hard OOD Probes (12) + Live OpenCode-Tool Repos (12) + BigCodeBench (80).
  - `smoke_sft` / `smoke_opd` (1x H200, hopper-1.3.0): 5-step smoke verification before full runs.
  - `train_sft` (1x H200, hopper-1.3.0): Stage 1 Multi-Harness Native-Tool + Native-Thinking SFT.
  - `merge_adapter` (1x H200 or CPU-RAM, hopper-1.3.0): merges LoRA into standalone BF16 checkpoint.
  - `train_opd` (1x H200, hopper-1.3.0): Stage 2 Privileged Reverse-KL Self-Distillation (Halo SDPG).
  - `mine_dapo_rollouts` (1x H200, vllm-0.32.0-1.3.0): Stage 3 k=8 on-policy rollouts + isolated
    execution + complexity-aware gated reward -> Halo offline GRPO parquet.
  - `train_dapo` (1x H200, hopper-1.3.0): Stage 3 KL-free Execution-Verified DAPO RL.
  - `serve_opencode` (1x H200 web_server, vllm-0.32.0-1.3.0): Live OpenAI-compatible vLLM endpoint
    with native Gemma-4 tool calling & thinking, ready to plug straight into local OpenCode!
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/workspace")
APP_NAME = "gemma4-26b-swe-halo"
VOLUME_NAME = "veridoc-halo-runs"
BASE_MODEL = "google/gemma-4-26B-A4B-it"
CHAT_TEMPLATE_CONTAINER = "/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

TRAIN_ENV = {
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

# IMPORTANT (human-docs/modal.md): keep the vLLM image's native PYTHONPATH intact
# so Halo's sitecustomize vLLM patches load cleanly, and install modal==<local version>.
VLLM_ENV = {
    "VLLM_SERVER_DEV_MODE": "0",
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TMPDIR": "/mnt/halo/tmp",
    "TOKENIZERS_PARALLELISM": "false",
    "MPLBACKEND": "Agg",
}

cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "datasets>=3.0.0",
        "transformers>=5.0.0",
        "jinja2>=3.1.0",
        "pyarrow>=18.0.0",
        "sentencepiece>=0.2.0",
    )
    .env(TRAIN_ENV)
    .add_local_dir(str(REPO_ROOT / "jinja-templates"), "/workspace/jinja-templates")
    .add_local_dir(str(REPO_ROOT / "projects" / "gemma4_swe"), "/workspace/projects/gemma4_swe")
)

train_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(TRAIN_ENV)
    .add_local_dir(str(REPO_ROOT / "halo"), "/workspace/halo")
    .add_local_dir(str(REPO_ROOT / "scripts"), "/workspace/scripts")
    .add_local_dir(str(REPO_ROOT / "jinja-templates"), "/workspace/jinja-templates")
    .add_local_dir(str(REPO_ROOT / "projects" / "gemma4_swe"), "/workspace/projects/gemma4_swe")
)

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .cmd([])
    .run_commands(
        "ln -sf $(which python3) /usr/local/bin/python && "
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'"
    )
    .pip_install_from_requirements(str(_HERE.parent / "eval-requirements.txt"))
    .env(VLLM_ENV)
    .add_local_dir(str(REPO_ROOT / "jinja-templates"), "/workspace/jinja-templates")
    .add_local_dir(str(REPO_ROOT / "projects" / "gemma4_swe"), "/workspace/projects/gemma4_swe")
)


def _ensure_dirs() -> None:
    for sub in (
        "hf",
        "hf/datasets",
        "tmp",
        "gemma4_swe/data",
        "gemma4_swe/data/sft",
        "gemma4_swe/data/opd",
        "gemma4_swe/data/dapo",
        "gemma4_swe/checkpoints",
        "gemma4_swe/eval_results",
    ):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)


def _run_cmd(cmd: list[str], cwd: str = "/workspace") -> None:
    print("[modal] exec:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=cwd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {proc.returncode}: {' '.join(cmd)}")


def _wait_vllm_ready(port: int = 8000, timeout_s: int = 600, proc: subprocess.Popen | None = None) -> None:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"vLLM server exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    print(f"[modal] vLLM server ready on port {port}!", flush=True)
                    return
        except Exception:
            pass
        time.sleep(3)
    raise TimeoutError(f"vLLM server did not become healthy within {timeout_s}s")


def _start_local_vllm(
    model_path: str,
    adapter_path: str = "",
    adapter_name: str = "swe-adapter",
    max_model_len: int = 32768,
    port: int = 8000,
) -> tuple[subprocess.Popen, str]:
    cmd = [
        "vllm",
        "serve",
        model_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--moe-backend",
        "triton",
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        "0.90",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gemma4",
        "--reasoning-parser",
        "gemma4",
        "--chat-template",
        CHAT_TEMPLATE_CONTAINER,
    ]
    served_model = model_path
    if adapter_path:
        cmd.extend(
            [
                "--enable-lora",
                "--max-lora-rank",
                "64",
                "--lora-modules",
                f"{adapter_name}={adapter_path}",
            ]
        )
        served_model = adapter_name
    print("[modal] launching vLLM:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd="/workspace")
    _wait_vllm_ready(port=port, proc=proc)
    return proc, served_model


@app.function(
    image=cpu_image,
    cpu=4.0,
    memory=16384,
    volumes={"/mnt/halo": volume},
    timeout=45 * 60,
)
def build_datasets(
    out_dir: str = "/mnt/halo/gemma4_swe/data",
    seed: int = 42,
    sft_opencode: int = 380,
    sft_claudecode: int = 220,
    sft_openhands: int = 180,
    sft_sweagent: int = 120,
    sft_codeforces: int = 600,
    opd_swe_total: int = 640,
    opd_codeforces: int = 440,
    rl_prime: int = 180,
    rl_kodcode: int = 180,
) -> dict:
    """CPU-only zero-leakage 3-stage dataset builder."""
    _ensure_dirs()
    from projects.gemma4_swe.data_pipeline import build_all_datasets

    summary = build_all_datasets(
        out_dir=Path(out_dir),
        template_path=Path(CHAT_TEMPLATE_CONTAINER),
        seed=seed,
        sft_opencode=sft_opencode,
        sft_claudecode=sft_claudecode,
        sft_openhands=sft_openhands,
        sft_sweagent=sft_sweagent,
        sft_codeforces=sft_codeforces,
        opd_swe_total=opd_swe_total,
        opd_codeforces=opd_codeforces,
        rl_prime=rl_prime,
        rl_kodcode=rl_kodcode,
    )
    volume.commit()
    return summary


@app.function(
    image=cpu_image,
    cpu=4.0,
    memory=8192,
    volumes={"/mnt/halo": volume},
    timeout=15 * 60,
)
def build_rl_pool(
    out_path: str = "/mnt/halo/gemma4_swe/data/rl_problems.json",
    prime_target: int = 200,
    kodcode_target: int = 200,
    seed: int = 42,
) -> dict:
    """Fast CPU-only builder for Stage-3 verifiable RL problem pool."""
    _ensure_dirs()
    from projects.gemma4_swe.data_pipeline import _build_rl_problem_pool

    pool = _build_rl_problem_pool(prime_target=prime_target, kodcode_target=kodcode_target, seed=seed)
    Path(out_path).write_text(json.dumps(pool, indent=2), encoding="utf-8")
    volume.commit()
    return {"total": len(pool), "out_path": out_path}


@app.function(
    image=vllm_image,
    gpu="H200",
    cpu=8.0,
    memory=49152,
    volumes={"/mnt/halo": volume},
    timeout=90 * 60,
)
def eval_vllm(
    tag: str = "base_26b",
    model_path: str = BASE_MODEL,
    adapter_path: str = "",
    bcb_tasks: int = 80,
) -> dict:
    """Boot local vLLM with native Gemma-4 tool & reasoning parsers and run full 3-suite eval."""
    _ensure_dirs()
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    proc, served_model = _start_local_vllm(
        model_path=model_path,
        adapter_path=adapter_path,
        adapter_name=f"eval-{tag}",
    )
    try:
        from projects.gemma4_swe.eval_suite import run_full_eval

        out_json = Path(f"/mnt/halo/gemma4_swe/eval_results/{tag}.json")
        report = run_full_eval(
            base_url="http://127.0.0.1:8000/v1",
            model=served_model,
            tag=tag,
            out_json=out_json,
            bcb_tasks=bcb_tasks,
        )
        volume.commit()
        return {
            "tag": tag,
            "macro_avg": report["macro_avg"],
            "hard_ood_probes": f"{report['hard_ood_probes']['passed']}/{report['hard_ood_probes']['total']}",
            "live_tool_repos": f"{report['live_tool_repos']['solved']}/{report['live_tool_repos']['total']}",
            "bigcodebench": f"{report['bigcodebench']['passed']}/{report['bigcodebench']['total']}",
            "elapsed_total_s": report["elapsed_total_s"],
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()


@app.function(
    image=train_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=30 * 60,
)
def smoke_sft() -> None:
    """5-step Stage-1 SFT smoke check on 1x H200 (verifies memory, tool masking, finite loss)."""
    _ensure_dirs()
    _run_cmd(
        [
            "python3",
            "scripts/training/sft.py",
            "projects/gemma4_swe/configs/stage1_sft_gemma4_26b_a4b.yaml",
            "--max_steps=5",
            "--gradient_accumulation_steps=2",
            "--eval_strategy=no",
            "--save_strategy=no",
            "--logging_steps=1",
            "--output_dir=/mnt/halo/gemma4_swe/checkpoints/smoke-sft",
        ]
    )


@app.function(
    image=train_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=30 * 60,
)
def smoke_opd(model_path: str = BASE_MODEL) -> None:
    """5-step Stage-2 Privileged OPD smoke check on 1x H200 (verifies aligned student/teacher reverse-KL)."""
    _ensure_dirs()
    _run_cmd(
        [
            "python3",
            "scripts/training/distillation/self_distill.py",
            "projects/gemma4_swe/configs/stage2_opd_gemma4_26b_a4b.yaml",
            f"--model_name_or_path={model_path}",
            "--max_steps=5",
            "--gradient_accumulation_steps=2",
            "--sdpg_beta_warmup_steps=1",
            "--sdpg_beta_decay_steps=0",
            "--eval_strategy=no",
            "--save_strategy=no",
            "--logging_steps=1",
            "--output_dir=/mnt/halo/gemma4_swe/checkpoints/smoke-opd",
        ]
    )


@app.function(
    image=train_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=4 * 3600,
)
def train_sft(
    max_steps: int = -1,
    num_train_epochs: float = 2.0,
    learning_rate: float = 8.0e-5,
) -> None:
    """Stage 1: Multi-Harness Execution-Grounded Native-Tool + Native-Thinking SFT on 1x H200."""
    _ensure_dirs()
    cmd = [
        "python3",
        "scripts/training/sft.py",
        "projects/gemma4_swe/configs/stage1_sft_gemma4_26b_a4b.yaml",
        f"--num_train_epochs={num_train_epochs}",
        f"--learning_rate={learning_rate}",
    ]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    _run_cmd(cmd)
    volume.commit()


@app.function(
    image=train_image,
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=45 * 60,
)
def merge_adapter(
    adapter_dir: str = "/mnt/halo/gemma4_swe/checkpoints/stage1-sft",
    output_dir: str = "/mnt/halo/gemma4_swe/checkpoints/stage1-sft-merged",
) -> str:
    """Merge LoRA adapter into standalone BF16 checkpoint via Halo merge_peft_adapters.py --streaming."""
    _ensure_dirs()
    _run_cmd(
        [
            "python3",
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            adapter_dir,
            "--output_dir",
            output_dir,
            "--streaming",
            "--dtype",
            "bfloat16",
        ]
    )
    volume.commit()
    return output_dir


@app.function(
    image=train_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=4 * 3600,
)
def train_opd(
    model_path: str = "/mnt/halo/gemma4_swe/checkpoints/stage1-sft-merged",
    num_train_epochs: float = 1.0,
    learning_rate: float = 4.0e-5,
    max_steps: int = -1,
) -> None:
    """Stage 2: Capability-Aware Privileged Reverse-KL Self-Distillation (Halo SDPG)."""
    _ensure_dirs()
    cmd = [
        "python3",
        "scripts/training/distillation/self_distill.py",
        "projects/gemma4_swe/configs/stage2_opd_gemma4_26b_a4b.yaml",
        f"--model_name_or_path={model_path}",
        f"--num_train_epochs={num_train_epochs}",
        f"--learning_rate={learning_rate}",
    ]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    _run_cmd(cmd)
    volume.commit()


@app.function(
    image=vllm_image,
    gpu="H200",
    cpu=8.0,
    memory=49152,
    volumes={"/mnt/halo": volume},
    timeout=3 * 3600,
)
def mine_dapo_rollouts(
    model_path: str = "/mnt/halo/gemma4_swe/checkpoints/stage2-opd-merged",
    adapter_path: str = "",
    max_problems: int = 240,
    num_generations: int = 8,
) -> dict:
    """Stage 3a: Generate k=8 on-policy vLLM rollouts + isolated unit-test & complexity-aware reward."""
    _ensure_dirs()
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    proc, served_model = _start_local_vllm(
        model_path=model_path,
        adapter_path=adapter_path,
        adapter_name="opd-miner",
    )
    try:
        from projects.gemma4_swe.dapo_miner import mine_dapo_dataset

        summary = mine_dapo_dataset(
            base_url="http://127.0.0.1:8000/v1",
            model=served_model,
            problems_path=Path("/mnt/halo/gemma4_swe/data/rl_problems.json"),
            out_dir=Path("/mnt/halo/gemma4_swe/data/dapo"),
            max_problems=max_problems,
            num_generations=num_generations,
        )
        volume.commit()
        return summary
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()


@app.function(
    image=train_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=3 * 3600,
)
def train_dapo(
    model_path: str = "/mnt/halo/gemma4_swe/checkpoints/stage2-opd-merged",
    num_train_epochs: float = 2.0,
    learning_rate: float = 2.0e-5,
) -> None:
    """Stage 3b: KL-free Execution-Verified Complexity-Aware DAPO via Halo offline.py."""
    _ensure_dirs()
    _run_cmd(
        [
            "python3",
            "scripts/training/grpo/offline.py",
            "projects/gemma4_swe/configs/stage3_dapo_gemma4_26b_a4b.yaml",
            f"--model_name_or_path={model_path}",
            f"--num_train_epochs={num_train_epochs}",
            f"--learning_rate={learning_rate}",
        ]
    )
    volume.commit()


@app.function(
    image=cpu_image,
    cpu=4.0,
    memory=16384,
    volumes={"/mnt/halo": volume},
    timeout=30 * 60,
)
def prep_v2_data(
    out_dir: str = "/mnt/halo/gemma4_swe/data_v2",
    seed: int = 42,
) -> dict:
    """v2 Step 1 (CPU): Build concise Open-SWE-Traces (<=1800 chars/turn) + 3 disjoint verifiable pools."""
    _ensure_dirs()
    from projects.gemma4_swe.data_pipeline_v2 import build_v2_swe_and_pools

    summary = build_v2_swe_and_pools(
        out_dir=Path(out_dir),
        template_path=Path(CHAT_TEMPLATE_CONTAINER),
        seed=seed,
    )
    volume.commit()
    return summary


@app.function(
    image=vllm_image,
    gpu="H200",
    cpu=8.0,
    memory=49152,
    volumes={"/mnt/halo": volume},
    timeout=60 * 60,
)
def harvest_v2_data(
    model_path: str = BASE_MODEL,
    data_v2_dir: str = "/mnt/halo/gemma4_swe/data_v2",
    workers: int = 16,
    seed: int = 42,
) -> dict:
    """v2 Step 2 (H200 vLLM): On-policy execution-verified effort-distilled concise rollout harvest."""
    _ensure_dirs()
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    proc, served_model = _start_local_vllm(model_path=model_path)
    try:
        from projects.gemma4_swe.data_pipeline_v2 import harvest_and_assemble_v2

        summary = harvest_and_assemble_v2(
            base_url="http://127.0.0.1:8000/v1",
            model=served_model,
            data_v2_dir=Path(data_v2_dir),
            template_path=Path(CHAT_TEMPLATE_CONTAINER),
            workers=workers,
            seed=seed,
        )
        volume.commit()
        return summary
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()


@app.function(
    image=train_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=4 * 3600,
)
def train_sft_v2(
    num_train_epochs: float = 2.0,
    learning_rate: float = 5.0e-5,
) -> None:
    """Stage 1 v2: Thought-Calibrated Multi-Harness + On-Policy STaR SFT on 1x H200."""
    _ensure_dirs()
    _run_cmd(
        [
            "python3",
            "scripts/training/sft.py",
            "projects/gemma4_swe/configs/stage1_v2_sft_gemma4_26b_a4b.yaml",
            f"--num_train_epochs={num_train_epochs}",
            f"--learning_rate={learning_rate}",
        ]
    )
    volume.commit()


@app.function(
    image=train_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=4 * 3600,
)
def train_opd_v2(
    model_path: str = "/mnt/halo/gemma4_swe/checkpoints/stage1-v2-sft-merged",
    num_train_epochs: float = 1.0,
    learning_rate: float = 3.0e-5,
) -> None:
    """Stage 2 v2: Concise Privileged Reverse-KL Self-Distillation (Halo SDPG) on 1x H200."""
    _ensure_dirs()
    _run_cmd(
        [
            "python3",
            "scripts/training/distillation/self_distill.py",
            "projects/gemma4_swe/configs/stage2_v2_opd_gemma4_26b_a4b.yaml",
            f"--model_name_or_path={model_path}",
            f"--num_train_epochs={num_train_epochs}",
            f"--learning_rate={learning_rate}",
        ]
    )
    volume.commit()


@app.function(
    image=vllm_image,
    gpu="H200",
    cpu=8.0,
    memory=49152,
    volumes={"/mnt/halo": volume},
    timeout=3 * 3600,
)
def mine_dapo_v2(
    model_path: str = "/mnt/halo/gemma4_swe/checkpoints/stage2-v2-opd-merged",
    max_problems: int = 300,
    num_generations: int = 8,
) -> dict:
    """Stage 3a v2: Mine k=8 on-policy rollouts with explicit -0.25 anti-overthinking penalty."""
    _ensure_dirs()
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    proc, served_model = _start_local_vllm(model_path=model_path)
    try:
        from projects.gemma4_swe.dapo_miner import mine_dapo_dataset

        summary = mine_dapo_dataset(
            base_url="http://127.0.0.1:8000/v1",
            model=served_model,
            problems_path=Path("/mnt/halo/gemma4_swe/data_v2/dapo_rl_problems.json"),
            out_dir=Path("/mnt/halo/gemma4_swe/data_v2/dapo"),
            max_problems=max_problems,
            num_generations=num_generations,
        )
        volume.commit()
        return summary
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()


@app.function(
    image=train_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=3 * 3600,
)
def train_dapo_v2(
    model_path: str = "/mnt/halo/gemma4_swe/checkpoints/stage2-v2-opd-merged",
    num_train_epochs: float = 2.0,
    learning_rate: float = 2.0e-5,
) -> None:
    """Stage 3b v2: Anti-Overthinking Execution-Verified KL-Free DAPO via Halo offline.py."""
    _ensure_dirs()
    _run_cmd(
        [
            "python3",
            "scripts/training/grpo/offline.py",
            "projects/gemma4_swe/configs/stage3_v2_dapo_gemma4_26b_a4b.yaml",
            f"--model_name_or_path={model_path}",
            f"--num_train_epochs={num_train_epochs}",
            f"--learning_rate={learning_rate}",
        ]
    )
    volume.commit()


@app.function(
    image=cpu_image,
    cpu=4.0,
    memory=16384,
    volumes={"/mnt/halo": volume},
    timeout=45 * 60,
)
def build_v3_data(
    out_dir: str = "/mnt/halo/gemma4_swe/data_v3",
    v2_dir: str = "/mnt/halo/gemma4_swe/data_v2",
    seed: int = 137,
) -> dict:
    """v3 CPU builder: Long-context (24K) multi-language agent-first SFT + OPD datasets."""
    _ensure_dirs()
    from projects.gemma4_swe.data_pipeline_v3 import build_v3_datasets

    summary = build_v3_datasets(
        out_dir=Path(out_dir),
        v2_dir=Path(v2_dir),
        template_path=Path(CHAT_TEMPLATE_CONTAINER),
        seed=seed,
    )
    volume.commit()
    return summary


@app.function(
    image=train_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=30 * 60,
)
def smoke_sft_v3() -> None:
    """3-step Stage-1 v3 24K long-context SFT smoke check on 1x H200 (verifies HBM & FlexAttention)."""
    _ensure_dirs()
    _run_cmd(
        [
            "python3",
            "scripts/training/sft.py",
            "projects/gemma4_swe/configs/stage1_v3_longctx_sft_gemma4_26b_a4b.yaml",
            "--max_steps=3",
            "--gradient_accumulation_steps=2",
            "--eval_strategy=no",
            "--save_strategy=no",
            "--logging_steps=1",
            "--output_dir=/mnt/halo/gemma4_swe/checkpoints/smoke-sft-v3",
        ]
    )


@app.function(
    image=train_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=6 * 3600,
)
def train_sft_v3(
    num_train_epochs: float = 2.0,
    learning_rate: float = 4.0e-5,
) -> None:
    """Stage 1 v3: Long-Context (24K) Real-OpenCode Multi-Language Agent SFT on 1x H200."""
    _ensure_dirs()
    _run_cmd(
        [
            "python3",
            "scripts/training/sft.py",
            "projects/gemma4_swe/configs/stage1_v3_longctx_sft_gemma4_26b_a4b.yaml",
            f"--num_train_epochs={num_train_epochs}",
            f"--learning_rate={learning_rate}",
        ]
    )
    volume.commit()


@app.function(
    image=train_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=6 * 3600,
)
def train_opd_v3(
    model_path: str = "/mnt/halo/gemma4_swe/checkpoints/stage1-v3-longctx-sft-merged",
    num_train_epochs: float = 1.0,
    learning_rate: float = 2.5e-5,
) -> None:
    """Stage 2 v3: Long-Context (24K) Privileged Reverse-KL Self-Distillation (Halo SDPG) on 1x H200."""
    _ensure_dirs()
    _run_cmd(
        [
            "python3",
            "scripts/training/distillation/self_distill.py",
            "projects/gemma4_swe/configs/stage2_v3_longctx_opd_gemma4_26b_a4b.yaml",
            f"--model_name_or_path={model_path}",
            f"--num_train_epochs={num_train_epochs}",
            f"--learning_rate={learning_rate}",
        ]
    )
    volume.commit()


@app.function(
    image=vllm_image,
    gpu="H200",
    cpu=8.0,
    memory=49152,
    volumes={"/mnt/halo": volume},
    timeout=60 * 60,
)
def eval_opencode_real(
    tag: str = "base_26b",
    model_path: str = BASE_MODEL,
    adapter_path: str = "",
    gsm8k_n: int = 40,
    max_model_len: int = 65536,
) -> dict:
    """Run Real-World OpenCode Long-Context (18K-24K) Action + Live Repos + General No-Regression Eval."""
    _ensure_dirs()
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    proc, served_model = _start_local_vllm(
        model_path=model_path,
        adapter_path=adapter_path,
        adapter_name=f"eval-oc-{tag}",
        max_model_len=max_model_len,
    )
    try:
        from projects.gemma4_swe.eval_opencode_real import run_opencode_real_eval

        out_json = Path(f"/mnt/halo/gemma4_swe/eval_results/opencode_real_{tag}.json")
        report = run_opencode_real_eval(
            base_url="http://127.0.0.1:8000/v1",
            model=served_model,
            tag=tag,
            out_json=out_json,
            gsm8k_n=gsm8k_n,
        )
        volume.commit()
        return {
            "tag": tag,
            "opencode_real_macro_avg": report["opencode_real_macro_avg"],
            "action": f"{report['opencode_longctx_action']['passed']}/{report['opencode_longctx_action']['total']} (fake={report['opencode_longctx_action']['fake_narration_rate']})",
            "longctx_repos": f"{report['longctx_live_repos']['solved']}/{report['longctx_live_repos']['total']}",
            "gsm8k": f"{report['general_no_regression']['gsm8k_passed']}/{report['general_no_regression']['gsm8k_total']}",
            "ifeval": f"{report['general_no_regression']['ifeval_passed']}/{report['general_no_regression']['ifeval_total']}",
            "elapsed_total_s": report["elapsed_total_s"],
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()


@app.function(
    image=vllm_image,
    gpu="H200",
    cpu=8.0,
    memory=49152,
    volumes={"/mnt/halo": volume},
    timeout=60 * 60,
)
def harvest_v4_data(
    model_path: str = BASE_MODEL,
    out_dir: str = "/mnt/halo/gemma4_swe/data_v4",
    v2_dir: str = "/mnt/halo/gemma4_swe/data_v2",
    repo_candidates: int = 340,
    turn1_target: int = 120,
    workers: int = 16,
    seed: int = 404,
) -> dict:
    """v4 H200 vLLM harvester: 100% On-Policy Gemma-4 multi-turn long-context OpenCode + Turn-1 grounding."""
    _ensure_dirs()
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    proc, served_model = _start_local_vllm(model_path=model_path, max_model_len=65536)
    try:
        from projects.gemma4_swe.data_pipeline_v4 import harvest_and_build_v4

        summary = harvest_and_build_v4(
            base_url="http://127.0.0.1:8000/v1",
            model=served_model,
            out_dir=Path(out_dir),
            v2_dir=Path(v2_dir),
            template_path=Path(CHAT_TEMPLATE_CONTAINER),
            repo_candidates=repo_candidates,
            turn1_target=turn1_target,
            workers=workers,
            seed=seed,
        )
        volume.commit()
        return summary
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()


@app.function(
    image=train_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=4 * 3600,
)
def train_sft_v4(
    num_train_epochs: float = 2.0,
    learning_rate: float = 4.0e-5,
) -> None:
    """Stage 1 v4: 100% On-Policy Long-Context OpenCode + Concise Coding SFT on 1x H200."""
    _ensure_dirs()
    _run_cmd(
        [
            "python3",
            "scripts/training/sft.py",
            "projects/gemma4_swe/configs/stage1_v4_onpolicy_sft_gemma4_26b_a4b.yaml",
            f"--num_train_epochs={num_train_epochs}",
            f"--learning_rate={learning_rate}",
        ]
    )
    volume.commit()


@app.function(
    image=train_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=4 * 3600,
)
def train_opd_v4(
    model_path: str = "/mnt/halo/gemma4_swe/checkpoints/stage1-v4-onpolicy-sft-merged",
    num_train_epochs: float = 1.0,
    learning_rate: float = 2.5e-5,
) -> None:
    """Stage 2 v4: 100% On-Policy Privileged Reverse-KL Self-Distillation (Halo SDPG) on 1x H200."""
    _ensure_dirs()
    _run_cmd(
        [
            "python3",
            "scripts/training/distillation/self_distill.py",
            "projects/gemma4_swe/configs/stage2_v4_onpolicy_opd_gemma4_26b_a4b.yaml",
            f"--model_name_or_path={model_path}",
            f"--num_train_epochs={num_train_epochs}",
            f"--learning_rate={learning_rate}",
        ]
    )
    volume.commit()


@app.function(
    image=cpu_image,
    cpu=4.0,
    memory=16384,
    volumes={"/mnt/halo": volume},
    timeout=30 * 60,
)
def build_v5_data(
    out_dir: str = "/mnt/halo/gemma4_swe/data_v5",
    v2_dir: str = "/mnt/halo/gemma4_swe/data_v2",
    v4_dir: str = "/mnt/halo/gemma4_swe/data_v4",
    seed: int = 505,
) -> dict:
    """v5 CPU builder: Zero-no_rc 100% On-Policy Long-Context OpenCode + Concise Coding SFT & OPD datasets."""
    _ensure_dirs()
    from projects.gemma4_swe.data_pipeline_v5 import build_v5_from_v4_and_v2

    summary = build_v5_from_v4_and_v2(
        out_dir=Path(out_dir),
        v2_dir=Path(v2_dir),
        v4_dir=Path(v4_dir),
        template_path=Path(CHAT_TEMPLATE_CONTAINER),
        seed=seed,
    )
    volume.commit()
    return summary


@app.function(
    image=train_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=4 * 3600,
)
def train_sft_v5(
    num_train_epochs: float = 2.0,
    learning_rate: float = 3.5e-5,
) -> None:
    """Stage 1 v5: Zero-no_rc 100% On-Policy Long-Context OpenCode + Concise Coding SFT (LoRA r=32) on 1x H200."""
    _ensure_dirs()
    _run_cmd(
        [
            "python3",
            "scripts/training/sft.py",
            "projects/gemma4_swe/configs/stage1_v5_zero_norc_sft_gemma4_26b_a4b.yaml",
            f"--num_train_epochs={num_train_epochs}",
            f"--learning_rate={learning_rate}",
        ]
    )
    volume.commit()


@app.function(
    image=train_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=4 * 3600,
)
def train_opd_v5(
    model_path: str = "/mnt/halo/gemma4_swe/checkpoints/stage1-v5-zero-norc-sft-merged",
    num_train_epochs: float = 1.0,
    learning_rate: float = 2.5e-5,
) -> None:
    """Stage 2 v5: Zero-no_rc 100% On-Policy Privileged Reverse-KL OPD (LoRA r=32) on 1x H200."""
    _ensure_dirs()
    _run_cmd(
        [
            "python3",
            "scripts/training/distillation/self_distill.py",
            "projects/gemma4_swe/configs/stage2_v5_zero_norc_opd_gemma4_26b_a4b.yaml",
            f"--model_name_or_path={model_path}",
            f"--num_train_epochs={num_train_epochs}",
            f"--learning_rate={learning_rate}",
        ]
    )
    volume.commit()


@app.function(
    image=cpu_image,
    cpu=4.0,
    memory=16384,
    volumes={"/mnt/halo": volume},
    timeout=30 * 60,
)
def build_v6_data(
    out_dir: str = "/mnt/halo/gemma4_swe/data_v6",
    v2_dir: str = "/mnt/halo/gemma4_swe/data_v2",
    v4_dir: str = "/mnt/halo/gemma4_swe/data_v4",
    seed: int = 606,
) -> dict:
    """v6 CPU builder: Effort-calibrated zero-no_rc 100% on-policy SFT & OPD datasets."""
    _ensure_dirs()
    from projects.gemma4_swe.data_pipeline_v6 import build_v6_from_v4_and_v2

    summary = build_v6_from_v4_and_v2(
        out_dir=Path(out_dir),
        v2_dir=Path(v2_dir),
        v4_dir=Path(v4_dir),
        template_path=Path(CHAT_TEMPLATE_CONTAINER),
        seed=seed,
    )
    volume.commit()
    return summary


@app.function(
    image=train_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=4 * 3600,
)
def train_sft_v6(
    num_train_epochs: float = 2.0,
    learning_rate: float = 5.0e-5,
) -> None:
    """Stage 1 v6: Effort-calibrated zero-no_rc 100% on-policy SFT (LoRA r=64) on 1x H200."""
    _ensure_dirs()
    _run_cmd(
        [
            "python3",
            "scripts/training/sft.py",
            "projects/gemma4_swe/configs/stage1_v6_effort_cal_sft_gemma4_26b_a4b.yaml",
            f"--num_train_epochs={num_train_epochs}",
            f"--learning_rate={learning_rate}",
        ]
    )
    volume.commit()


@app.function(
    image=train_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=4 * 3600,
)
def train_opd_v6(
    model_path: str = "/mnt/halo/gemma4_swe/checkpoints/stage1-v6-effort-cal-sft-merged",
    num_train_epochs: float = 1.0,
    learning_rate: float = 3.0e-5,
) -> None:
    """Stage 2 v6: Effort-calibrated zero-no_rc 100% on-policy Privileged Reverse-KL OPD (LoRA r=64) on 1x H200."""
    _ensure_dirs()
    _run_cmd(
        [
            "python3",
            "scripts/training/distillation/self_distill.py",
            "projects/gemma4_swe/configs/stage2_v6_effort_cal_opd_gemma4_26b_a4b.yaml",
            f"--model_name_or_path={model_path}",
            f"--num_train_epochs={num_train_epochs}",
            f"--learning_rate={learning_rate}",
        ]
    )
    volume.commit()


@app.function(
    image=vllm_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=3 * 3600,
)
def eval_comp_3seed(
    tag: str,
    model_path: str = BASE_MODEL,
    seeds: str = "42,100,2026",
    temperature: float = 0.2,
    bcb_tasks: int = 80,
    gsm8k_n: int = 40,
    bcb_skip: int = 0,
    gsm8k_start: int = 0,
) -> dict:
    """Run the exact reproducible 3-seed competition eval command on 1x H200."""
    _ensure_dirs()
    out_json = f"/mnt/halo/gemma4_swe/results/comp_3seed_{tag}.json"
    _run_cmd(
        [
            "python3",
            "projects/gemma4_swe/run_competition_eval.py",
            "--model",
            model_path,
            "--tag",
            tag,
            "--seeds",
            seeds,
            "--temperature",
            str(temperature),
            "--bcb-tasks",
            str(bcb_tasks),
            "--gsm8k-n",
            str(gsm8k_n),
            "--bcb-skip",
            str(bcb_skip),
            "--gsm8k-start",
            str(gsm8k_start),
            "--out",
            out_json,
        ]
    )
    volume.commit()
    return json.loads(Path(out_json).read_text(encoding="utf-8"))


# Live OpenCode-ready OpenAI-compatible vLLM server (scales to zero when idle!)
SERVE_MODEL_PATH = os.environ.get("GEMMA4_SWE_SERVE_MODEL", BASE_MODEL)
SERVE_ADAPTER_PATH = os.environ.get("GEMMA4_SWE_SERVE_ADAPTER", "")
SERVE_MODEL_ALIAS = os.environ.get("GEMMA4_SWE_SERVE_ALIAS", "gemma4-26b-swe")


@app.function(
    image=vllm_image,
    gpu="H200",
    cpu=8.0,
    memory=49152,
    volumes={"/mnt/halo": volume},
    scaledown_window=10 * 60,
    timeout=30 * 60,
)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=8000, startup_timeout=420)
def serve_opencode():
    """OpenAI-compatible vLLM endpoint with native Gemma-4 tool calling & thinking for OpenCode (256K context)."""
    _ensure_dirs()
    # Auto-detect best available final checkpoint on the volume if not explicitly overridden
    model_path = SERVE_MODEL_PATH
    adapter_path = SERVE_ADAPTER_PATH
    if not adapter_path and model_path == BASE_MODEL:
        candidates = [
            ("/mnt/halo/gemma4_swe/checkpoints/stage2-v2-opd-merged", ""),
            ("/mnt/halo/gemma4_swe/checkpoints/stage2-v6-effort-cal-opd-merged", ""),
            ("/mnt/halo/gemma4_swe/checkpoints/stage1-v6-effort-cal-sft-merged", ""),
            ("/mnt/halo/gemma4_swe/checkpoints/stage2-v5-zero-norc-opd-merged", ""),
            ("/mnt/halo/gemma4_swe/checkpoints/stage1-v5-zero-norc-sft-merged", ""),
            ("/mnt/halo/gemma4_swe/checkpoints/stage2-v4-onpolicy-opd-merged", ""),
            ("/mnt/halo/gemma4_swe/checkpoints/stage1-v4-onpolicy-sft-merged", ""),
            ("/mnt/halo/gemma4_swe/checkpoints/stage3-v3-dapo-merged", ""),
            ("/mnt/halo/gemma4_swe/checkpoints/stage2-v3-longctx-opd-merged", ""),
            ("/mnt/halo/gemma4_swe/checkpoints/stage1-v3-longctx-sft-merged", ""),
            ("/mnt/halo/gemma4_swe/checkpoints/stage1-v2-sft-merged", ""),
            ("/mnt/halo/gemma4_swe/checkpoints/stage2-opd-merged", ""),
            ("/mnt/halo/gemma4_swe/checkpoints/stage1-sft-merged", ""),
        ]
        for mp, ap in candidates:
            if Path(mp).exists() and (not ap or Path(ap).exists()):
                model_path, adapter_path = mp, ap
                break

    cmd = [
        "vllm",
        "serve",
        model_path,
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--served-model-name",
        SERVE_MODEL_ALIAS,
        "--moe-backend",
        "triton",
        "--max-model-len",
        "262144",
        "--gpu-memory-utilization",
        "0.90",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gemma4",
        "--reasoning-parser",
        "gemma4",
        "--chat-template",
        "/workspace/projects/gemma4_swe/gemma4-opencode-serve.jinja",
    ]
    if adapter_path:
        cmd.extend(
            [
                "--enable-lora",
                "--max-lora-rank",
                "64",
                "--lora-modules",
                f"{SERVE_MODEL_ALIAS}-lora={adapter_path}",
            ]
        )
    print("[serve_opencode] starting:", " ".join(cmd), flush=True)
    subprocess.Popen(cmd, cwd="/workspace")


@app.function(
    image=vllm_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=90 * 60,
)
def eval_frontier_v7(
    tag: str,
    model_path: str = BASE_MODEL,
    adapter_path: str = "",
    max_prs: int = 100,
    temperature: float = 0.0,
    seed: int = 42,
    run_qodo: bool = True,
    run_repos: bool = True,
) -> dict:
    """Run Frontier v7 real-world eval: Qodo/PR-Review-Bench (100 PRs, 580 issues) + 10 fresh multi-lang repos."""
    _ensure_dirs()
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    # Use fixed gemma4-opencode-serve.jinja and 65536 context so all 100 Qodo PR diffs fit cleanly!
    cmd = [
        "vllm",
        "serve",
        model_path,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--moe-backend",
        "triton",
        "--max-model-len",
        "65536",
        "--gpu-memory-utilization",
        "0.90",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gemma4",
        "--reasoning-parser",
        "gemma4",
        "--chat-template",
        "/workspace/projects/gemma4_swe/gemma4-opencode-serve.jinja",
    ]
    served_model = model_path
    if adapter_path:
        cmd.extend(["--enable-lora", "--max-lora-rank", "64", "--lora-modules", f"eval-{tag}={adapter_path}"])
        served_model = f"eval-{tag}"
    print("[eval_frontier_v7] launching vLLM:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd="/workspace")
    _wait_vllm_ready(port=8000, proc=proc)

    try:
        from projects.gemma4_swe.eval_frontier_v7 import (
            run_fresh_multilang_repos_eval,
            run_qodo_pr_review_eval,
        )

        report: dict = {
            "tag": tag,
            "model_path": model_path,
            "adapter_path": adapter_path,
            "temperature": temperature,
            "seed": seed,
        }
        if run_qodo:
            cache_path = Path("/mnt/halo/gemma4_swe/eval_cache/qodo_pr_review_bench.json")
            report["qodo_pr_review"] = run_qodo_pr_review_eval(
                base_url="http://127.0.0.1:8000/v1",
                model=served_model,
                cache_path=cache_path,
                max_prs=max_prs,
                workers=24,
                temperature=temperature,
                max_tokens=6144,
                seed=seed,
            )
            det = report["qodo_pr_review"]["deterministic"]
            print(
                f"[eval_frontier_v7:{tag}] Qodo Det -> F1={det['micro_f1']:.4f} "
                f"P={det['micro_precision']:.4f} R={det['micro_recall']:.4f} "
                f"(func_R={det['func_bug_recall']:.4f}, rule_R={det['rule_viol_recall']:.4f}) "
                f"parse={report['qodo_pr_review']['parse_rate']:.3f} trunc={report['qodo_pr_review']['truncation_rate']:.3f}",
                flush=True,
            )

        if run_repos:
            report["fresh_multilang_repos"] = run_fresh_multilang_repos_eval(
                base_url="http://127.0.0.1:8000/v1",
                model=served_model,
                max_turns=16,
                workers=4,
                temperature=temperature,
                seed=seed,
            )
            fr = report["fresh_multilang_repos"]
            print(
                f"[eval_frontier_v7:{tag}] Fresh MultiLang Repos -> {fr['solved']}/{fr['total']} "
                f"({fr['pass_rate']:.1%}), premature_yields={fr['premature_yields']}, "
                f"by_cat={fr['by_category']}",
                flush=True,
            )

        out_dir = Path("/mnt/halo/gemma4_swe/eval_results_v7")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"frontier_v7_{tag}.json"
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        volume.commit()

        summary: dict = {"tag": tag, "out_path": str(out_path)}
        if run_qodo:
            summary["qodo_det"] = {
                k: report["qodo_pr_review"]["deterministic"][k]
                for k in ("micro_f1", "micro_precision", "micro_recall", "macro_f1", "func_bug_recall", "rule_viol_recall", "tp", "fp", "fn")
            }
            summary["qodo_meta"] = {
                k: report["qodo_pr_review"][k]
                for k in ("parse_rate", "truncation_rate", "avg_preds_per_pr", "avg_completion_tokens", "elapsed_s")
            }
        if run_repos:
            summary["fresh_repos"] = {
                k: report["fresh_multilang_repos"][k]
                for k in ("solved", "total", "pass_rate", "premature_yields", "turn1_fire_rate", "edit_rate", "recovered_after_fail_count", "by_category", "elapsed_s")
            }
        return summary
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()


@app.function(
    image=vllm_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=60 * 60,
)
def judge_qodo_v7(
    tags_csv: str,
    judge_model: str = "Qwen/Qwen2.5-32B-Instruct",
) -> dict:
    """Grade saved frontier_v7_<tag>.json Qodo predictions using an independent frozen LLM judge."""
    _ensure_dirs()
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    cmd = [
        "vllm",
        "serve",
        judge_model,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--max-model-len",
        "32768",
        "--gpu-memory-utilization",
        "0.90",
    ]
    print("[judge_qodo_v7] launching independent frozen judge:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd="/workspace")
    _wait_vllm_ready(port=8000, proc=proc)

    try:
        from projects.gemma4_swe.eval_frontier_v7 import judge_qodo_predictions

        cache_path = Path("/mnt/halo/gemma4_swe/eval_cache/qodo_pr_review_bench.json")
        out_dir = Path("/mnt/halo/gemma4_swe/eval_results_v7")
        summaries: dict = {}
        for tag in [t.strip() for t in tags_csv.split(",") if t.strip()]:
            p = out_dir / f"frontier_v7_{tag}.json"
            report = json.loads(p.read_text(encoding="utf-8"))
            report["qodo_pr_review"] = judge_qodo_predictions(
                report["qodo_pr_review"],
                cache_path=cache_path,
                judge_base_url="http://127.0.0.1:8000/v1",
                judge_model=judge_model,
                workers=12,
            )
            p.write_text(json.dumps(report, indent=2), encoding="utf-8")
            jg = report["qodo_pr_review"]["llm_judge"]
            print(
                f"[judge_qodo_v7:{tag}] {judge_model} -> F1={jg['micro_f1']:.4f} "
                f"P={jg['micro_precision']:.4f} R={jg['micro_recall']:.4f} "
                f"(func_R={jg['func_bug_recall']:.4f}, rule_R={jg['rule_viol_recall']:.4f})",
                flush=True,
            )
            summaries[tag] = {
                k: jg[k]
                for k in ("micro_f1", "micro_precision", "micro_recall", "macro_f1", "func_bug_recall", "rule_viol_recall", "tp", "fp", "fn")
            }
        volume.commit()
        return {"judge_model": judge_model, "results": summaries}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()


@app.function(
    image=cpu_image,
    cpu=4.0,
    memory=16384,
    volumes={"/mnt/halo": volume},
    timeout=45 * 60,
)
def prep_v7_data(
    out_dir: str = "/mnt/halo/gemma4_swe/data_v7",
    v2_dir: str = "/mnt/halo/gemma4_swe/data_v2",
    seed: int = 707,
    sft_pr_target: int = 1000,
    opd_pr_target: int = 580,
    rl_pr_target: int = 240,
) -> dict:
    """v7 Step 1 (CPU): Build strictly zero-leakage, repo-disjoint PR + SWE recovery pools."""
    _ensure_dirs()
    from projects.gemma4_swe.data_pipeline_v7 import prep_v7_pools

    summary = prep_v7_pools(
        out_dir=Path(out_dir),
        v2_dir=Path(v2_dir),
        template_path=Path(CHAT_TEMPLATE_CONTAINER),
        seed=seed,
        sft_pr_target=sft_pr_target,
        opd_pr_target=opd_pr_target,
        rl_pr_target=rl_pr_target,
    )
    volume.commit()
    return summary


@app.function(
    image=vllm_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=90 * 60,
)
def synth_v7_data(
    model_path: str = BASE_MODEL,
    data_v7_dir: str = "/mnt/halo/gemma4_swe/data_v7",
    workers: int = 32,
    seed: int = 707,
) -> dict:
    """v7 Step 2 (1x H200 vLLM): On-policy privileged synthesis + deterministic F1 gate for SFT & OPD."""
    _ensure_dirs()
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    cmd = [
        "vllm",
        "serve",
        model_path,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--moe-backend",
        "triton",
        "--max-model-len",
        "32768",
        "--gpu-memory-utilization",
        "0.90",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gemma4",
        "--reasoning-parser",
        "gemma4",
        "--chat-template",
        "/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
    ]
    print("[synth_v7_data] launching vLLM:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd="/workspace")
    _wait_vllm_ready(port=8000, proc=proc)

    try:
        from projects.gemma4_swe.data_pipeline_v7 import synthesize_v7_pr_datasets

        summary = synthesize_v7_pr_datasets(
            base_url="http://127.0.0.1:8000/v1",
            model=model_path,
            data_v7_dir=Path(data_v7_dir),
            template_path=Path(CHAT_TEMPLATE_CONTAINER),
            workers=workers,
            seed=seed,
        )
        volume.commit()
        return summary
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()


@app.function(
    image=train_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=4 * 3600,
)
def train_sft_v7(
    num_train_epochs: float = 2.0,
    learning_rate: float = 4.5e-5,
    max_steps: int = -1,
) -> None:
    """Stage 1 v7: Zero-Leakage PR-Review + Multi-Turn SWE Recovery SFT (LoRA r=64) on 1x H200."""
    _ensure_dirs()
    cmd = [
        "python3",
        "scripts/training/sft.py",
        "projects/gemma4_swe/configs/stage1_v7_pr_swe_sft.yaml",
        f"--num_train_epochs={num_train_epochs}",
        f"--learning_rate={learning_rate}",
    ]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    _run_cmd(cmd)
    volume.commit()


@app.function(
    image=train_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=4 * 3600,
)
def train_opd_v7(
    model_path: str = "/mnt/halo/gemma4_swe/checkpoints/stage1-v7-sft-merged",
    num_train_epochs: float = 1.0,
    learning_rate: float = 2.5e-5,
    max_steps: int = -1,
) -> None:
    """Stage 2 v7: Privileged Reverse-KL Self-Distillation (Halo SDPG) on Disjoint PR + SWE Repos."""
    _ensure_dirs()
    cmd = [
        "python3",
        "scripts/training/distillation/self_distill.py",
        "projects/gemma4_swe/configs/stage2_v7_pr_swe_opd.yaml",
        f"--model_name_or_path={model_path}",
        f"--num_train_epochs={num_train_epochs}",
        f"--learning_rate={learning_rate}",
    ]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    _run_cmd(cmd)
    volume.commit()


@app.function(
    image=vllm_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=90 * 60,
)
def mine_dapo_v7(
    model_path: str = "/mnt/halo/gemma4_swe/checkpoints/stage2-v7-opd-merged",
    rl_pool_path: str = "/mnt/halo/gemma4_swe/data_v7/rl_pr_pool.json",
    out_dir: str = "/mnt/halo/gemma4_swe/data_v7/dapo",
    max_prs: int = 240,
    num_generations: int = 6,
    workers: int = 16,
) -> dict:
    """Stage 3a v7: Mine k=6 on-policy PR-review rollouts + verifiable F1 reward on disjoint PRs."""
    _ensure_dirs()
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    cmd = [
        "vllm",
        "serve",
        model_path,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--moe-backend",
        "triton",
        "--max-model-len",
        "32768",
        "--gpu-memory-utilization",
        "0.90",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gemma4",
        "--reasoning-parser",
        "gemma4",
        "--chat-template",
        "/workspace/projects/gemma4_swe/gemma4-opencode-serve.jinja",
    ]
    print("[mine_dapo_v7] launching vLLM:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd="/workspace")
    _wait_vllm_ready(port=8000, proc=proc)

    try:
        from projects.gemma4_swe.dapo_miner_v7 import mine_pr_dapo_v7

        summary = mine_pr_dapo_v7(
            base_url="http://127.0.0.1:8000/v1",
            model=model_path,
            rl_pool_path=Path(rl_pool_path),
            out_dir=Path(out_dir),
            max_prs=max_prs,
            num_generations=num_generations,
            workers=workers,
        )
        volume.commit()
        return summary
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()


@app.function(
    image=train_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=3 * 3600,
)
def train_dapo_v7(
    model_path: str = "/mnt/halo/gemma4_swe/checkpoints/stage2-v7-opd-merged",
    num_train_epochs: float = 2.0,
    learning_rate: float = 1.5e-5,
) -> None:
    """Stage 3b v7: Verifiable F1-Reward PR-Review KL-Free DAPO via Halo offline.py."""
    _ensure_dirs()
    _run_cmd(
        [
            "python3",
            "scripts/training/grpo/offline.py",
            "projects/gemma4_swe/configs/stage3_v7_pr_dapo.yaml",
            f"--model_name_or_path={model_path}",
            f"--num_train_epochs={num_train_epochs}",
            f"--learning_rate={learning_rate}",
        ]
    )
    volume.commit()


@app.function(
    image=cpu_image,
    cpu=4.0,
    memory=16384,
    volumes={"/mnt/halo": volume},
    timeout=45 * 60,
)
def prep_v7b_data(
    out_dir: str = "/mnt/halo/gemma4_swe/data_v7b",
    v7_dir: str = "/mnt/halo/gemma4_swe/data_v7",
    seed: int = 777,
    sft_target: int = 760,
    opd_target: int = 420,
    rl_target: int = 220,
) -> dict:
    """v7b Step 1 (CPU): Build zero-leakage dense 4-8 defect multi-file PR pools across 7+ languages."""
    _ensure_dirs()
    from projects.gemma4_swe.data_pipeline_v7b import prep_v7b_dense_pools

    summary = prep_v7b_dense_pools(
        out_dir=Path(out_dir),
        v7_dir=Path(v7_dir),
        seed=seed,
        sft_target=sft_target,
        opd_target=opd_target,
        rl_target=rl_target,
    )
    volume.commit()
    return summary


@app.function(
    image=vllm_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=90 * 60,
)
def synth_v7b_data(
    model_path: str = BASE_MODEL,
    data_v7b_dir: str = "/mnt/halo/gemma4_swe/data_v7b",
    v7_anchor_dir: str = "/mnt/halo/gemma4_swe/data_v7",
    workers: int = 32,
    seed: int = 777,
) -> dict:
    """v7b Step 2 (1x H200 vLLM): Synthesize exhaustive file-by-file + rule-by-rule dense PR audits."""
    _ensure_dirs()
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    cmd = [
        "vllm",
        "serve",
        model_path,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--moe-backend",
        "triton",
        "--max-model-len",
        "32768",
        "--gpu-memory-utilization",
        "0.90",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gemma4",
        "--reasoning-parser",
        "gemma4",
        "--chat-template",
        "/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
    ]
    print("[synth_v7b_data] launching vLLM:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd="/workspace")
    _wait_vllm_ready(port=8000, proc=proc)

    try:
        from projects.gemma4_swe.data_pipeline_v7b import synthesize_v7b_dense_datasets

        summary = synthesize_v7b_dense_datasets(
            base_url="http://127.0.0.1:8000/v1",
            model=model_path,
            data_v7b_dir=Path(data_v7b_dir),
            v7_anchor_dir=Path(v7_anchor_dir),
            template_path=Path(CHAT_TEMPLATE_CONTAINER),
            workers=workers,
            seed=seed,
        )
        volume.commit()
        return summary
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()


@app.function(
    image=train_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=4 * 3600,
)
def train_sft_v7b(
    num_train_epochs: float = 2.0,
    learning_rate: float = 4.5e-5,
) -> None:
    """Stage 1 v7b: Dense Multi-File / Multi-Rule PR Audit + Multi-Turn SWE SFT (LoRA r=64)."""
    _ensure_dirs()
    _run_cmd(
        [
            "python3",
            "scripts/training/sft.py",
            "projects/gemma4_swe/configs/stage1_v7b_dense_sft.yaml",
            f"--num_train_epochs={num_train_epochs}",
            f"--learning_rate={learning_rate}",
        ]
    )
    volume.commit()


@app.function(
    image=train_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=4 * 3600,
)
def train_opd_v7b(
    model_path: str = "/mnt/halo/gemma4_swe/checkpoints/stage1-v7b-sft-merged",
    num_train_epochs: float = 1.0,
    learning_rate: float = 2.5e-5,
) -> None:
    """Stage 2 v7b: Privileged Reverse-KL OPD on Dense Disjoint PR + SWE Repos."""
    _ensure_dirs()
    _run_cmd(
        [
            "python3",
            "scripts/training/distillation/self_distill.py",
            "projects/gemma4_swe/configs/stage2_v7b_dense_opd.yaml",
            f"--model_name_or_path={model_path}",
            f"--num_train_epochs={num_train_epochs}",
            f"--learning_rate={learning_rate}",
        ]
    )
    volume.commit()


@app.function(
    image=train_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=3 * 3600,
)
def train_dapo_v7b(
    model_path: str = "",
    num_train_epochs: float = 2.0,
    learning_rate: float = 1.5e-5,
) -> None:
    """Stage 3b v7b: Verifiable F1+Recall Dense PR-Review KL-Free DAPO via Halo offline.py."""
    _ensure_dirs()
    _run_cmd(
        [
            "python3",
            "scripts/training/grpo/offline.py",
            "projects/gemma4_swe/configs/stage3_v7b_dense_dapo.yaml",
            *([f"--model_name_or_path={model_path}"] if model_path else []),
            f"--num_train_epochs={num_train_epochs}",
            f"--learning_rate={learning_rate}",
        ]
    )
    volume.commit()

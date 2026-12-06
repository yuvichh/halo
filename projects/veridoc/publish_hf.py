"""Upload final merged VeriDoc-Gemma4 checkpoint & datasets to HuggingFace Hub.

Only run AFTER explicit user approval for publication and with `HF_TOKEN` configured.
Creates public model and dataset repositories with complete cards and third-party
attributions required by the White Circle Halo Competition.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from datasets import DatasetDict, load_from_disk
from huggingface_hub import HfApi


MODEL_CARD_TEMPLATE = """---
license: gemma
base_model: google/gemma-4-E2B-it
tags:
  - halo-competition
  - ft-gemma
  - gemma4
  - multimodal
  - document-extraction
  - formal-verification
  - smpo
  - sft
library_name: transformers
---

# VeriDoc-Gemma4-E2B

Program-verified multimodal document, receipt, invoice, spreadsheet, and payroll-form extraction model post-trained from [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it) with [White Circle Halo](https://github.com/whitecircle/halo) on Modal H100 GPUs.

## Method

1. **Canonical Positional-Table JSON IR + Formal Invariants:** Compact extraction schema (`doc_type`, `metadata`, `columns`, `rows`, `totals`, `checks`) encoding explicit algebraic checks (`row_mul`, `row_sum`, `col_sum`, `total_eq`).
2. **Stage 1 — Halo VLM SFT:** `all-linear` LoRA (`r=32`) trained with `scripts/training/sft.py` on real verified receipts/invoices, synthetic multi-domain business documents, and verifier-guided counterexample repair turns.
3. **Stage 2 — Verifier-Guided Halo VLM SMPO:** On-policy extractions sampled from Stage-1 SFT, scored deterministically with pure-Python `Decimal` formal verification (zero LLM judge), and optimized reference-free via `scripts/training/preference/smpo.py` (`DataCollatorForVLMSMPO`).
4. **Hybrid Verification-First Inference:** Tier-0 pure-Python CSV/TSV extraction (`$0` GPU), Tier-1 single-pass `VeriDoc-Gemma4-E2B`, and Tier-2 targeted 1-turn self-repair triggered only on deterministic invariant failures.

## Datasets & Attribution

- Real receipts adapted from [`naver-clova-ix/cord-v2`](https://huggingface.co/datasets/naver-clova-ix/cord-v2)
- Real invoices adapted from [`katanaml-org/invoices-donut-data-v1`](https://huggingface.co/datasets/katanaml-org/invoices-donut-data-v1)
- Disjoint synthetic invoices, 2D-sum spreadsheets, thermal receipts, and payroll forms rendered via `projects/veridoc/synth_gen.py`
- Non-regression general VLM check on untouched [`HuggingFaceM4/ChartQA`](https://huggingface.co/datasets/HuggingFaceM4/ChartQA)
- Full training, SMPO, and held-out evaluation splits: [`{dataset_repo}`](https://huggingface.co/datasets/{dataset_repo})

## Competition Metadata

- Competition: White Circle Halo Competition (`ft-gemma`, partner track: `modal`)
- Team lead: `@yuvichh`
- Base model: `google/gemma-4-E2B-it`
"""


DATASET_CARD_TEMPLATE = """---
license: apache-2.0
task_categories:
  - image-to-text
  - document-question-answering
tags:
  - halo-competition
  - ft-gemma
  - document-extraction
  - formal-verification
  - smpo
---

# VeriDoc-Gemma4 Dataset Suite

Full post-training and strictly disjoint evaluation dataset for **VeriDoc-Gemma4** (White Circle Halo Competition, `ft-gemma` track, team lead `@yuvichh`).

## Configs / Splits

- `sft_train`: Stage-1 Halo VLM SFT corpus (real CORD-v2 train + real Invoices train + synthetic multi-domain docs + deterministic verifier-repair turns).
- `smpo_train`: Stage-2 on-policy verifier-scored VLM SMPO preference pairs (`images`, `prompt`, `chosen`, `rejected`).
- `eval`: Held-out evaluation suite (`test` split) combining untouched `naver-clova-ix/cord-v2` test, untouched `katanaml-org/invoices-donut-data-v1` test, and strictly disjoint synthetic stress-test documents (disjoint vendors, line-item vocabularies, color palettes, and seeds).

## Third-Party Attributions

- [`naver-clova-ix/cord-v2`](https://huggingface.co/datasets/naver-clova-ix/cord-v2) (CC-BY-4.0)
- [`katanaml-org/invoices-donut-data-v1`](https://huggingface.co/datasets/katanaml-org/invoices-donut-data-v1)
- Synthetic generator code: `projects/veridoc/synth_gen.py` and `projects/veridoc/build_datasets.py` in the submission repository.
"""


def publish_model(model_dir: Path, model_repo: str, dataset_repo: str, private: bool = False) -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is required to upload to HuggingFace Hub.")
    api = HfApi(token=token)
    api.create_repo(repo_id=model_repo, repo_type="model", private=private, exist_ok=True)
    readme = model_dir / "README.md"
    readme.write_text(MODEL_CARD_TEMPLATE.format(dataset_repo=dataset_repo), encoding="utf-8")
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=model_repo,
        repo_type="model",
        commit_message="Upload VeriDoc-Gemma4-E2B checkpoint (Halo Competition)",
    )
    url = f"https://huggingface.co/{model_repo}"
    print(f"[publish_hf] Uploaded model -> {url}", flush=True)
    return url


def publish_datasets(
    sft_dir: Path,
    smpo_dir: Path,
    eval_dir: Path,
    dataset_repo: str,
    private: bool = False,
) -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is required to upload to HuggingFace Hub.")
    api = HfApi(token=token)
    api.create_repo(repo_id=dataset_repo, repo_type="dataset", private=private, exist_ok=True)

    sft_ds = load_from_disk(str(sft_dir))
    DatasetDict({"train": sft_ds}).push_to_hub(dataset_repo, config_name="sft_train", token=token, private=private)

    if smpo_dir.exists():
        smpo_ds = load_from_disk(str(smpo_dir))
        DatasetDict({"train": smpo_ds}).push_to_hub(dataset_repo, config_name="smpo_train", token=token, private=private)

    eval_ds = load_from_disk(str(eval_dir))
    DatasetDict({"test": eval_ds}).push_to_hub(dataset_repo, config_name="eval", token=token, private=private)

    api.upload_file(
        path_or_fileobj=DATASET_CARD_TEMPLATE.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=dataset_repo,
        repo_type="dataset",
        commit_message="Add VeriDoc-Gemma4 dataset card",
    )
    url = f"https://huggingface.co/datasets/{dataset_repo}"
    print(f"[publish_hf] Uploaded datasets -> {url}", flush=True)
    return url


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish VeriDoc-Gemma4 artifacts to HuggingFace Hub.")
    parser.add_argument("--model_dir", type=Path, required=True)
    parser.add_argument("--sft_dir", type=Path, required=True)
    parser.add_argument("--smpo_dir", type=Path, required=True)
    parser.add_argument("--eval_dir", type=Path, required=True)
    parser.add_argument("--model_repo", type=str, required=True)
    parser.add_argument("--dataset_repo", type=str, required=True)
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    out = {
        "dataset_url": publish_datasets(args.sft_dir, args.smpo_dir, args.eval_dir, args.dataset_repo, private=args.private),
        "model_url": publish_model(args.model_dir, args.model_repo, args.dataset_repo, private=args.private),
    }
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()

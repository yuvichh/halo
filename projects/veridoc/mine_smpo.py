"""Stage-2 Verifier-Guided SMPO preference-pair miner.

Samples K on-policy extractions from the Stage-1 SFT Gemma 4 E2B checkpoint on held-out
training prompts, grades every candidate deterministically with `verify_extraction` and
`score_extraction`, and emits Halo VLM SMPO rows (`images`, `prompt`, `chosen`, `rejected`)
pairing verified-correct extractions against genuine on-policy extraction/invariant failures.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

from datasets import Dataset, Features, Image as HFImage, Sequence, Value, load_from_disk
from PIL import Image

from projects.veridoc.eval_veridoc import generate_one, load_gemma4_vlm
from projects.veridoc.metrics import score_extraction
from projects.veridoc.schema import EXTRACTION_PROMPT

SMPO_FEATURES = Features(
    {
        "sample_id": Value("string"),
        "source": Value("string"),
        "doc_type": Value("string"),
        "chosen_reward": Value("float32"),
        "rejected_reward": Value("float32"),
        "rejected_diagnostics": Value("string"),
        "images": Sequence(HFImage()),
        "prompt": [{"role": Value("string"), "content": Value("string")}],
        "chosen": [{"role": Value("string"), "content": Value("string")}],
        "rejected": [{"role": Value("string"), "content": Value("string")}],
    }
)


def _img_bytes(img: Image.Image) -> dict[str, Any]:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return {"bytes": buf.getvalue(), "path": None}


def mine_smpo_pairs(
    model_id: str,
    adapter_path: str | None,
    prompts_dir: Path,
    out_dir: Path,
    k_samples: int = 4,
    temperature: float = 0.7,
    min_reward_gap: float = 0.08,
    max_prompts: int | None = None,
    seed: int = 1234,
) -> dict[str, Any]:
    ds = load_from_disk(str(prompts_dir))
    if max_prompts is not None:
        ds = ds.select(range(min(max_prompts, len(ds))))

    model, processor = load_gemma4_vlm(model_id, adapter_path)
    pairs: list[dict[str, Any]] = []
    stats = {
        "prompts_seen": 0,
        "pairs_onpolicy_both": 0,
        "pairs_gold_chosen_onpolicy_rejected": 0,
        "skipped_all_perfect": 0,
    }

    for idx, row in enumerate(ds):
        stats["prompts_seen"] += 1
        img = row["images"][0].convert("RGB")
        gold_json = row["gold_json"]
        gold = json.loads(gold_json)

        cands = []
        for k in range(k_samples):
            txt, _, _ = generate_one(
                model,
                processor,
                img,
                EXTRACTION_PROMPT,
                seed=seed + idx * 31 + k * 7,
                max_new_tokens=768,
                temperature=temperature,
            )
            sc = score_extraction(txt, gold)
            cands.append((sc.composite_reward, sc, txt))

        cands.sort(key=lambda x: x[0], reverse=True)
        best_r, best_sc, best_txt = cands[0]
        worst_r, worst_sc, worst_txt = cands[-1]

        # Skip prompts where all K rollouts are already verified exact matches
        if worst_sc.verified_exact_match:
            stats["skipped_all_perfect"] += 1
            continue

        # Prefer fully on-policy verified chosen vs on-policy failed rejected
        if best_sc.verified_exact_match and (best_r - worst_r) >= min_reward_gap:
            chosen_txt = best_txt
            chosen_r = best_r
            stats["pairs_onpolicy_both"] += 1
        else:
            # All K rollouts had an error -> use verified gold as chosen vs hardest on-policy failure
            chosen_txt = gold_json
            chosen_r = 1.0
            stats["pairs_gold_chosen_onpolicy_rejected"] += 1

        if not chosen_txt.strip() or not worst_txt.strip() or chosen_txt.strip() == worst_txt.strip():
            continue

        pairs.append(
            {
                "sample_id": row["sample_id"],
                "source": row["source"],
                "doc_type": row["doc_type"],
                "chosen_reward": float(chosen_r),
                "rejected_reward": float(worst_r),
                "rejected_diagnostics": worst_sc.verification.format_diagnostics()[:500],
                "images": [_img_bytes(img)],
                "prompt": [{"role": "user", "content": EXTRACTION_PROMPT}],
                "chosen": [{"role": "assistant", "content": chosen_txt}],
                "rejected": [{"role": "assistant", "content": worst_txt}],
            }
        )

        if (idx + 1) % 25 == 0:
            print(f"[mine_smpo] processed {idx + 1}/{len(ds)} prompts -> {len(pairs)} pairs ({stats})")

    out_dir.mkdir(parents=True, exist_ok=True)
    smpo_ds = Dataset.from_list(pairs, features=SMPO_FEATURES).shuffle(seed=42)
    smpo_ds.save_to_disk(str(out_dir / "smpo_train"))
    smpo_ds.to_parquet(str(out_dir / "smpo_train.parquet"))
    stats["total_pairs"] = len(smpo_ds)
    (out_dir / "mining_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("[mine_smpo] complete:", json.dumps(stats))
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine verifier-scored VLM SMPO preference pairs.")
    parser.add_argument("--model_id", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--prompts_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--k_samples", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max_prompts", type=int, default=None)
    args = parser.parse_args()
    mine_smpo_pairs(
        model_id=args.model_id,
        adapter_path=args.adapter_path,
        prompts_dir=args.prompts_dir,
        out_dir=args.out_dir,
        k_samples=args.k_samples,
        temperature=args.temperature,
        max_prompts=args.max_prompts,
    )


if __name__ == "__main__":
    main()

"""Stage-2 Verifier-Guided SMPO preference-pair miner (batched for H100 speed).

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

from projects.veridoc.eval_veridoc import generate_batch, load_gemma4_vlm
from projects.veridoc.metrics import score_extraction
from projects.veridoc.schema import EXTRACTION_PROMPT, canonical_json
from projects.veridoc.synth_gen import corrupt_extraction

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
    img.convert("RGB").save(buf, format="JPEG", quality=92)
    return {"bytes": buf.getvalue(), "path": None}


def mine_smpo_pairs(
    model_id: str,
    adapter_path: str | None,
    prompts_dir: Path,
    out_dir: Path,
    k_samples: int = 4,
    batch_size: int = 24,
    temperature: float = 0.75,
    min_reward_gap: float = 0.08,
    max_prompts: int | None = None,
    invariant_negatives: int = 80,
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
        "pairs_invariant_corrupted": 0,
        "skipped_all_perfect": 0,
    }

    n = len(ds)
    inv_neg_added = 0
    for start in range(0, n, batch_size):
        chunk = [ds[i] for i in range(start, min(start + batch_size, n))]
        imgs = [r["images"][0].convert("RGB") for r in chunk]
        prompts = [EXTRACTION_PROMPT] * len(chunk)

        # Sample K rollouts per image across the batch
        per_item_cands: list[list[tuple[float, Any, str]]] = [[] for _ in chunk]
        for k in range(k_samples):
            outs = generate_batch(
                model,
                processor,
                imgs,
                prompts,
                seed=seed + start * 31 + k * 97,
                max_new_tokens=768,
                temperature=temperature,
            )
            for j, (row, (txt, _, _)) in enumerate(zip(chunk, outs)):
                gold = json.loads(row["gold_json"])
                sc = score_extraction(txt, gold)
                per_item_cands[j].append((sc.composite_reward, sc, txt))

        for j, (row, img, cands) in enumerate(zip(chunk, imgs, per_item_cands)):
            stats["prompts_seen"] += 1
            cands.sort(key=lambda x: x[0], reverse=True)
            best_r, best_sc, best_txt = cands[0]
            worst_r, worst_sc, worst_txt = cands[-1]

            if worst_sc.verified_exact_match:
                stats["skipped_all_perfect"] += 1
                # Anchor formal invariants on synthetic/verified prompts via verifier-failing corruptions
                if inv_neg_added < invariant_negatives:
                    gold = json.loads(row["gold_json"])
                    bad_dict, diags = corrupt_extraction(gold, seed=seed + start * 101 + j)
                    if diags:
                        bad_txt = canonical_json(bad_dict)
                        bad_sc = score_extraction(bad_txt, gold)
                        pairs.append(
                            {
                                "sample_id": f"{row['sample_id']}_invneg",
                                "source": row["source"],
                                "doc_type": row["doc_type"],
                                "chosen_reward": 1.0,
                                "rejected_reward": float(bad_sc.composite_reward),
                                "rejected_diagnostics": "\n".join(diags)[:500],
                                "images": [_img_bytes(img)],
                                "prompt": [{"role": "user", "content": EXTRACTION_PROMPT}],
                                "chosen": [{"role": "assistant", "content": row["gold_json"]}],
                                "rejected": [{"role": "assistant", "content": bad_txt}],
                            }
                        )
                        inv_neg_added += 1
                        stats["pairs_invariant_corrupted"] += 1
                continue

            if best_sc.verified_exact_match and (best_r - worst_r) >= min_reward_gap:
                chosen_txt = best_txt
                chosen_r = best_r
                stats["pairs_onpolicy_both"] += 1
            else:
                chosen_txt = row["gold_json"]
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

        print(f"[mine_smpo] processed {min(start + batch_size, n)}/{n} prompts -> {len(pairs)} pairs ({stats})", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    smpo_ds = Dataset.from_list(pairs, features=SMPO_FEATURES).shuffle(seed=42)
    smpo_ds.save_to_disk(str(out_dir / "smpo_train"))
    smpo_ds.to_parquet(str(out_dir / "smpo_train.parquet"))
    stats["total_pairs"] = len(smpo_ds)
    (out_dir / "mining_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("[mine_smpo] complete:", json.dumps(stats), flush=True)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine verifier-scored VLM SMPO preference pairs.")
    parser.add_argument("--model_id", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--prompts_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--k_samples", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--max_prompts", type=int, default=None)
    parser.add_argument("--invariant_negatives", type=int, default=80)
    args = parser.parse_args()
    mine_smpo_pairs(
        model_id=args.model_id,
        adapter_path=args.adapter_path,
        prompts_dir=args.prompts_dir,
        out_dir=args.out_dir,
        k_samples=args.k_samples,
        batch_size=args.batch_size,
        temperature=args.temperature,
        max_prompts=args.max_prompts,
        invariant_negatives=args.invariant_negatives,
    )


if __name__ == "__main__":
    main()

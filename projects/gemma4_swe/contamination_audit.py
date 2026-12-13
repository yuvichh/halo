"""Word 13-gram overlap between the v2 training data and every item of the 7-suite eval.

Run from the checkout root: python3 projects/gemma4_swe/contamination_audit.py --out <json>.
An eval item is flagged when any of its 13-grams also appears in a training row.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import load_dataset
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.gemma4_swe.eval_opencode_real import IFEVAL_CHECKS, LONGCTX_REPOS, SUITE_A_PROMPTS  # noqa: E402
from projects.gemma4_swe.eval_repos import EVAL_REPOS  # noqa: E402
from projects.gemma4_swe.eval_suite import OOD_PROBES  # noqa: E402

TRAIN_REPO = "yuvich/gemma4-swe-halo-data-v2"
TRAIN_REVISION = "dd1db70b313ed4f0994f1c0cc0bce6b1256ff3bd"
TRAIN_FILES = ("sft/train.parquet", "opd/train.parquet")
NGRAM = 13
_WORD = re.compile(r"\w+")


def _ngrams(text: str) -> set[tuple[str, ...]]:
    words = _WORD.findall(text.lower())
    return {tuple(words[i : i + NGRAM]) for i in range(len(words) - NGRAM + 1)}


def _train_rows() -> Iterator[tuple[str, str]]:
    for name in TRAIN_FILES:
        path = hf_hub_download(TRAIN_REPO, name, repo_type="dataset", revision=TRAIN_REVISION)
        frame = pd.read_parquet(path)
        for i, row in frame.iterrows():
            parts = [json.dumps(row["messages"].tolist(), ensure_ascii=False, default=str)]
            if "solution" in frame.columns and isinstance(row["solution"], str):
                parts.append(row["solution"])
            yield f"{name}#{i}", "\n".join(parts)


def _eval_items(bcb_report: Path, gsm8k_start: int, gsm8k_n: int) -> Iterator[tuple[str, str, str]]:
    for p in OOD_PROBES:
        yield "hard_ood", p.probe_id, "\n".join([p.prompt, p.test_code or ""])
    for t in EVAL_REPOS:
        yield "live_repos", t.task_id, "\n".join([t.issue, *t.files.values(), t.hidden_test_code])
    for t in LONGCTX_REPOS:
        yield "longctx_repos", t.repo_id, "\n".join([t.prompt, *t.files.values(), t.hidden_test])
    for task_id, prompt in SUITE_A_PROMPTS:
        yield "first_turn_action", task_id, prompt
    for check_id, prompt, _ in IFEVAL_CHECKS:
        yield "ifeval", check_id, prompt
    bcb_ids = [r["task_id"] for r in json.loads(bcb_report.read_text())["bigcodebench"]["items"]]
    bcb = {r["task_id"]: r for r in load_dataset("bigcode/bigcodebench", split="v0.1.4")}
    for task_id in bcb_ids:
        r = bcb[task_id]
        yield "bigcodebench", task_id, "\n".join([r["instruct_prompt"], r["canonical_solution"], r["test"]])
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    for i in range(gsm8k_start, gsm8k_start + gsm8k_n):
        yield "gsm8k", f"test#{i}", "\n".join([gsm[i]["question"], gsm[i]["answer"]])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="Output JSON path")
    ap.add_argument(
        "--bcb-report",
        default=str(REPO_ROOT / "projects/gemma4_swe/results/base_26b.json"),
        help="Eval report whose bigcodebench.items name the BigCodeBench tasks to audit",
    )
    ap.add_argument("--gsm8k-start", type=int, default=0, help="Index of the first GSM8K test problem")
    ap.add_argument("--gsm8k-n", type=int, default=40, help="Number of GSM8K test problems")
    args = ap.parse_args()

    owner: dict[tuple[str, ...], str] = {}
    n_train = 0
    for row_id, text in _train_rows():
        n_train += 1
        for g in _ngrams(text):
            owner.setdefault(g, row_id)

    items: list[dict[str, Any]] = []
    for suite, item_id, text in _eval_items(Path(args.bcb_report), args.gsm8k_start, args.gsm8k_n):
        grams = _ngrams(text)
        shared = sorted(g for g in grams if g in owner)
        items.append(
            {
                "suite": suite,
                "item": item_id,
                "ngrams": len(grams),
                "shared": len(shared),
                "train_rows": sorted({owner[g] for g in shared}),
                "examples": [" ".join(g) for g in shared[:3]],
            }
        )

    suites: dict[str, dict[str, int]] = {}
    for it in items:
        s = suites.setdefault(it["suite"], {"items": 0, "flagged": 0})
        s["items"] += 1
        s["flagged"] += it["shared"] > 0
    report = {
        "ngram": NGRAM,
        "train": {"repo": TRAIN_REPO, "revision": TRAIN_REVISION, "files": list(TRAIN_FILES), "rows": n_train},
        "suites": suites,
        "flagged": [it for it in items if it["shared"]],
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    for name, s in suites.items():
        print(f"{name:18s} {s['flagged']:3d} of {s['items']:3d} items share a {NGRAM}-gram with training")
    for it in report["flagged"]:
        print(f"  {it['suite']}/{it['item']}: {it['shared']} of {it['ngrams']} -> {it['train_rows'][:3]} e.g. {it['examples'][:1]}")


if __name__ == "__main__":
    main()

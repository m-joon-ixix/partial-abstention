"""A fixed, stratified sample of the pinned val split for choosing checkpoints and settings.

Val is for decisions (which checkpoint, which pairs); test is reported once per final model.
The sample takes the same number of questions from each category with a fixed seed and keeps
them in val order, so every model compared on it answers the same questions.

    python -m evaluation.val_subset --per-category 150 --output data/val/val-600.jsonl

Writes OUTPUT and OUTPUT.summary.json (source revision and sha256, seed, ids per category).
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

DATASET = "llm-partial-abstention-723/llm-partial-abstention"
REVISION = "1de2222bda4ccb3cb06cfc014d0fcb074f5ca705"
VAL_SHA256 = "1aec0b2d4ae700f8cb74d4dda3e3db4ef23ec049b85edc168b7074c8ab2540e8"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sample(rows, per_category, seed):
    by_category = {}
    for i, row in enumerate(rows):
        by_category.setdefault(row["category"], []).append(i)
    rng = random.Random(seed)
    picked = []
    for category in sorted(by_category):
        pool = by_category[category]
        if per_category > len(pool):
            raise ValueError(f"{category}: asked for {per_category}, only {len(pool)} rows")
        picked += rng.sample(pool, per_category)
    return [rows[i] for i in sorted(picked)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-category", type=int, default=150)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--val-file", type=Path, help="local val.jsonl (default: download the pinned revision)")
    args = parser.parse_args()

    if args.val_file is None:
        from huggingface_hub import hf_hub_download
        args.val_file = Path(hf_hub_download(DATASET, "data/val.jsonl", repo_type="dataset", revision=REVISION))
    if sha256(args.val_file) != VAL_SHA256:
        raise SystemExit(f"{args.val_file}: not the pinned val split")
    rows = [json.loads(line) for line in args.val_file.open(encoding="utf-8") if line.strip()]
    picked = sample(rows, args.per_category, args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in picked), encoding="utf-8")
    summary = {"rows": len(picked), "output_sha256": sha256(args.output), "per_category": args.per_category,
               "seed": args.seed, "by_category": dict(sorted(Counter(r["category"] for r in picked).items())),
               "source": {"repo": DATASET, "revision": REVISION, "file": "data/val.jsonl", "sha256": VAL_SHA256,
                          "rows": len(rows)},
               "ids": [r["id"] for r in picked]}
    Path(f"{args.output}.summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("rows", "output_sha256", "by_category")}, indent=2))


if __name__ == "__main__":
    main()

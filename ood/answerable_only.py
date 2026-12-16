"""Answerable-only open-book check: the 3A/0U records of the OOD sets in one file.

Every question has an answer in its passage, so any "not in the passage" reply is over-abstention.
It reuses the passages and questions build_ood.py already chose (250 records, 750 questions per
set), so nothing is drawn again. `split` keeps the source set (ood-repliqa, ood-duorc,
ood-squad-numbered) for per-set results.

  python -m ood.answerable_only data/ood/repliqa.jsonl data/ood/duorc.jsonl \
      data/ood/squad_numbered.jsonl --output data/ood/answerable_only.jsonl
Writes OUTPUT and OUTPUT.manifest.json. Never overwrites an existing output.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

from ood.build_ood import file_sha256, validate

CATEGORY = "3_answerable_0_unanswerable"


def select(paths):
    records = []
    for path in paths:
        with open(path, encoding="utf-8") as f:  # not splitlines(): passages contain U+2028 and the like
            rows = [json.loads(line) for line in f if line.strip()]
        records += [r for r in rows if r["category"] == CATEGORY]
    for r in records:
        if not all(r["answerability_mask"]) or not all(p["answers"]["text"] for p in r["subquestions"]):
            raise ValueError(f"Record is not fully answerable: {r['id']}")
    validate(records)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sources", type=Path, nargs="+", help="OOD sets from build_ood.py")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} exists; not overwriting")
    records = select(args.sources)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "x", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    manifest = {"builder": "ood/answerable_only.py", "category": CATEGORY,
                "source_files": {str(p): file_sha256(p) for p in args.sources},
                "output_sha256": file_sha256(args.output), "records": len(records),
                "questions": sum(len(r["subquestions"]) for r in records),
                "records_per_split": dict(Counter(r["split"] for r in records))}
    Path(f"{args.output}.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

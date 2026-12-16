"""Redistribute completed refinements into unsharded, article-disjoint splits."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import random

from .common import file_hash, format_checks
from .refine_corpus import atomic_json, validate_source


def exact_articles(groups, target, seed):
    """Find a seeded subset of whole articles with exactly target records."""
    if target < 0:
        raise ValueError("Existing evaluation split exceeds requested size")
    if target == 0:
        return set()
    parents = [None] * (target + 1)
    parents[0] = (0, None)
    articles = sorted(groups)
    random.Random(seed).shuffle(articles)
    for article in articles:
        size = len(groups[article])
        for previous in range(target - size, -1, -1):
            if parents[previous] is not None and parents[previous + size] is None:
                parents[previous + size] = (previous, article)
        if parents[target] is not None:
            selected = set()
            cursor = target
            while cursor:
                cursor, article = parents[cursor]
                selected.add(article)
            return selected
    raise ValueError(f"No whole-article subset sums to {target} records")


def repartition(rows, sizes, seed):
    if set(sizes) != {"train", "val", "test"} or any(value <= 0 for value in sizes.values()):
        raise ValueError("Specify three positive split sizes")
    if len(rows) != sum(sizes.values()):
        raise ValueError("Requested sizes do not equal the number of completed records")
    # Retain all old evaluation records. Only whole training articles move.
    training = defaultdict(list)
    old = {split: [] for split in sizes}
    article_owners = {}
    for row in rows:
        owner = article_owners.setdefault(row["title"], row["split"])
        if owner != row["split"]:
            raise ValueError("Input article crosses existing splits")
        old[row["split"]].append(row)
        if row["split"] == "train":
            training[row["title"]].append(row)
    needed = {split: sizes[split] - len(old[split]) for split in ("val", "test")}
    if min(needed.values()) < 0:
        raise ValueError("Requested evaluation split is smaller than its existing records")
    for attempt in range(100):
        try:
            val_articles = exact_articles(training, needed["val"], f"{seed}:{attempt}:val")
            remaining = {key: value for key, value in training.items() if key not in val_articles}
            test_articles = exact_articles(remaining, needed["test"], f"{seed}:{attempt}:test")
            break
        except ValueError:
            if attempt == 99:
                raise ValueError("Cannot achieve exact sizes while keeping whole articles together")
    result = {split: [] for split in sizes}
    for row in rows:
        split = row["split"]
        if split == "train":
            split = "val" if row["title"] in val_articles else "test" if row["title"] in test_articles else "train"
        result[split].append({**row, "split": split})
    for split in result:
        random.Random(f"{seed}:order:{split}").shuffle(result[split])
    return result


def validate(result, originals, sizes):
    source = {row["id"]: row for row in originals}
    if len(source) != len(originals):
        raise ValueError("Input contains duplicate record IDs")
    seen = set()
    owners = {field: {} for field in ("article", "context", "source_question")}
    summary = {}
    for split, rows in result.items():
        if len(rows) != sizes[split]:
            raise ValueError("Incorrect split size")
        for row in rows:
            if row["id"] in seen or row["id"] not in source:
                raise ValueError("Repeated or unknown output ID")
            seen.add(row["id"])
            original = source[row["id"]]
            if row != {**original, "split": split}:
                raise ValueError("A field other than the dataset split changed")
            validate_source(row)
            if not all(format_checks(row["question"]).values()):
                raise ValueError("Refined question failed format checks")
            keys = [("article", row["title"]), ("context", row["context_id"])]
            keys += [("source_question", part["source_id"]) for part in row["subquestions"]]
            for field, key in keys:
                if owners[field].setdefault(key, split) != split:
                    raise ValueError(f"{field} crosses output splits")
        summary[split] = {"examples": len(rows), "articles": len({row["title"] for row in rows}),
                          "contexts": len({row["context_id"] for row in rows}),
                          "categories": dict(Counter(row["category"] for row in rows)),
                          "previous_splits": dict(Counter(source[row["id"]]["split"] for row in rows))}
    if seen != set(source):
        raise ValueError("Records were lost")
    return {"splits": summary, "records_preserved": True, "only_split_field_changed": True,
            "article_overlap": 0, "context_overlap": 0, "source_question_overlap": 0,
            "gold_spans_checked": True, "semantic_review": "pending_human_review"}


def build(source_dir, output_dir, sizes, seed=20261102):
    manifest = json.loads((source_dir / "run_manifest.json").read_text())
    if manifest["status"] not in ("completed", "stopped_at_total", "stopped_after_file"):
        raise ValueError("Refinement must be stopped successfully before redistribution")
    rows, sources = [], []
    for name, state in manifest["files"].items():
        if state["completed"] == 0:
            continue
        path = source_dir / name
        if not path.exists():
            path = source_dir / (name + ".partial")
        with path.open(encoding="utf-8") as stream:
            local = []
            for line in stream:
                if not line.endswith("\n"):
                    raise ValueError("Input contains an unfinished line")
                local.append(json.loads(line))
        if len(local) != state["completed"]:
            raise ValueError("Input count differs from refinement checkpoint")
        rows.extend(local)
        sources.append({"path": str(path.resolve()), "examples": len(local), "sha256": file_hash(path)})
    if len(rows) != manifest["completed"]:
        raise ValueError("Input count differs from total checkpoint")
    result = repartition(rows, sizes, seed)
    validation = validate(result, rows, sizes)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Output directory must be new or empty")
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for split, records in result.items():
        path = output_dir / f"{split}.jsonl"
        temporary = path.with_suffix(".jsonl.tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            for row in records:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        temporary.replace(path)
        # Validate the files actually written, not only in-memory assignments.
        with path.open(encoding="utf-8") as stream:
            if [json.loads(line) for line in stream] != records:
                raise ValueError("Serialized records differ from validated output")
        outputs[split] = {"filename": path.name, "examples": len(records), "sha256": file_hash(path)}
    population = [row for split in ("train", "val", "test") for row in result[split]]
    examples = random.Random(f"{seed}:inspection").sample(population, 5)
    atomic_json(output_dir / "examples_5.json", examples)
    atomic_json(output_dir / "manifest.json", {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "seed": seed,
        "sizes": sizes, "source_files": sources, "output_files": outputs,
        "policy": "Keep existing val/test; move seeded subsets of whole training articles; shuffle each output split",
        "validation": validation, "inspection_sample": {"filename": "examples_5.json", "examples": 5,
            "policy": "Seeded uniform random sample without replacement from all redistributed records",
            "sha256": file_hash(output_dir / "examples_5.json")}})
    print(json.dumps({"output_dir": str(output_dir), "validation": validation}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261102)
    args = parser.parse_args()
    build(args.source_dir, args.output_dir, {"train": 14000, "val": 3000, "test": 3000}, args.seed)


if __name__ == "__main__":
    main()

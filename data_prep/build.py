"""Build reproducible, unrefined three-question examples from local SQuAD 2.0."""

import argparse
import hashlib
import itertools
import json
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


SPLITS = ("train", "val", "test")
SPLIT_WEIGHTS = {"train": 8, "val": 1, "test": 1}
CATEGORIES = {
    3: "3_answerable_0_unanswerable",
    2: "2_answerable_1_unanswerable",
    1: "1_answerable_2_unanswerable",
    0: "0_answerable_3_unanswerable",
}


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalized_question(text):
    return re.sub(r"\s+", " ", text).strip().casefold()


def make_candidates(source, seed):
    """Choose at most one distinct triple per category and exact source passage."""
    groups = defaultdict(list)
    source_lookup = {}
    titles = defaultdict(set)
    context_owners = {}
    for source_split in ("train", "validation"):
        for row in source[source_split]:
            source_id = row["id"]
            if source_id in source_lookup:
                raise ValueError(f"Duplicate source question ID: {source_id}")
            source_lookup[source_id] = (source_split, row)
            title, context = row["title"], row["context"]
            titles[source_split].add(title)
            owner = (source_split, title)
            if context_owners.setdefault(context, owner) != owner:
                raise ValueError("A passage belongs to multiple source splits/articles")
            groups[(source_split, title, context)].append(row)
    if titles["train"] & titles["validation"]:
        raise ValueError("Source train/validation articles overlap")

    candidates = []
    exclusions = Counter()
    for (source_split, title, context), rows in sorted(groups.items()):
        by_question = defaultdict(list)
        for row in sorted(rows, key=lambda row: row["id"]):
            texts = row["answers"]["text"]
            starts = row["answers"]["answer_start"]
            if len(texts) != len(starts) or any(
                start < 0 or not text or context[start : start + len(text)] != text
                for text, start in zip(texts, starts)
            ):
                exclusions["invalid_answer_annotations"] += 1
                continue
            question = normalized_question(row["question"])
            if not question:
                exclusions["empty_questions"] += 1
                continue
            by_question[question].append(row)
        pools = {False: [], True: []}
        for duplicates in by_question.values():
            labels = {bool(row["answers"]["text"]) for row in duplicates}
            if len(labels) > 1:
                exclusions["conflicting_duplicate_questions"] += len(duplicates)
                continue
            pools[labels.pop()].append(duplicates[0])
            exclusions["duplicate_questions"] += len(duplicates) - 1
        context_id = digest(context)
        for answerable in CATEGORIES:
            unanswerable = 3 - answerable
            if len(pools[True]) < answerable or len(pools[False]) < unanswerable:
                continue
            rng = random.Random(f"{seed}:candidate:{source_split}:{context_id}:{answerable}")
            parts = rng.sample(pools[True], answerable) + rng.sample(pools[False], unanswerable)
            candidates.append({
                "source_split": source_split,
                "title": title,
                "context_id": context_id,
                "context": context,
                "num_answerable": answerable,
                "parts": parts,
            })
    return candidates, source_lookup, dict(exclusions)


def assign_articles(candidates, seed):
    """Keep official validation held out; balance its articles across val/test."""
    article_counts = defaultdict(Counter)
    assignments = {}
    for row in candidates:
        if row["source_split"] == "train":
            assignments[row["title"]] = "train"
        else:
            article_counts[row["title"]][row["num_answerable"]] += 1
    rng = random.Random(f"{seed}:articles")
    articles = sorted(article_counts)
    rng.shuffle(articles)
    articles.sort(key=lambda title: sum(article_counts[title].values()), reverse=True)
    loads = {"val": Counter(), "test": Counter()}
    for title in articles:
        order = ["val", "test"]
        rng.shuffle(order)
        # Minimize the load imbalance in all four categories together.
        destination = min(order, key=lambda split: sum(
            (loads[split][k] + article_counts[title][k]) ** 2
            + loads["test" if split == "val" else "val"][k] ** 2
            for k in CATEGORIES
        ))
        assignments[title] = destination
        loads[destination].update(article_counts[title])
    return assignments


def merge_example(candidate, split, positions, rng, source_manifest):
    pools = {False: [], True: []}
    for row in candidate["parts"]:
        pools[bool(row["answers"]["text"])].append(row)
    for pool in pools.values():
        rng.shuffle(pool)
    parts = []
    for index in range(3):
        answerable = index in positions
        row = pools[answerable].pop()
        parts.append({
            "source_id": row["id"],
            "question": row["question"],
            "answerable": answerable,
            "answers": row["answers"],
        })
    count = candidate["num_answerable"]
    return {
        "id": "partabs-v0-" + digest(":".join(part["source_id"] for part in parts))[:24],
        "split": split,
        "source_dataset": source_manifest["dataset_id"],
        "source_revision": source_manifest["revision"],
        "source_split": candidate["source_split"],
        "title": candidate["title"],
        "context_id": candidate["context_id"],
        "context": candidate["context"],
        "question": "\n".join(f"{i}. {part['question']}" for i, part in enumerate(parts, 1)),
        "question_format": "numbered_concatenation",
        "refined": False,
        "category": CATEGORIES[count],
        "num_answerable": count,
        "num_unanswerable": 3 - count,
        "abstention_type": "none" if count == 3 else "full" if count == 0 else "partial",
        "answerability_mask": [part["answerable"] for part in parts],
        "subquestions": parts,
    }


def validate(records, source_lookup, per_category):
    """Check source fidelity, balance, order, and leakage on every emitted example."""
    seen_ids, seen_triples = set(), set()
    owners = {"article": {}, "context": {}, "source_question": {}}
    summary = {}
    for split in SPLITS:
        categories, masks = Counter(), Counter()
        articles, contexts, question_ids = set(), set(), set()
        expected = per_category * SPLIT_WEIGHTS[split]
        if len(records[split]) != 4 * expected:
            raise ValueError(f"Wrong split size: {split}")
        for row in records[split]:
            parts = row["subquestions"]
            ids = [part["source_id"] for part in parts]
            triple = tuple(sorted(ids))
            if row["id"] in seen_ids or triple in seen_triples or len(set(ids)) != 3:
                raise ValueError("Duplicate example or repeated question inside an example")
            seen_ids.add(row["id"])
            seen_triples.add(triple)
            if len(parts) != 3 or len({normalized_question(p["question"]) for p in parts}) != 3:
                raise ValueError("An example must contain three distinct questions")
            if row["split"] != split or row["refined"]:
                raise ValueError("Incorrect split/refinement metadata")
            mask = [bool(part["answers"]["text"]) for part in parts]
            count = sum(mask)
            if (row["answerability_mask"] != mask or row["num_answerable"] != count
                    or row["num_unanswerable"] != 3 - count or row["category"] != CATEGORIES[count]):
                raise ValueError("Incorrect answerability labels")
            if row["context_id"] != digest(row["context"]):
                raise ValueError("Incorrect context hash")
            for part in parts:
                original_split, original = source_lookup[part["source_id"]]
                if original_split != ("train" if split == "train" else "validation"):
                    raise ValueError("Official source validation data leaked into training")
                if (row["source_split"] != original_split or row["context"] != original["context"]
                        or row["title"] != original["title"] or part["question"] != original["question"]
                        or part["answers"] != original["answers"]
                        or part["answerable"] != bool(original["answers"]["text"])):
                    raise ValueError("A source question, answer, or context was altered")
            expected_question = "\n".join(f"{i}. {p['question']}" for i, p in enumerate(parts, 1))
            if row["question"] != expected_question:
                raise ValueError("Merged question does not preserve the three original questions")
            for kind, values in (("article", [row["title"]]), ("context", [row["context_id"]]),
                                 ("source_question", ids)):
                for value in values:
                    if owners[kind].setdefault(value, split) != split:
                        raise ValueError(f"Cross-split {kind} leakage")
            articles.add(row["title"])
            contexts.add(row["context_id"])
            question_ids.update(ids)
            categories[row["category"]] += 1
            masks["".join("A" if flag else "U" for flag in mask)] += 1
        if any(categories[category] != expected for category in CATEGORIES.values()):
            raise ValueError("Answerability categories are not balanced")
        for count in (1, 2):
            frequencies = [masks["".join("A" if i in positions else "U" for i in range(3))]
                           for positions in itertools.combinations(range(3), count)]
            if max(frequencies) - min(frequencies) > 1:
                raise ValueError("Answerability position imbalance")
        summary[split] = {
            "examples": len(records[split]), "categories": dict(sorted(categories.items())),
            "answerability_masks": dict(sorted(masks.items())),
            "articles": len(articles), "contexts": len(contexts),
            "unique_source_questions": len(question_ids),
        }
    return summary


def build(source, source_manifest, seed=42):
    candidates, source_lookup, exclusions = make_candidates(source, seed)
    assignments = assign_articles(candidates, seed)
    pools = {split: {k: [] for k in CATEGORIES} for split in SPLITS}
    for row in candidates:
        pools[assignments[row["title"]]][row["num_answerable"]].append(row)
    per_category = min(len(pools[split][k]) // SPLIT_WEIGHTS[split]
                       for split in SPLITS for k in CATEGORIES)
    if not per_category:
        raise ValueError("Insufficient same-passage triples for four balanced categories and 80/10/10 splits")
    records = {split: [] for split in SPLITS}
    for split in SPLITS:
        for count in CATEGORIES:
            rng = random.Random(f"{seed}:selection:{split}:{count}")
            selected = rng.sample(pools[split][count], per_category * SPLIT_WEIGHTS[split])
            variants = list(itertools.combinations(range(3), count))
            rng.shuffle(variants)
            for i, candidate in enumerate(selected):
                records[split].append(merge_example(
                    candidate, split, variants[i % len(variants)], rng, source_manifest
                ))
        random.Random(f"{seed}:output:{split}").shuffle(records[split])
    summary = validate(records, source_lookup, per_category)
    metadata = {
        "seed": seed, "split_ratio": {"train": 0.8, "val": 0.1, "test": 0.1},
        "evaluation_examples_per_category": per_category,
        "candidate_counts": {split: {CATEGORIES[k]: len(pools[split][k]) for k in CATEGORIES}
                             for split in SPLITS},
        "excluded_source_rows": exclusions,
        "article_assignments": dict(sorted(assignments.items())),
        "splits": summary,
        "validation": {
            "all_examples_checked": True, "source_fidelity": True,
            "article_overlap": 0, "context_overlap": 0, "source_question_overlap": 0,
            "duplicate_triples": 0, "class_balanced": True, "position_balanced": True,
        },
    }
    return records, metadata


def main():
    from datasets import load_from_disk

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    source_manifest_path = args.source_dir / "manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    source = load_from_disk(str(args.source_dir / "dataset"))
    records, metadata = build(source, source_manifest, args.seed)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    metadata.update({
        "dataset_version": "v0-unrefined-triples",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset": source_manifest["dataset_id"],
        "source_revision": source_manifest["revision"],
        "source_manifest_sha256": hashlib.sha256(source_manifest_path.read_bytes()).hexdigest(),
        "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "license": source_manifest["license"],
        "construction": "One candidate per available category per exact passage, then downsampled",
        "source_split_policy": "SQuAD train -> train; SQuAD validation articles -> val/test",
        "question_reuse_policy": "A source question may appear in multiple triples within one split",
        "label_status": "Inherited SQuAD labels; semantic independence and rewrites not yet reviewed",
        "files": {},
    })
    for split, examples in records.items():
        path = output / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as destination:
            for row in examples:
                destination.write(json.dumps(row, ensure_ascii=False) + "\n")
        with path.open("rb") as source_file:
            metadata["files"][path.name] = {
                "sha256": hashlib.file_digest(source_file, "sha256").hexdigest(),
                "bytes": path.stat().st_size,
            }
    preview = [next(row for row in records["train"] if row["num_answerable"] == count)
               for count in CATEGORIES]
    (output / "preview.json").write_text(json.dumps(preview, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    for split, stats in metadata["splits"].items():
        print(f"{split}: {stats['examples']:,} examples; {stats['categories']}", flush=True)
    print(f"Saved unrefined dataset and validation manifest: {output}", flush=True)


if __name__ == "__main__":
    main()

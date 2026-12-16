"""Create a balanced sample refined by GPT-6.1-Terra at medium effort."""

import argparse
import copy
import hashlib
import json
import random
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from inference.codex import GenerationError, generate, write_json
from .common import (
    EFFORT, TEMPLATE, completed_attempt, file_hash, format_checks, refinement_prompt,
)


MODEL = "gpt-6.1-terra"
CATEGORIES = tuple(f"{a}_answerable_{3-a}_unanswerable" for a in (3, 2, 1, 0))
INTERNAL_RECORD_FIELDS = frozenset({
    "question_format", "refined", "sample_id", "refinement_review_status", "refinement", "original_question",
})


def balanced_sample(source, count, seed, excluded_rows=()):
    if count <= 0 or count % 4:
        raise ValueError("Sample size must be positive and divisible by four")
    excluded_ids = {row["id"] for row in excluded_rows}
    excluded_contexts = {row["context_id"] for row in excluded_rows}
    pools = {category: [] for category in CATEGORIES}
    population = 0
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["split"] != "train" or row["refined"] or len(row["subquestions"]) != 3:
                raise ValueError("Source must contain unrefined, three-part training examples")
            population += 1
            if row["id"] not in excluded_ids and row["context_id"] not in excluded_contexts:
                pools[row["category"]].append((row["id"], row["context_id"]))
    eligible_counts = {category: len(pool) for category, pool in pools.items()}
    for category, pool in pools.items():
        random.Random(f"{seed}:pool:{category}").shuffle(pool)
    selected_ids, selected_contexts = set(), set()
    category_order = list(CATEGORIES)
    rng = random.Random(f"{seed}:allocation")
    # Interleave categories while reserving contexts so every sample has a distinct
    # passage, even though the parent dataset allows a passage in multiple classes.
    for _ in range(count // 4):
        rng.shuffle(category_order)
        for category in category_order:
            while pools[category]:
                source_id, context_id = pools[category].pop()
                if context_id not in selected_contexts:
                    selected_ids.add(source_id)
                    selected_contexts.add(context_id)
                    break
            else:
                raise ValueError(f"Insufficient distinct passages for {category}")
    selected = []
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if row["id"] in selected_ids:
                    selected.append(row)
    selected.sort(key=lambda row: row["id"])
    random.Random(f"{seed}:display-order").shuffle(selected)
    if len(selected) != count:
        raise ValueError("Sample selection contains duplicate or missing source IDs")
    return selected, {"training_population": population, "eligible_by_category": eligible_counts,
                      "excluded_pilot_examples": len(excluded_ids),
                      "excluded_pilot_contexts": len(excluded_contexts)}


def validate_records(records, originals):
    if len(records) != len(originals) or len(records) % 4:
        raise ValueError("Incomplete sample")
    ids, sample_ids, contexts, source_questions = set(), set(), set(), set()
    categories = Counter()
    inherited = ("id", "split", "source_dataset", "source_revision", "source_split",
                 "title", "context_id", "context", "subquestions", "category",
                 "answerability_mask", "num_answerable", "num_unanswerable", "abstention_type")
    for record, original in zip(records, originals):
        if any(record[field] != original[field] for field in inherited):
            raise ValueError("A source context, question component, gold annotation, or label changed")
        if record["original_question"] != original["question"]:
            raise ValueError("Original merged question was not preserved")
        if not record["refined"] or not all(format_checks(record["question"]).values()):
            raise ValueError(f"Refined question failed format checks: {record['sample_id']}")
        if record["refinement"]["model"] != MODEL or record["refinement"]["reasoning_effort"] != EFFORT:
            raise ValueError("Incorrect refinement model or reasoning effort")
        if record["id"] in ids or record["sample_id"] in sample_ids or record["context_id"] in contexts:
            raise ValueError("Repeated sample ID or passage")
        ids.add(record["id"])
        sample_ids.add(record["sample_id"])
        contexts.add(record["context_id"])
        categories[record["category"]] += 1
        if hashlib.sha256(record["context"].encode()).hexdigest() != record["context_id"]:
            raise ValueError("Incorrect passage hash")
        mask = []
        for part in record["subquestions"]:
            if part["source_id"] in source_questions:
                raise ValueError("A source subquestion is reused in the sample")
            source_questions.add(part["source_id"])
            answers = part["answers"]
            if len(answers["text"]) != len(answers["answer_start"]):
                raise ValueError("Unaligned gold spans")
            for text, start in zip(answers["text"], answers["answer_start"]):
                if start < 0 or not text or record["context"][start:start + len(text)] != text:
                    raise ValueError("Invalid source gold span")
            mask.append(bool(answers["text"]))
            if part["answerable"] != mask[-1]:
                raise ValueError("Incorrect per-part label")
        if mask != record["answerability_mask"] or sum(mask) != record["num_answerable"]:
            raise ValueError("Incorrect answerability mask/count")
    if any(categories[category] != len(records) // 4 for category in CATEGORIES):
        raise ValueError("Sample categories are not balanced")
    return {"examples": len(records), "unique_contexts": len(contexts),
            "unique_source_questions": len(source_questions), "categories": dict(categories),
            "source_fidelity": True, "gold_spans_checked": True,
            "all_format_checks_passed": True, "semantic_review": "pending_human_review"}


def complete_records(records):
    """Keep dataset content and source annotations, excluding generation bookkeeping."""
    return [{key: copy.deepcopy(value) for key, value in row.items()
             if key not in INTERNAL_RECORD_FIELDS} for row in records]


def export_dataset(output, records, originals):
    """Validate internally, then expose only complete dataset records as JSON."""
    validation = validate_records(records, originals)
    output.mkdir(parents=True, exist_ok=True)
    dataset = output / "dataset.json"
    write_json(dataset, complete_records(records))
    return dataset, validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--exclude-sample", "--exclude-pilot", dest="exclude_pilot", type=Path, help="Optional earlier sample whose passages should be excluded")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--review-notes", type=Path, help="Optional dataset-level source-review notes")
    parser.add_argument("--export-only", "--package-only", dest="export_only", action="store_true", help="Export completed runs as clean JSON without model calls")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    template = TEMPLATE.read_text(encoding="utf-8")
    excluded = json.loads(args.exclude_pilot.read_text()) if args.exclude_pilot and args.exclude_pilot.exists() else []
    configuration = {"model": MODEL, "reasoning_effort": EFFORT, "sample_size": args.count,
                     "seed": args.seed, "source_split": "train", "source_sha256": file_hash(args.source),
                     "source_dataset": "rajpurkar/squad_v2",
                     "source_revision": "3ffb306f725f7d2ce8394bc1873b24868140c412",
                     "template_sha256": hashlib.sha256(template.encode()).hexdigest(),
                     "excluded_pilot_sha256": file_hash(args.exclude_pilot) if excluded else None}
    manifest_path = output / "run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["configuration"] != configuration:
            raise ValueError("Existing sample configuration differs; choose a new output directory")
        originals = json.loads((output / "source_sample.json").read_text())
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Output directory already contains unrelated files")
        output.mkdir(parents=True, exist_ok=True)
        originals, selection = balanced_sample(args.source, args.count, args.seed, excluded)
        manifest = {"configuration": configuration, "selection": selection, "status": "prepared",
                    "sampling_policy": "Equal category quotas, seeded random selection, distinct passages, pilot passages excluded",
                    "created_at_utc": datetime.now(timezone.utc).isoformat(),
                    "builder_sha256": file_hash(Path(__file__))}
        write_json(output / "source_sample.json", originals)
        write_json(manifest_path, manifest)
    manifest["status"] = "running"
    write_json(manifest_path, manifest)
    records, completed_metadata, failures = [], [], []
    for index, original in enumerate(originals, 1):
        sample_id = f"PA100-{index:03d}" if args.count == 100 else f"PA{args.count}-{index:03d}"
        prompt = refinement_prompt(original, template)
        prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
        base = output / "runs" / sample_id
        existing = completed_attempt(base, prompt_hash, MODEL)
        if existing:
            question, metadata, directory = existing
            print(f"{sample_id}: reused completed Terra run", flush=True)
        else:
            if args.export_only:
                failures.append({"sample_id": sample_id, "error": "No completed refinement; export-only makes no requests"})
                continue
            base.mkdir(parents=True, exist_ok=True)
            directory = base / f"attempt-{len(list(base.glob('attempt-*'))) + 1:02d}"
            print(f"{sample_id}: starting Terra, reasoning={EFFORT}", flush=True)
            try:
                question, metadata = generate(prompt, model=MODEL, reasoning_effort=EFFORT,
                                              output_dir=directory, timeout=args.timeout)
            except GenerationError as exc:
                failures.append({"sample_id": sample_id, "error": str(exc)})
                print(f"{sample_id}: FAILED: {exc}", flush=True)
                continue
        if not all(format_checks(question).values()):
            failures.append({"sample_id": sample_id, "error": "Question format checks failed"})
            print(f"{sample_id}: FORMAT FAILED; raw output retained for review", flush=True)
            continue
        record = copy.deepcopy(original)
        record.update({"sample_id": sample_id, "original_question": original["question"],
                       "question": question.strip(), "refined": True, "question_format": "single_interrogative",
                       "refinement_review_status": "pending_human_review",
                       "refinement": {"model": MODEL, "reasoning_effort": EFFORT,
                                      "prompt_sha256": metadata["prompt_sha256"],
                                      "raw_output_sha256": hashlib.sha256(question.encode()).hexdigest(),
                                      "format_checks": format_checks(question)}})
        records.append(record)
        completed_metadata.append(metadata)
        print(f"{sample_id}: completed ({metadata['elapsed_seconds']}s)", flush=True)
        write_json(output / "progress.json", {"completed": len(records), "target": args.count,
                                              "last_sample_id": sample_id, "failures": failures})
    manifest.update({"completed_generations": len(records), "failures": failures,
                     "generation": {"model": MODEL, "reasoning_effort": EFFORT,
                                    "median_cli_seconds": statistics.median(m["elapsed_seconds"] for m in completed_metadata)
                                        if completed_metadata else None,
                                    "usage_totals": {key: sum((m.get("usage") or {}).get(key, 0) for m in completed_metadata)
                                                     for key in ("input_tokens", "output_tokens", "reasoning_output_tokens")},
                                    "memory_use": False, "memory_generation": False, "tool_use_detected": False}})
    if failures:
        manifest["status"] = "incomplete"
        write_json(manifest_path, manifest)
        print(f"Sample incomplete: {len(records)}/{args.count}; rerun to reuse successes and retry failed requests", flush=True)
        return 1
    dataset, validation = export_dataset(output, records, originals)
    manifest.update({"status": "completed", "validation": validation,
                     "exporter_sha256": file_hash(Path(__file__)),
                     "source_review_notes": json.loads(args.review_notes.read_text()) if args.review_notes else {},
                     "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                     "dataset": {"filename": dataset.name, "bytes": dataset.stat().st_size,
                                 "sha256": file_hash(dataset)}})
    write_json(manifest_path, manifest)
    print(f"Completed {len(records)} Terra-refined examples. Dataset: {dataset}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

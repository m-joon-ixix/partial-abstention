"""Download and check the unmodified SQuAD 2.0 source splits from Hugging Face."""

import argparse
import hashlib
import json
import platform
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import snapshot_download


DATASET_ID = "rajpurkar/squad_v2"
REVISION = "3ffb306f725f7d2ce8394bc1873b24868140c412"
EXPECTED_ROWS = {"train": 130_319, "validation": 11_873}


def inspect_split(split, expected_rows):
    if len(split) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, found {len(split)}")
    ids = set()
    context_labels = defaultdict(lambda: [0, 0])
    answerable = 0
    mismatches = []
    for row in split:
        if row["id"] in ids:
            raise ValueError(f"Duplicate source ID: {row['id']}")
        ids.add(row["id"])
        answers = row["answers"]
        if len(answers["text"]) != len(answers["answer_start"]):
            raise ValueError(f"Unaligned answer annotations: {row['id']}")
        answerable += bool(answers["text"])
        context_labels[row["context"]][bool(answers["text"])] += 1
        for text, start in zip(answers["text"], answers["answer_start"]):
            if start < 0 or row["context"][start : start + len(text)] != text:
                mismatches.append({"id": row["id"], "answer_start": start, "text": text})
    return {
        "rows": len(split),
        "answerable": answerable,
        "unanswerable": len(split) - answerable,
        "unique_contexts": len(context_labels),
        "contexts_with_both_labels": sum(all(counts) for counts in context_labels.values()),
        "partial_pairs_without_reusing_questions": sum(
            min(counts) for counts in context_labels.values()
        ),
        "answer_span_mismatches": mismatches,
    }, ids, set(context_labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    # This repository is public and ungated. Do not send a cached user token.
    raw = Path(snapshot_download(
        repo_id=DATASET_ID,
        repo_type="dataset",
        revision=REVISION,
        allow_patterns=["README.md", "squad_v2/*.parquet"],
        local_dir=output / "raw",
        token=False,
        max_workers=2,
    ))
    data_files = {
        name: str(raw / "squad_v2" / f"{name}-00000-of-00001.parquet")
        for name in EXPECTED_ROWS
    }
    dataset = load_dataset("parquet", data_files=data_files, cache_dir=str(output / "cache"))
    manifest = {
        "dataset_id": DATASET_ID,
        "revision": REVISION,
        "source_url": f"https://huggingface.co/datasets/{DATASET_ID}/tree/{REVISION}",
        "license": "cc-by-sa-4.0",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("datasets", "huggingface-hub", "pyarrow")},
        "splits": {},
        "source_files": {},
    }
    split_ids = {}
    split_contexts = {}
    for name, expected in EXPECTED_ROWS.items():
        stats, split_ids[name], split_contexts[name] = inspect_split(dataset[name], expected)
        manifest["splits"][name] = stats
        print(f"{name}: {stats['rows']:,} rows, {stats['answerable']:,} answerable, "
              f"{stats['unanswerable']:,} unanswerable", flush=True)
    if split_ids["train"] & split_ids["validation"]:
        raise ValueError("Source question IDs overlap between train and validation")
    manifest["shared_contexts_between_splits"] = len(
        split_contexts["train"] & split_contexts["validation"]
    )
    for path in sorted(raw.rglob("*")):
        if path.is_file() and ".cache" not in path.relative_to(raw).parts:
            with path.open("rb") as source:
                checksum = hashlib.file_digest(source, "sha256").hexdigest()
            manifest["source_files"][str(path.relative_to(raw))] = {
                "bytes": path.stat().st_size, "sha256": checksum,
            }
    dataset.save_to_disk(str(output / "dataset"))
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved dataset: {output / 'dataset'}", flush=True)
    print(f"Saved provenance and validation: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()

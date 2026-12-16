"""Export on-policy DPO samples as a generation bundle for the team's Terra v3 judge.

The bundle has the layout evaluation/prepare_closed_judge_batches.py reads, so the
samples are judged exactly like every other model's answers (same rubric, judge, settings
and one response per call):

    BUNDLE/input.jsonl                                   gold rows of the sampled questions
    BUNDLE/outputs/<model>__<profile>-k<K>__naive/seed-0.jsonl   sample K of every question
    BUNDLE/export_manifest.json                          provenance

Each of the K samples is its own setup, so all K answers to one question land in the same judge
batch and stay paired in a partially judged run.

A sample whose response is character-for-character identical to an earlier sample of the same
question is not exported (the judge would receive the identical input). It is listed in
BUNDLE/duplicates.jsonl with the sample it copies, so that sample's judgment can be reused for it.
The prepare step lists these as "missing" for their setup; that is expected. Pass
--keep-duplicates to judge every sample.

With --only-samples (e.g. from training.dpo_labels unconfirmed) only the listed samples of
the listed questions are exported. Other samples with exactly the same text as a listed one are
recorded in duplicates.jsonl and share its judgment; the rest stay unjudged.

    python -m training.dpo_export SAMPLES_DIR --data SPLIT.jsonl --output BUNDLE \
        [--model qwen3-8b-sft] [--profile dpo-t1p095] [--keep-duplicates] \
        [--only-ids IDS.txt | --only-samples SAMPLES.jsonl]

Then follow docs/scoring_v3.md: prepare batches, judge, collect (and score) as usual.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def setup_name(model, profile, index):
    name = f"{model}__{profile}-k{index}__naive"
    if len(name.split("__")) != 3 or any(not part for part in name.split("__")):
        raise ValueError(f"Setup name must be <model>__<profile>__<prompt> without extra '__': {name}")
    return name


def duplicate_sources(samples):
    """Map sample_index -> index of the first earlier sample with the identical response."""
    first, sources = {}, {}
    for sample in samples:
        text = sample["response"]
        if text in first:
            sources[sample["sample_index"]] = first[text]
        else:
            first[text] = sample["sample_index"]
    return sources


def export(samples_dir, data_path, output, *, model="qwen3-8b-sft", profile="dpo-t1p095",
           skip_duplicates=True, only_ids=None, only_samples=None):
    """only_samples: {question id: [sample indices]}; implies only_ids = its keys."""
    samples_dir, output = Path(samples_dir), Path(output)
    records = []
    for path in sorted(samples_dir.glob("shard-*-of-*.jsonl")):
        records += read_jsonl(path)
    if not records:
        raise ValueError(f"No shard outputs in {samples_dir}")
    if only_samples is not None:
        if only_ids is not None:
            raise ValueError("Pass only_ids or only_samples, not both")
        only_ids = list(only_samples)
    if only_ids is not None:
        unknown = set(only_ids) - {r["id"] for r in records}
        if unknown:
            raise ValueError(f"{len(unknown)} requested ids were not sampled, e.g. {sorted(unknown)[0]}")
        records = [r for r in records if r["id"] in set(only_ids)]
    ids = [r["id"] for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate question ids across shards")
    run_ids = {r["run_id"] for r in records}
    counts = {r["num_samples"] for r in records}
    if len(counts) != 1 or any(len(r["samples"]) != r["num_samples"] for r in records):
        raise ValueError("Every question must have the same number of samples")
    k = counts.pop()
    gold = {row["id"]: row for row in read_jsonl(data_path)}
    missing = [i for i in ids if i not in gold]
    if missing:
        raise ValueError(f"{len(missing)} sampled ids are not in {data_path}, e.g. {missing[0]}")
    for record in records:
        if record["category"] != gold[record["id"]]["category"]:
            raise ValueError(f"Category mismatch for {record['id']}")
        for sample in record["samples"]:
            if not sample["response"].strip():
                raise ValueError(f"Empty response: {record['id']} sample {sample['sample_index']}")

    output.mkdir(parents=True, exist_ok=False)
    # Gold rows in dataset order, restricted to the sampled questions, unchanged.
    order = [row_id for row_id in gold if row_id in set(ids)]
    (output / "input.jsonl").write_text(
        "".join(json.dumps(gold[i], ensure_ascii=False) + "\n" for i in order), encoding="utf-8")
    by_id = {r["id"]: r for r in records}
    for record in records:
        if [s["sample_index"] for s in record["samples"]] != list(range(k)):
            raise ValueError(f"Samples out of order for {record['id']}")
    if only_samples is not None:
        for row_id, indices in only_samples.items():
            if not indices or any(not 0 <= i < k for i in indices) or len(set(indices)) != len(indices):
                raise ValueError(f"Bad sample indices for {row_id}: {indices}")
        sources = {}
        for row_id in order:
            listed = set(only_samples[row_id])
            text_of = {by_id[row_id]["samples"][i]["response"]: i for i in sorted(listed, reverse=True)}
            sources[row_id] = {s["sample_index"]: text_of[s["response"]] for s in by_id[row_id]["samples"]
                               if s["sample_index"] not in listed and s["response"] in text_of}
            if len(text_of) != len(listed):
                raise ValueError(f"Listed samples of {row_id} repeat a response")
        unjudged = {row_id: set(range(k)) - set(only_samples[row_id]) - set(sources[row_id]) for row_id in order}
    else:
        sources = {row_id: duplicate_sources(by_id[row_id]["samples"]) if skip_duplicates else {}
                   for row_id in order}
        unjudged = {row_id: set() for row_id in order}
    duplicates = [{"id": row_id, "sample_index": index, "same_as_sample_index": source,
                   "setup": setup_name(model, profile, index),
                   "same_as_setup": setup_name(model, profile, source)}
                  for row_id in order for index, source in sorted(sources[row_id].items())]
    (output / "duplicates.jsonl").write_text(
        "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in duplicates), encoding="utf-8")
    setups = []
    for index in range(k):
        name = setup_name(model, profile, index)
        setups.append(name)
        lines = []
        for row_id in order:
            record = by_id[row_id]
            sample = record["samples"][index]
            if index in sources[row_id] or index in unjudged[row_id]:
                continue
            lines.append(json.dumps({
                "id": row_id, "run_id": record["run_id"], "setup": name, "sample_index": index,
                "input": gold[row_id], "response": sample["response"],
                "finish_reason": sample["finish_reason"], "output_tokens": sample["output_tokens"],
            }, ensure_ascii=False) + "\n")
        path = output / "outputs" / name / "seed-0.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text("".join(lines), encoding="utf-8")
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "samples_dir": str(samples_dir.resolve()), "sample_run_ids": sorted(run_ids),
        "sample_files": {p.name: sha256_file(p) for p in sorted(samples_dir.glob("shard-*-of-*.jsonl"))},
        "data": str(Path(data_path).resolve()), "data_sha256": sha256_file(data_path),
        "only_ids": None if only_ids is None else {"count": len(set(only_ids)),
                                                    "sha256": hashlib.sha256("".join(sorted(set(only_ids))).encode()).hexdigest()},
        "questions": len(order), "samples_per_question": k, "samples": len(order) * k,
        "only_samples": None if only_samples is None else {
            "questions": len(only_samples), "samples": sum(len(v) for v in only_samples.values()),
            "sha256": hashlib.sha256(json.dumps(only_samples, sort_keys=True).encode()).hexdigest()},
        "skip_duplicates": skip_duplicates, "duplicates_skipped": len(duplicates),
        "unjudged_samples": sum(len(v) for v in unjudged.values()),
        "responses": len(order) * k - len(duplicates) - sum(len(v) for v in unjudged.values()), "setups": setups,
        "note": "Each setup is one sample index of the same on-policy sampling run, not a separate model.",
    }
    (output / "export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("samples_dir", type=Path)
    parser.add_argument("--data", type=Path, required=True, help="The split the samples came from")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="qwen3-8b-sft")
    parser.add_argument("--profile", default="dpo-t1p095")
    parser.add_argument("--only-ids", type=Path, help="Export only these question ids (one per line)")
    parser.add_argument("--only-samples", type=Path, help="Export only these samples: JSONL rows "
                        '{"id": ..., "sample_indices": [...]}, e.g. from training.dpo_labels unconfirmed')
    parser.add_argument("--keep-duplicates", action="store_true",
                        help="Judge identical responses to the same question separately")
    args = parser.parse_args()
    only_samples = None
    if args.only_samples is not None:
        rows = [json.loads(l) for l in args.only_samples.read_text().splitlines() if l.strip()]
        only_samples = {r["id"]: r["sample_indices"] for r in rows}
        if len(only_samples) != len(rows):
            raise SystemExit(f"Repeated question ids in {args.only_samples}")
    manifest = export(args.samples_dir, args.data, args.output, model=args.model, profile=args.profile,
                      skip_duplicates=not args.keep_duplicates,
                      only_ids=None if args.only_ids is None else
                      [line.strip() for line in args.only_ids.read_text().splitlines() if line.strip()],
                      only_samples=only_samples)
    print(f"Exported {manifest['questions']} questions x {manifest['samples_per_question']} samples "
          f"= {manifest['samples']} samples; {manifest['duplicates_skipped']} exact duplicates skipped; "
          f"{manifest['unjudged_samples']} not selected; "
          f"{manifest['responses']} responses to judge, in {args.output}")


if __name__ == "__main__":
    main()

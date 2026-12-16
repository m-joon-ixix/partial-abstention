"""Stage paired Terra v3 judging batches from a generation bundle (any models / prompts).

Works for any generation bundle (open or closed models), in the record format the judge worker reads:

  * setups are the bundle's answer files outputs/<model>__<profile>__<prompt>/seed-<rep>.jsonl
    (all of them, or --setups NAME ...); nothing is tied to particular model names
  * every response must belong to the same dataset record as the gold row (row["input"] == gold row)
  * a question a setup has no accepted response for (e.g. a rejected tool attempt) is skipped for
    that setup and listed in manifest.json "missing" -- it never breaks the pairing of the others
  * by default every gold question is judged; --sample-size/--sample-seed draws a seeded sample

All setups of one question go into the same batch, so a partially judged run stays paired.

  python -m evaluation.prepare_closed_judge_batches BUNDLE [--output DIR] [--questions-per-batch 20]
"""

import argparse
import hashlib
import json
import random
from pathlib import Path


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def case_record(setup, row, gold):
    return {"setup": setup, "run_id": row["run_id"], "id": row["id"],
            "response_sha256": hashlib.sha256(row["response"].encode()).hexdigest(),
            "context": gold["context"], "question": gold["question"],
            "subquestions": [{"index": j, "question": q["question"], "reference_answerable": q["answerable"],
                              "reference_answers": q["answers"]["text"]}
                             for j, q in enumerate(gold["subquestions"])],
            "response": row["response"]}


def load_setups(bundle, wanted, seed):
    files = sorted((bundle / "outputs").glob(f"*/seed-{seed}.jsonl"))
    setups = {p.parent.name: p for p in files if not wanted or p.parent.name in wanted}
    if wanted and set(wanted) - set(setups):
        raise SystemExit(f"Setups not found in the bundle: {sorted(set(wanted) - set(setups))}")
    if not setups:
        raise SystemExit(f"No answer files outputs/*/seed-{seed}.jsonl in {bundle}")
    for name in setups:
        if len(name.split("__")) != 3:
            raise SystemExit(f"Setup name must be <model>__<profile>__<prompt>: {name}")
    return setups


def prepare(bundle, output, *, setups=None, seed=0, questions_per_batch=20, sample_size=None, sample_seed=20261109):
    bundle = Path(bundle)
    gold = read_jsonl(bundle / "input.jsonl")
    ids = [g["id"] for g in gold]
    if len(set(ids)) != len(ids):
        raise ValueError("Gold data has duplicate ids")
    setups = load_setups(bundle, setups, seed)
    responses, missing = {}, {}
    gold_by_id = {g["id"]: g for g in gold}
    for name, path in setups.items():
        rows = {}
        for row in read_jsonl(path):
            if row["id"] in rows:
                raise ValueError(f"Duplicate id {row['id']} in {path}")
            ref = gold_by_id.get(row["id"])
            if ref is None or row["input"] != ref:
                raise ValueError(f"Response {row['id']} in {path} does not match the gold record")
            if not row["response"].strip():
                raise ValueError(f"Empty response {row['id']} in {path}")
            rows[row["id"]] = row
        responses[name] = rows
        missing[name] = [i for i in ids if i not in rows]
    positions = list(range(len(gold)))
    if sample_size is not None:
        if not 1 <= sample_size <= len(gold):
            raise ValueError("sample size must be between 1 and the number of questions")
        positions = sorted(random.Random(sample_seed).sample(positions, sample_size))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "batches").mkdir()
    batches, total = [], 0
    for start in range(0, len(positions), questions_per_batch):
        records = []
        for i in positions[start:start + questions_per_batch]:
            for name in sorted(setups):
                row = responses[name].get(gold[i]["id"])
                if row is not None:
                    records.append(case_record(name, row, gold[i]))
        if not records:
            continue
        content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        path = output / "batches" / f"batch-{len(batches):04}.jsonl"
        path.write_text(content, encoding="utf-8")
        batches.append({"name": path.name, "responses": len(records),
                        "sha256": hashlib.sha256(content.encode()).hexdigest()})
        total += len(records)
    selected = {gold[i]["id"] for i in positions}
    manifest = {"bundle": str(bundle.resolve()), "gold_sha256": hashlib.sha256((bundle / "input.jsonl").read_bytes()).hexdigest(),
                "sampling_frame": len(gold), "questions": len(positions),
                "selection": "all" if sample_size is None else {"sample_size": sample_size, "sample_seed": sample_seed},
                "selected_ids": [gold[i]["id"] for i in positions], "seed": seed,
                "setups": sorted(setups), "responses": total,
                "missing": {name: [i for i in miss if i in selected] for name, miss in missing.items()},
                "questions_per_batch": questions_per_batch, "batches": batches}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--output", type=Path, help="default: <bundle>/judge-v3/input")
    parser.add_argument("--setups", nargs="+")
    parser.add_argument("--seed", type=int, default=0, help="generation repetition (seed-N.jsonl)")
    parser.add_argument("--questions-per-batch", type=int, default=20)
    parser.add_argument("--sample-size", type=int)
    parser.add_argument("--sample-seed", type=int, default=20261109)
    args = parser.parse_args()
    if args.questions_per_batch < 1:
        parser.error("--questions-per-batch must be positive")
    manifest = prepare(args.bundle, args.output or args.bundle / "judge-v3" / "input", setups=args.setups,
                       seed=args.seed, questions_per_batch=args.questions_per_batch,
                       sample_size=args.sample_size, sample_seed=args.sample_seed)
    print(f"Prepared {len(manifest['batches'])} batches, {manifest['responses']} responses, "
          f"{manifest['questions']} questions x {len(manifest['setups'])} setups.")
    for name, miss in manifest["missing"].items():
        if miss:
            print(f"  {name}: {len(miss)} questions without a response (skipped, listed in manifest.json)")


if __name__ == "__main__":
    main()

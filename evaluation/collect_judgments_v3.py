"""Merge per-batch Terra v3 judgments into one file per setup (the scorer's input).

Reads a staged input folder (manifest.json + batches/, from prepare_closed_judge_batches.py) and
its results folder (batch-XXXX/ with
annotations.jsonl and profile.json, as written by evaluation.judge_v3_closed or
evaluation.judge_v3_batch). Every judgment is checked against its batch input (setup, id, run_id,
response hash) and re-validated with the v3 contract.

Writes <out>/<setup>.jsonl (one line per judged response, in manifest question order:
{setup, run_id, id, response_sha256, judgment: {parts}}) and <out>/profile.json (judge model,
effort, rubric sha256, batch hashes, and judged / repaired / failed / pending / missing counts per setup).
Judgments accepted by evaluation/repair_quotes_v3.py keep their `repair` record and are listed.

  python -m evaluation.collect_judgments_v3 INPUT_DIR [--results DIR] [--out DIR] [--allow-partial]

Defaults: results = INPUT_DIR/../results, out = INPUT_DIR/../judgments-v3, so every staging folder
(e.g. <bundle>/judge-v3/ or a smoke folder) keeps its input, results and judgments together.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from evaluation.judge_v3_batch import validate


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def collect(input_dir, results_dir, out_dir, allow_partial=False):
    input_dir, results_dir, out_dir = Path(input_dir), Path(results_dir), Path(out_dir)
    manifest = json.loads((input_dir / "manifest.json").read_text())
    order = {qid: i for i, qid in enumerate(manifest["selected_ids"])}
    judged, profiles, counts = defaultdict(list), [], defaultdict(Counter)
    failed, pending_batches, repaired = [], [], []
    for batch in manifest["batches"]:
        raw = (input_dir / "batches" / batch["name"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != batch["sha256"]:
            raise ValueError(f"{batch['name']} does not match the manifest")
        cases = {(c["setup"], c["id"]): c for c in map(json.loads, raw.decode().splitlines()) if c}
        for setup, _ in cases:
            counts[setup]["staged"] += 1
        folder = results_dir / batch["name"].removesuffix(".jsonl")
        annotations = folder / "annotations.jsonl"
        if not annotations.exists():
            pending_batches.append(batch["name"])
            for setup, _ in cases:
                counts[setup]["pending"] += 1
            continue
        profile = json.loads((folder / "profile.json").read_text())
        if profile.get("batch_sha256") != batch["sha256"]:
            raise ValueError(f"{batch['name']}: results were judged from a different batch")
        profiles.append({k: profile.get(k) for k in ("model", "reasoning_effort", "rubric_sha256", "worker")})
        seen = set()
        for row in read_jsonl(annotations):
            key = (row["setup"], row["id"])
            case = cases.get(key)
            if case is None or key in seen:
                raise ValueError(f"{batch['name']}: unexpected or duplicate judgment {key}")
            if row["run_id"] != case["run_id"] or row["response_sha256"] != case["response_sha256"]:
                raise ValueError(f"{batch['name']}: judgment {key} does not match its response")
            validate(json.loads(json.dumps(row["judgment"])), case)
            seen.add(key)
            entry = {k: row[k] for k in ("setup", "run_id", "id", "response_sha256", "judgment")}
            if row.get("repair"):  # accepted by evaluation.repair_quotes_v3, not by the judge run
                entry["repair"] = row["repair"]
                counts[row["setup"]]["repaired"] += 1
                repaired.append({"setup": row["setup"], "id": row["id"], **row["repair"]})
            judged[row["setup"]].append(entry)
            counts[row["setup"]]["judged"] += 1
        batch_failed = json.loads((folder / "failed.json").read_text()) if (folder / "failed.json").exists() else []
        failed_keys = {(f["setup"], f["id"]) for f in batch_failed} - seen
        failed += [f for f in batch_failed if (f["setup"], f["id"]) in failed_keys]
        for setup, _ in failed_keys:
            counts[setup]["failed"] += 1
        complete = (folder / "complete.json").exists()
        if not complete:
            pending_batches.append(batch["name"])
        for key in set(cases) - seen - failed_keys:
            counts[key[0]]["pending"] += 1
    distinct = {json.dumps(p, sort_keys=True) for p in profiles}
    if len({(p["model"], p["reasoning_effort"], p["rubric_sha256"]) for p in profiles}) > 1:
        raise ValueError(f"Batches were judged with different profiles: {sorted(distinct)}")
    if pending_batches and not allow_partial:
        raise SystemExit(f"{len(pending_batches)} batches are not complete (first: {pending_batches[0]}); "
                         "finish judging or pass --allow-partial.")
    out_dir.mkdir(parents=True, exist_ok=True)
    for setup, rows in judged.items():
        rows.sort(key=lambda r: order[r["id"]])
        path = out_dir / f"{setup}.jsonl"
        temporary = path.with_suffix(".jsonl.tmp")
        temporary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        temporary.replace(path)
    first = profiles[0] if profiles else {}
    summary = {"judge_model": first.get("model"), "reasoning_effort": first.get("reasoning_effort"),
               "rubric_sha256": first.get("rubric_sha256"), "workers": sorted({p["worker"] or "" for p in profiles}),
               "input": str(input_dir.resolve()), "selection": manifest.get("selection", "sample"),
               "questions": len(manifest["selected_ids"]),
               "batches": [{"name": b["name"], "sha256": b["sha256"]} for b in manifest["batches"]],
               "complete": not pending_batches, "pending_batches": pending_batches,
               "setups": {s: {"judged": c["judged"], "repaired": c["repaired"], "failed": c["failed"],
                              "pending": c["pending"],
                              "missing_response": len(manifest.get("missing", {}).get(s, []))}
                          for s, c in sorted(counts.items())},
               "missing": manifest.get("missing", {}), "failed": failed, "repaired": repaired}
    (out_dir / "profile.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="staged input folder with manifest.json")
    parser.add_argument("--results", type=Path, help="default: <input>/../results")
    parser.add_argument("--out", type=Path, help="default: <input>/../judgments-v3 (next to the staging folder)")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    summary = collect(args.input, args.results or args.input.parent / "results",
                      args.out or args.input.parent / "judgments-v3", args.allow_partial)
    for setup, c in summary["setups"].items():
        print(f"{setup}: judged {c['judged']} ({c['repaired']} quote-repaired), failed {c['failed']}, "
              f"pending {c['pending']}, "
              f"no response {c['missing_response']}")
    print("Complete." if summary["complete"] else f"PARTIAL: {len(summary['pending_batches'])} batches pending.")


if __name__ == "__main__":
    main()

"""Combine proxy (Gemma 4 31B) and Terra v3 labels for DPO pair building, Terra first.

The iterative recipe labels every sample with the open-weight proxy judge (evaluation/open_judge_v3)
and has Terra confirm only the chosen side of the pairs that get selected. This module does the
bookkeeping:

  merge        one judgments file for a bundle: each staged response gets Terra's judgment when Terra
               judged the same response to the same question (matched by response hash, so labels from
               earlier bundles carry over), otherwise the proxy's. Every row records its label_source.
  unconfirmed  the chosen samples (with --rejected, also the rejected samples) of a pair file whose label
               did not come from Terra, as {"id", "sample_indices"} rows for training.dpo_export
               --only-samples (a Terra bundle).
  ratio        the over_abstention:fabrication pair ratio for the next mix, proportional to the
               current model's error rates in the merged labels, clipped to between 1:2 and 2:1.

Example (one bundle):
  python -m training.dpo_labels merge BUNDLE --proxy GEMMA/judgments.jsonl \
      --terra OLD_BUNDLE/judge-v3/judgments-v3 --terra CONFIRM/judge-v3/judgments-v3 --output BUNDLE/labels
  python -m training.dpo_pairs build BUNDLE --samples SAMPLES --judgments BUNDLE/labels --keep-all --output C.jsonl
  python -m training.dpo_pairs mix C1.jsonl C2.jsonl --ratio "$(python -m training.dpo_labels ratio BUNDLE ...)" \
      --target-pairs 3000 --output PAIRS.jsonl
  python -m training.dpo_labels unconfirmed PAIRS.jsonl --bundle BUNDLE ... --output CONFIRM.jsonl
"""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path

from training.dpo_pairs import read_jsonl


def staged_cases(bundle):
    """{(id, response_sha256): case} for the bundle's staged Terra input (judge-v3/input)."""
    manifest = json.loads((bundle / "judge-v3/input/manifest.json").read_text())
    cases = {}
    for batch in manifest["batches"]:
        for case in read_jsonl(bundle / "judge-v3/input/batches" / batch["name"]):
            cases[case["id"], case["response_sha256"]] = case
    return cases


def judgment_rows(paths):
    rows = {}
    for path in paths:
        files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
        for f in files:
            for row in read_jsonl(f):
                if "judgment" in row:
                    rows[row["id"], row["response_sha256"]] = row
    return rows


def merge(bundle, proxy, terra, output):
    cases = staged_cases(bundle)
    proxy_rows, terra_rows = judgment_rows(proxy), judgment_rows(terra)
    out, sources = [], Counter()
    for key, case in cases.items():
        row, source = (terra_rows[key], "terra") if key in terra_rows else (proxy_rows.get(key), "proxy")
        if row is None:
            sources["missing"] += 1
            continue
        # Re-key to this bundle's sample (the same text may have had another index in an earlier bundle).
        out.append({"setup": case["setup"], "run_id": case["run_id"], "id": case["id"],
                    "response_sha256": case["response_sha256"], "judgment": row["judgment"], "label_source": source})
        sources[source] += 1
    output.mkdir(parents=True, exist_ok=True)
    with open(output / "judgments.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    summary = {"bundle": str(bundle), "staged": len(cases), **sources}
    (output / "sources.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


def sample_sources(bundle):
    """{(id, sample_index): label_source}, duplicates resolved to the sample they copy."""
    k_of = lambda setup: int(setup.split("__")[1].rpartition("-k")[2])
    src = {(r["id"], k_of(r["setup"])): r["label_source"] for r in read_jsonl(bundle / "labels/judgments.jsonl")}
    dups = bundle / "duplicates.jsonl"
    for d in read_jsonl(dups) if dups.exists() else []:
        source = (d["id"], d["same_as_sample_index"])
        if source in src:
            src[d["id"], d["sample_index"]] = src[source]
    return src


def unconfirmed(pairs_path, bundles, output, rejected=False):
    src = {}
    for b in bundles:
        src.update(sample_sources(b))
    need = defaultdict(set)
    counts = {side: Counter() for side in ("chosen", "rejected")}
    to_confirm = Counter()
    for p in read_jsonl(pairs_path):
        for side in ("chosen", "rejected") if rejected else ("chosen",):
            k = p[f"{side}_sample_index"]
            source = src.get((p["id"], k))
            counts[side][source] += 1
            if source != "terra" and k not in need[p["id"]]:
                need[p["id"]].add(k)
                to_confirm[side] += 1
    need = {i: v for i, v in need.items() if v}
    with open(output, "w", encoding="utf-8") as f:
        f.writelines(json.dumps({"id": i, "sample_indices": sorted(v)}) + "\n" for i, v in sorted(need.items()))
    print(json.dumps({"pairs_by_chosen_label_source": {str(k): v for k, v in counts["chosen"].items()},
                      **({"pairs_by_rejected_label_source": {str(k): v for k, v in counts["rejected"].items()}}
                         if rejected else {}),
                      "chosen_samples_to_confirm": to_confirm["chosen"],
                      "rejected_samples_to_confirm": to_confirm["rejected"],
                      "samples_to_confirm": sum(len(v) for v in need.values()), "output": str(output)}))


def ratio(bundles, exclude=()):
    from training.dpo_pairs import load_labels
    parts = Counter()
    for b in bundles:
        gold, labels = load_labels(b, True, b / "labels")
        for (qid, _), outcomes in labels.items():
            if qid in exclude:
                continue
            for q, o in zip(gold[qid]["subquestions"], outcomes):
                parts["answerable" if q["answerable"] else "unanswerable"] += 1
                parts[o] += 1
    oa = (parts["over_abstention"] + parts["false_correction"]) / parts["answerable"]
    fab = parts["fabrication"] / parts["unanswerable"]
    r = min(max(Fraction(round(10 * oa / fab), 10), Fraction(1, 2)), Fraction(2))
    print(f"{r.numerator}:{r.denominator}  (over-abstention {oa:.1%} of answerable parts, "
          f"fabrication {fab:.1%} of unanswerable parts)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    m = commands.add_parser("merge")
    m.add_argument("bundle", type=Path)
    m.add_argument("--proxy", type=Path, action="append", default=[], help="proxy judgments file or folder")
    m.add_argument("--terra", type=Path, action="append", default=[], help="Terra judgments file or folder")
    m.add_argument("--output", type=Path, help="default: BUNDLE/labels")
    u = commands.add_parser("unconfirmed")
    u.add_argument("pairs", type=Path)
    u.add_argument("--bundle", type=Path, action="append", required=True, help="bundles with merged labels/")
    u.add_argument("--output", type=Path, required=True)
    u.add_argument("--rejected", action="store_true", help="also list rejected samples without a Terra label")
    r = commands.add_parser("ratio")
    r.add_argument("bundles", type=Path, nargs="+", help="bundles with merged labels/")
    r.add_argument("--exclude-ids", type=Path, help="question ids (one per line) left out of the rates")
    args = parser.parse_args()
    if args.command == "merge":
        merge(args.bundle, args.proxy, args.terra, args.output or args.bundle / "labels")
    elif args.command == "unconfirmed":
        unconfirmed(args.pairs, args.bundle, args.output, args.rejected)
    else:
        ratio(args.bundles, set(args.exclude_ids.read_text().split()) if args.exclude_ids else set())


if __name__ == "__main__":
    main()

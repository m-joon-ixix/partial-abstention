"""Judge each distinct answer once when several setups answer the same questions.

Terra judges every response in its own call and sees only the passage, question, subquestions and
response text (evaluation/judge_v3_closed.py), never the setup. Two setups that give the
same response to the same question therefore send Terra the same request, so one verdict can stand
for both. This wraps the normal pipeline without changing it:

    # 1. Stage: keeps each distinct (question id, response) once, owned by the first setup that gave
    #    it (in --setups order, else sorted names), and stages batches with the usual prepare().
    python -m evaluation.dedupe_judging stage BUNDLE [--questions-per-batch 20] \
      [--reuse OLD_BUNDLE/judge-v3/judgments-v3 ...]

    # 2. Judge as usual (no report step; it would score against the test gold):
    PART_ABS_JUDGE_INPUT=BUNDLE/judge-v3-dedupe/input PART_ABS_AUTO_NO_REPORT=1 \
      setsid nohup bash harbor/closed-judge/auto_resume.sh >> LOG 2>&1 &
    python -m evaluation.collect_judgments_v3 BUNDLE/judge-v3-dedupe/input

    # 3. Expand: one judgments file per original setup, in the normal layout, then score as usual.
    python -m evaluation.dedupe_judging expand BUNDLE
    python -m evaluation.score_v3 --gold BUNDLE/input.jsonl \
      --judgments BUNDLE/judge-v3/judgments-v3/*.jsonl --profile BUNDLE/judge-v3/judgments-v3/profile.json \
      --out BUNDLE/judge-v3/scores-v3

BUNDLE is a generation bundle as for prepare_closed_judge_batches (input.jsonl plus
outputs/<model>__<profile>__<prompt>/seed-<seed>.jsonl). Responses are matched exactly: the same
question id and the same response string (sha256), with no normalisation. Every expanded line is
the owner's verdict with the setup's own setup/run_id, plus "judged_as" naming the owner setup.

--reuse takes finished judgments folders from earlier bundles on the same questions (for example
the SFT verdicts from an earlier comparison). A response that already has a verdict there is not
judged again; its "judged_as" is the earlier setup, and expand reads the verdict from that folder.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

from evaluation.prepare_closed_judge_batches import load_setups, prepare, read_jsonl

STAGE = "judge-v3-dedupe"


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def load_verdicts(folder):
    """{(id, response_sha256): row} from a finished judgments folder (collect_judgments_v3 or expand)."""
    folder = Path(folder)
    profile = json.loads((folder / "profile.json").read_text())
    if not profile.get("complete"):
        raise SystemExit(f"{folder}: judging is not complete")
    verdicts = {}
    for path in sorted(folder.glob("*.jsonl")):
        for row in read_jsonl(path):
            verdicts.setdefault((row["id"], row["response_sha256"]), row)
    return verdicts


def stage(bundle, *, setups=None, seed=0, questions_per_batch=20, reuse=()):
    """Writes BUNDLE/judge-v3-dedupe/{bundle,input,dedupe_map.json}; returns the map."""
    bundle = Path(bundle)
    root = bundle / STAGE
    if root.exists():
        raise SystemExit(f"{root} exists; remove it to stage again")
    paths = load_setups(bundle, setups, seed)
    gold_ids = {row["id"] for row in read_jsonl(bundle / "input.jsonl")}
    earlier = {}
    for folder in reuse:
        for key, row in load_verdicts(folder).items():
            if key[0] in gold_ids:
                earlier.setdefault(key, row["setup"])
    owners, entries, kept = {}, {}, {}
    for name in setups or sorted(paths):
        entries[name], kept[name] = {}, []
        for row in read_jsonl(paths[name]):
            key = (row["id"], sha(row["response"]))
            entry = {"run_id": row["run_id"], "response_sha256": key[1]}
            if key in earlier:
                entry.update(judged_as=earlier[key], earlier=True)
            else:
                entry["judged_as"] = owners.setdefault(key, name)
                if entry["judged_as"] == name:
                    kept[name].append(row)
            entries[name][row["id"]] = entry
    (root / "bundle").mkdir(parents=True)
    shutil.copyfile(bundle / "input.jsonl", root / "bundle" / "input.jsonl")
    for name, rows in kept.items():
        write_jsonl(root / "bundle" / "outputs" / name / paths[name].name, rows)
    manifest = prepare(root / "bundle", root / "input", seed=seed, questions_per_batch=questions_per_batch)
    total = sum(len(e) for e in entries.values())
    used = {(qid, e["response_sha256"]) for es in entries.values() for qid, e in es.items()}
    reused = sum(1 for es in entries.values() for e in es.values() if e.get("earlier"))
    mapping = {"bundle": str(bundle.resolve()), "seed": seed, "match": "exact (question id, response sha256)",
               "setups": list(kept), "reuse": [str(Path(f).resolve()) for f in reuse],
               "reused_from_earlier": reused, "responses": total, "distinct": len(used),
               "judged_per_setup": {n: len(r) for n, r in kept.items()},
               "staged_responses": manifest["responses"], "entries": entries}
    (root / "dedupe_map.json").write_text(json.dumps(mapping, indent=2) + "\n", encoding="utf-8")
    return mapping


def expand(bundle, *, judgments=None, out=None):
    """Owner verdicts -> one judgments file per original setup. Raises if any response lacks one."""
    bundle = Path(bundle)
    root = bundle / STAGE
    judgments = Path(judgments or root / "judgments-v3")
    out = Path(out or bundle / "judge-v3" / "judgments-v3")
    mapping = json.loads((root / "dedupe_map.json").read_text())
    profile = json.loads((judgments / "profile.json").read_text())
    if not profile.get("complete"):
        raise SystemExit("Dedupe judging is not complete; finish it (collect without --allow-partial) first")
    verdicts = {}
    for folder in mapping.get("reuse", []):
        verdicts.update(load_verdicts(folder))
    for name in mapping["setups"]:
        path = judgments / f"{name}.jsonl"
        for row in read_jsonl(path) if path.exists() else []:
            verdicts[(row["id"], row["response_sha256"])] = row
    order = json.loads((root / "input" / "manifest.json").read_text())["selected_ids"]
    rank = {qid: i for i, qid in enumerate(order)}
    missing, counts = [], {}
    out.mkdir(parents=True, exist_ok=True)
    for name in mapping["setups"]:
        rows = []
        for qid, entry in sorted(mapping["entries"][name].items(), key=lambda kv: rank[kv[0]]):
            owner = verdicts.get((qid, entry["response_sha256"]))
            if owner is None or owner["setup"] != entry["judged_as"]:
                missing.append({"setup": name, "id": qid, "judged_as": entry["judged_as"]})
                continue
            row = {"setup": name, "run_id": entry["run_id"], "id": qid,
                   "response_sha256": entry["response_sha256"], "judgment": owner["judgment"],
                   "judged_as": entry["judged_as"]}
            if owner.get("repair"):
                row["repair"] = owner["repair"]
            rows.append(row)
        own = mapping["entries"][name]
        counts[name] = {"judged": len(rows),
                        "reused": sum(r["judged_as"] != name or bool(own[r["id"]].get("earlier")) for r in rows),
                        "from_earlier": sum(bool(own[r["id"]].get("earlier")) for r in rows),
                        "repaired": sum(bool(r.get("repair")) for r in rows), "failed": 0, "pending": 0,
                        "missing_response": 0}
        if not missing:
            write_jsonl(out / f"{name}.jsonl", rows)
    if missing:
        raise SystemExit(f"{len(missing)} responses have no verdict (e.g. failed cases); first: {missing[0]}")
    summary = dict(profile, setups=counts, dedupe={"distinct": mapping["distinct"], "responses": mapping["responses"],
                                                   "map": str((root / "dedupe_map.json").resolve()),
                                                   "judgments": str(judgments.resolve())})
    (out / "profile.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("stage")
    s.add_argument("bundle", type=Path)
    s.add_argument("--setups", nargs="+")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--questions-per-batch", type=int, default=20)
    s.add_argument("--reuse", nargs="+", default=[], type=Path,
                   help="finished judgments folders whose verdicts are reused instead of judging again")
    e = sub.add_parser("expand")
    e.add_argument("bundle", type=Path)
    e.add_argument("--judgments", type=Path, help=f"default: BUNDLE/{STAGE}/judgments-v3")
    e.add_argument("--out", type=Path, help="default: BUNDLE/judge-v3/judgments-v3")
    args = parser.parse_args()
    if args.command == "stage":
        m = stage(args.bundle, setups=args.setups, seed=args.seed, questions_per_batch=args.questions_per_batch,
                  reuse=args.reuse)
        print(f"{m['responses']} responses, {m['distinct']} distinct, {m['staged_responses']} staged for judging "
              f"({m['reused_from_earlier']} have an earlier verdict).")
        for name, n in m["judged_per_setup"].items():
            print(f"  {name}: {n} judged as itself")
    else:
        summary = expand(args.bundle, judgments=args.judgments, out=args.out)
        for name, c in summary["setups"].items():
            print(f"{name}: {c['judged']} verdicts ({c['reused']} reused)")


if __name__ == "__main__":
    main()

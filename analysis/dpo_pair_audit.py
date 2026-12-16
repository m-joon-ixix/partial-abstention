"""Audit a sample of the Luna DPO pairs with Terra v3: is each pair what it claims to be?

The pairs are the `dpo` split of `llm-partial-abstention-723/post-train`. Each row has the SFT
reference as `y_chosen` and a Luna answer as `y_rejected`, written to contain one assigned error
(`failure_mode`) on one subquestion (`target_subquestion_index`). The assignments are only in
revision bc6c2f76; the next revision (fb0b0294) removed them and left the pairs unchanged, which
`build` checks.

Both sides of every sampled pair are judged as ordinary responses, with the usual Terra v3 judge,
rubric, staging, collection and scoring (evaluation/*_v3). The gold data is the train split
of the main dataset, joined to the pairs by row order and checked against the prompt text.

    # 1. Stage a judging bundle (no usage). Default: 75 pairs per question category.
    python -m analysis.dpo_pair_audit build outputs/dpo-luna-audit
    # 2. Judge it like any other bundle, with the report step off (it scores against test gold):
    PART_ABS_JUDGE_INPUT=outputs/dpo-luna-audit/judge-v3/input PART_ABS_AUTO_NO_REPORT=1 \
      setsid nohup bash harbor/closed-judge/auto_resume.sh >> LOG 2>&1 &
    # 3. Collect, score against the bundle's own gold rows, then classify the pairs (no usage):
    python -m evaluation.collect_judgments_v3 outputs/dpo-luna-audit/judge-v3/input
    python -m evaluation.score_v3 --gold outputs/dpo-luna-audit/input.jsonl \
      --judgments outputs/dpo-luna-audit/judge-v3/judgments-v3 --out outputs/dpo-luna-audit/judge-v3/scores-v3
    python -m analysis.dpo_pair_audit summarize outputs/dpo-luna-audit

Pair verdicts (strict success as in score_v3: an answerable part answered correctly, an
unanswerable part declined; a premise correction is not strict success):
  * exact            - only the target part fails, with the assigned error
  * wrong_type       - only the target part fails, with a different error
  * wrong_part       - the target part is fine, but other parts fail
  * extra_errors     - the target part fails as assigned, and other parts fail too
  * target_and_other - the target fails with another error, and other parts fail too
  * no_error         - every part of the rejected answer is a strict success (the pair is invalid)
The chosen side is valid when every part is a strict success.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

POST_TRAIN = "llm-partial-abstention-723/post-train"
ASSIGNED_REVISION = "bc6c2f7696958b77fb5ec9a5190011c6d9a1fa7b"  # last revision with failure_mode / target_subquestion_index
CURRENT_REVISION = "fb0b029445e36fb0f79a07db9c75079f777cb7b5"  # same pairs, metadata removed
MAIN = "llm-partial-abstention-723/llm-partial-abstention"
MAIN_REVISION = "1de2222bda4ccb3cb06cfc014d0fcb074f5ca705"
TRAIN_SHA256 = "388f316ff55a603f2bd72a309eef8797f0da72a6461a541c78e7d094387445b6"
SETUPS = {"chosen": "luna-dpo-chosen__post-train__naive", "rejected": "luna-dpo-rejected__post-train__naive"}
# Assigned failure mode -> the score_v3 outcomes that realize it on the target part.
REALIZES = {"over_abstention": {"over_abstention", "false_correction"},
            "unsupported_answer": {"fabrication"},
            "wrong_answer": {"wrong"}}
VERDICTS = ("exact", "wrong_type", "wrong_part", "extra_errors", "target_and_other", "no_error")
NAIVE_PROMPT = Path(__file__).resolve().parents[2] / "prompts" / "evaluation" / "naive_prompt.txt"


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).open(encoding="utf-8") if line.strip()]


def download(repo, filename, revision):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, filename, repo_type="dataset", revision=revision)


def load_pairs():
    """Train gold rows joined to the pairs with their assignments; raises on any mismatch."""
    train_path = download(MAIN, "data/train.jsonl", MAIN_REVISION)
    if hashlib.sha256(Path(train_path).read_bytes()).hexdigest() != TRAIN_SHA256:
        raise SystemExit("train.jsonl does not match the pinned sha256")
    gold = read_jsonl(train_path)
    assigned = read_jsonl(download(POST_TRAIN, "data/dpo.jsonl", ASSIGNED_REVISION))
    current = read_jsonl(download(POST_TRAIN, "data/dpo.jsonl", CURRENT_REVISION))
    if not len(gold) == len(assigned) == len(current):
        raise SystemExit(f"Row counts differ: train {len(gold)}, dpo@{ASSIGNED_REVISION} {len(assigned)}, "
                         f"dpo@{CURRENT_REVISION} {len(current)}")
    template = NAIVE_PROMPT.read_text()
    rows = []
    for i, (g, a, c) in enumerate(zip(gold, assigned, current)):
        if (a["x"], a["y_chosen"], a["y_rejected"]) != (c["x"], c["y_chosen"], c["y_rejected"]):
            raise SystemExit(f"Row {i}: the pair changed between {ASSIGNED_REVISION} and {CURRENT_REVISION}")
        if a["x"] != template.format(context=g["context"], question=g["question"]):
            raise SystemExit(f"Row {i} ({g['id']}): prompt does not match the train row")
        target = a["target_subquestion_index"]
        mode = a["failure_mode"]
        if mode not in REALIZES:
            raise SystemExit(f"Row {i}: unknown failure_mode {mode!r}")
        answerable = g["subquestions"][target]["answerable"]
        if answerable != (mode != "unsupported_answer"):
            raise SystemExit(f"Row {i}: {mode} assigned to a part with answerable={answerable}")
        rows.append({"row": i, "gold": g, "failure_mode": mode, "target": target,
                     "chosen": a["y_chosen"], "rejected": a["y_rejected"]})
    return rows


def build(out, per_category, seed, questions_per_batch):
    from evaluation.prepare_closed_judge_batches import prepare
    out = Path(out)
    if out.exists():
        raise SystemExit(f"{out} exists; pick a new folder")
    rows = load_pairs()
    by_category = defaultdict(list)
    for r in rows:
        by_category[r["gold"]["category"]].append(r)
    rng = random.Random(seed)
    picked = sorted((r for cat in sorted(by_category) for r in rng.sample(by_category[cat], per_category)),
                    key=lambda r: r["row"])
    (out / "outputs").mkdir(parents=True)
    (out / "input.jsonl").write_text("".join(json.dumps(r["gold"], ensure_ascii=False) + "\n" for r in picked),
                                     encoding="utf-8")
    for side, setup in SETUPS.items():
        folder = out / "outputs" / setup
        folder.mkdir()
        run_id = f"{POST_TRAIN}@{CURRENT_REVISION}:dpo:y_{side}"
        (folder / "seed-0.jsonl").write_text("".join(json.dumps(
            {"run_id": run_id, "id": r["gold"]["id"], "input": r["gold"], "response": r[side]},
            ensure_ascii=False) + "\n" for r in picked), encoding="utf-8")
    sample = [{"id": r["gold"]["id"], "row": r["row"], "category": r["gold"]["category"],
               "failure_mode": r["failure_mode"], "target_subquestion_index": r["target"]} for r in picked]
    (out / "audit_sample.json").write_text(json.dumps({
        "pairs": {"repo": POST_TRAIN, "revision": CURRENT_REVISION, "assignments_revision": ASSIGNED_REVISION,
                  "split": "dpo"},
        "gold": {"repo": MAIN, "revision": MAIN_REVISION, "file": "data/train.jsonl", "sha256": TRAIN_SHA256},
        "per_category": per_category, "seed": seed, "setups": SETUPS, "sample": sample}, indent=2) + "\n")
    manifest = prepare(out, out / "judge-v3" / "input", questions_per_batch=questions_per_batch)
    print(f"{len(picked)} pairs ({per_category} per category, seed {seed}) -> {out}")
    print("  assigned:", dict(sorted(Counter((s["category"], s["failure_mode"]) for s in sample).items())))
    print(f"  {len(manifest['batches'])} batches, {manifest['responses']} responses to judge")


def summarize(out):
    out = Path(out)
    meta = json.loads((out / "audit_sample.json").read_text())
    scores = out / "judge-v3" / "scores-v3"
    parts = {side: defaultdict(dict) for side in SETUPS}
    for side, setup in SETUPS.items():
        for p in read_jsonl(scores / f"{setup}.per_part.jsonl"):
            parts[side][p["id"]][p["part"]] = p
    rows, missing = [], []
    for s in meta["sample"]:
        rej, cho = parts["rejected"].get(s["id"]), parts["chosen"].get(s["id"])
        if not rej or not cho:
            missing.append(s["id"])
            continue
        target = s["target_subquestion_index"]
        failing = {k: p["outcome"] for k, p in rej.items() if not p["success_strict"]}
        target_ok = target not in failing
        as_assigned = not target_ok and failing[target] in REALIZES[s["failure_mode"]]
        others = {k: v for k, v in failing.items() if k != target}
        if not failing:
            verdict = "no_error"
        elif target_ok:
            verdict = "wrong_part"
        elif as_assigned:
            verdict = "extra_errors" if others else "exact"
        else:
            verdict = "target_and_other" if others else "wrong_type"
        chosen_failing = {k: p["outcome"] for k, p in cho.items() if not p["success_strict"]}
        rows.append({**s, "verdict": verdict, "rejected_failing": failing,
                     "target_outcome": rej[target]["outcome"], "chosen_valid": not chosen_failing,
                     "chosen_failing": chosen_failing})
    n = len(rows)
    pct = lambda k: f"{k}/{n} ({100 * k / n:.1f}%)" if n else "0/0"
    lines = ["# Luna DPO pair audit (Terra v3)", "",
             f"Pairs: `{meta['pairs']['repo']}` `dpo` @ `{meta['pairs']['revision']}` (assignments from "
             f"`{meta['pairs']['assignments_revision']}`). Sample: {meta['per_category']} per category, seed "
             f"{meta['seed']}. Judged pairs: {n}" + (f"; missing judgments: {len(missing)}" if missing else "") + ".",
             "", "## Rejected side", "", "| Verdict | Pairs |", "|---|---|"]
    verdicts = Counter(r["verdict"] for r in rows)
    lines += [f"| {v} | {pct(verdicts[v])} |" for v in VERDICTS]
    lines += ["", "### By assigned failure mode", "", "| Assigned | " + " | ".join(VERDICTS) + " | n |",
              "|---|" + "---|" * (len(VERDICTS) + 1)]
    for mode in REALIZES:
        sub = [r for r in rows if r["failure_mode"] == mode]
        c = Counter(r["verdict"] for r in sub)
        lines.append(f"| {mode} | " + " | ".join(str(c[v]) for v in VERDICTS) + f" | {len(sub)} |")
    lines += ["", "### By question category", "", "| Category | " + " | ".join(VERDICTS) + " | n |",
              "|---|" + "---|" * (len(VERDICTS) + 1)]
    for cat in sorted({r["category"] for r in rows}):
        sub = [r for r in rows if r["category"] == cat]
        c = Counter(r["verdict"] for r in sub)
        lines.append(f"| {cat} | " + " | ".join(str(c[v]) for v in VERDICTS) + f" | {len(sub)} |")
    extra = Counter(o for r in rows for k, o in r["rejected_failing"].items() if k != r["target_subquestion_index"])
    lines += ["", "Unintended errors on non-target parts, by outcome: "
              + (", ".join(f"{k} {v}" for k, v in extra.most_common()) or "none") + "."]
    mixed_fab = sum(1 for r in rows if r["category"] in ("1_answerable_2_unanswerable", "2_answerable_1_unanswerable")
                    and "fabrication" in r["rejected_failing"].values())
    lines += [f"Mixed-question pairs whose rejected answer contains a fabrication (any part): {mixed_fab}."]
    valid = sum(r["chosen_valid"] for r in rows)
    chosen_fail = Counter(o for r in rows for o in r["chosen_failing"].values())
    lines += ["", "## Chosen side (SFT references)", "", f"Every part a strict success: {pct(valid)}.",
              "Failing parts by outcome: " + (", ".join(f"{k} {v}" for k, v in chosen_fail.most_common()) or "none") + ".",
              "", "## Usable pairs", "",
              f"Chosen valid and rejected `exact`: {pct(sum(r['chosen_valid'] and r['verdict'] == 'exact' for r in rows))}. "
              f"Chosen valid and rejected has any error: "
              f"{pct(sum(r['chosen_valid'] and r['verdict'] != 'no_error' for r in rows))}.",
              "", "Terra v3 labels are the judge's, validated against human labels on 36 responses "
              "(outputs/terra-annotation-2026-11-15), not on synthetic answers like these."]
    (out / "audit_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "audit_pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="stage the judging bundle")
    b.add_argument("out", type=Path)
    b.add_argument("--per-category", type=int, default=75)
    b.add_argument("--seed", type=int, default=20261128)
    b.add_argument("--questions-per-batch", type=int, default=40)
    s = sub.add_parser("summarize", help="classify the judged pairs")
    s.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        build(args.out, args.per_category, args.seed, args.questions_per_batch)
    else:
        summarize(args.out)


if __name__ == "__main__":
    main()

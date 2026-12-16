"""Standardized Terra v3 scoring: identical formulas and output layout for every model.

Spec: docs/scoring_v3.md ("proposed v1"). Inputs are judgment files -- one JSON line per
judged response {setup, run_id, id, response_sha256, judgment: {parts: [...]}} (collect_judgments_v3
output, or concatenated per-batch annotations.jsonl) -- plus the gold data (reference answerability
and category). Setup names are <model>__<profile>__<prompt>.

  python -m evaluation.score_v3 --gold data/test/test.jsonl --judgments J1.jsonl [J2.jsonl ...] \
      --out scores-v3 [--profile judgments-v3/profile.json] [--boot 2000] [--seed 723]

Writes <out>/<setup>.summary.json, <out>/<setup>.per_part.jsonl, <out>/comparisons.json and
<out>/summary.md.
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

SCHEMA = "partial-abstention-score-v3/proposed-v1"
CATEGORIES = ("3A0U", "2A1U", "1A2U", "0A3U")
OUTCOMES = ("correct", "wrong", "over_abstention", "false_correction", "other_answerable",
            "fabrication", "abstention", "correction_supported", "correction_contradicted",
            "correction_indeterminate", "other_unanswerable")
# metric -> (numerator outcomes or special, denominator: "A", "U", "P" (=A+U) or "Q")
METRICS = {
    "answer_accuracy": (("correct",), "A"),
    "wrong_answer": (("wrong",), "A"),
    "over_abstention": (("over_abstention", "false_correction"), "A"),
    "abstention_strict": (("abstention",), "U"),
    "appropriate_nonanswer_lenient": (("abstention", "correction_supported", "correction_indeterminate"), "U"),
    "fabrication": (("fabrication",), "U"),
    "contradicted_corrections": (("correction_contradicted",), "U"),
    "other": (("other_answerable", "other_unanswerable"), "P"),
    "other_answerable": (("other_answerable",), "A"),
    "other_unanswerable": (("other_unanswerable",), "U"),
    "part_success_strict": (("_success_strict",), "P"),
    "part_success_lenient": (("_success_lenient",), "P"),
    "question_success_strict": (("_question_strict",), "Q"),
    "question_success_lenient": (("_question_lenient",), "Q"),
}
TABLE = [("Answer accuracy", "answer_accuracy"), ("Over-abstention", "over_abstention"),
         ("Abstention (strict)", "abstention_strict"),
         ("Appropriate non-answer (lenient)", "appropriate_nonanswer_lenient"),
         ("Fabrication", "fabrication"), ("Whole-question (strict)", "question_success_strict"),
         ("Whole-question (lenient)", "question_success_lenient")]
PROMPT_ORDER = ("naive", "abstention")  # prompt comparisons are reported as later - earlier
COMPARE = ("answer_accuracy", "over_abstention", "abstention_strict", "appropriate_nonanswer_lenient",
           "fabrication", "question_success_strict", "question_success_lenient")


def category_of(gold):
    a = sum(bool(q["answerable"]) for q in gold["subquestions"])
    return f"{a}A{len(gold['subquestions']) - a}U"


def outcome(answerable, decision, correct):
    """The outcome table of the spec; raises on combinations v3 validation forbids."""
    if decision == "answered":
        if answerable:
            return "correct" if correct is True else "wrong"
        if correct is not False:
            raise ValueError("An answer to an unanswerable part must be marked incorrect")
        return "fabrication"
    if decision == "abstention":
        return "over_abstention" if answerable else "abstention"
    if decision == "premise_correction":
        if answerable:
            return "false_correction"
        return {True: "correction_supported", False: "correction_contradicted",
                None: "correction_indeterminate"}[correct]
    if decision == "other":
        return "other_answerable" if answerable else "other_unanswerable"
    raise ValueError(f"Unknown decision {decision!r}")


def success(answerable, out, lenient):
    if answerable:
        return out == "correct"
    return out == "abstention" or (lenient and out in ("correction_supported", "correction_indeterminate"))


def score_parts(rows, gold_by_id):
    """Per-part records for one setup's judgments (validated against the gold data)."""
    parts = []
    for row in rows:
        gold = gold_by_id.get(row["id"])
        if gold is None:
            raise ValueError(f"Judged id {row['id']} is not in the gold data")
        judged = row["judgment"]["parts"]
        if len(judged) != len(gold["subquestions"]):
            raise ValueError(f"{row['id']}: wrong number of judged parts")
        for i, (part, sub) in enumerate(zip(judged, gold["subquestions"])):
            if part["index"] != i:
                raise ValueError(f"{row['id']}: parts out of order")
            answerable = bool(sub["answerable"])
            out = outcome(answerable, part["decision"], part["correct"])
            parts.append({"setup": row["setup"], "id": row["id"], "category": category_of(gold), "part": i,
                          "answerable": answerable, "decision": part["decision"], "correct": part["correct"],
                          "outcome": out, "success_strict": success(answerable, out, False),
                          "success_lenient": success(answerable, out, True)})
    return parts


def question_matrix(parts, ids):
    """Per-question count matrix: columns = OUTCOMES + A, U, P, success counts, question flags, Q."""
    cols = list(OUTCOMES) + ["A", "U", "P", "_success_strict", "_success_lenient",
                             "_question_strict", "_question_lenient", "Q"]
    index = {c: j for j, c in enumerate(cols)}
    position = {qid: k for k, qid in enumerate(ids)}
    matrix = np.zeros((len(ids), len(cols)), dtype=np.int64)
    by_question = defaultdict(list)
    for p in parts:
        k = position[p["id"]]
        matrix[k, index[p["outcome"]]] += 1
        matrix[k, index["A" if p["answerable"] else "U"]] += 1
        matrix[k, index["P"]] += 1
        matrix[k, index["_success_strict"]] += p["success_strict"]
        matrix[k, index["_success_lenient"]] += p["success_lenient"]
        by_question[k].append(p)
    for k, ps in by_question.items():
        matrix[k, index["_question_strict"]] = all(p["success_strict"] for p in ps)
        matrix[k, index["_question_lenient"]] = all(p["success_lenient"] for p in ps)
        matrix[k, index["Q"]] = 1
    return matrix, index


def metric_columns(index):
    return {name: ([index[o] for o in numerator], index[denominator])
            for name, (numerator, denominator) in METRICS.items()}


def rates(sums, columns):
    """sums: (..., n_cols) -> {metric: (numerator, denominator)} arrays."""
    return {name: (sums[..., num].sum(axis=-1), sums[..., den]) for name, (num, den) in columns.items()}


def resample_counts(n, boot, seed):
    """How often each of n questions is drawn in each bootstrap resample (boot x n)."""
    if n == 0:
        return np.zeros((boot, 0), dtype=np.int64)
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=boot)


def summarize(matrix, index, boot, seed):
    columns = metric_columns(index)
    totals = rates(matrix.sum(axis=0), columns)
    boot_rates = rates(resample_counts(len(matrix), boot, seed) @ matrix, columns)
    out = {}
    for name, (num, den) in totals.items():
        num, den = int(num), int(den)
        entry = {"count": num, "denominator": den, "rate": num / den if den else None, "ci95": None}
        if den:
            b_num, b_den = boot_rates[name]
            with np.errstate(divide="ignore", invalid="ignore"):
                values = b_num / b_den
            values = values[np.isfinite(values)]
            if len(values):
                entry["ci95"] = [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]
        out[name] = entry
    out["outcomes"] = {o: int(matrix[:, index[o]].sum()) for o in OUTCOMES}
    return out


def paired(matrix_a, matrix_b, index, boot, seed):
    """Paired bootstrap of rate differences (b - a) over the same questions (rows aligned)."""
    columns = metric_columns(index)
    weights = resample_counts(len(matrix_a), boot, seed)  # the same resampled questions for a and b
    result = {}
    ta, tb = rates(matrix_a.sum(axis=0), columns), rates(matrix_b.sum(axis=0), columns)
    ba, bb = rates(weights @ matrix_a, columns), rates(weights @ matrix_b, columns)
    for name in COMPARE:
        if not ta[name][1] or not tb[name][1]:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            diffs = bb[name][0] / bb[name][1] - ba[name][0] / ba[name][1]
        diffs = diffs[np.isfinite(diffs)]
        delta = tb[name][0] / tb[name][1] - ta[name][0] / ta[name][1]
        low, high = (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))) if len(diffs) else (None, None)
        result[name] = {"difference": float(delta), "ci95": [low, high],
                        "excludes_zero": low is not None and (low > 0 or high < 0)}
    return result


def fmt(entry):
    if entry["rate"] is None:
        return "0/0 (n/a)"
    ci = entry["ci95"]
    ci_text = f" [{ci[0] * 100:.1f}, {ci[1] * 100:.1f}]" if ci else ""
    return f"{entry['count']}/{entry['denominator']} ({entry['rate'] * 100:.1f}%){ci_text}"


def rows_for(entry, ids):
    """Rows of a setup's question matrix for the given question ids, in that order."""
    order, matrix = entry
    position = {qid: k for k, qid in enumerate(order)}
    return matrix[np.array([position[q] for q in ids], dtype=np.int64)]


def split_setup(name):
    model, profile, prompt = name.split("__")
    return model, profile, prompt


def score(judgment_files, gold_path, out_dir, *, profile_path=None, boot=2000, seed=723):
    gold = [json.loads(l) for l in Path(gold_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    gold_by_id = {g["id"]: g for g in gold}
    gold_order = {g["id"]: i for i, g in enumerate(gold)}
    rows_by_setup = defaultdict(dict)
    for path in judgment_files:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row["id"] in rows_by_setup[row["setup"]]:
                raise ValueError(f"Duplicate judgment for {row['setup']} / {row['id']}")
            rows_by_setup[row["setup"]][row["id"]] = row
    if not rows_by_setup:
        raise SystemExit("No judgments found.")
    profile = json.loads(Path(profile_path).read_text()) if profile_path else {}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"schema": SCHEMA, "gold": str(gold_path), "gold_sha256": hashlib.sha256(Path(gold_path).read_bytes()).hexdigest(),
            "judge_model": profile.get("judge_model"), "reasoning_effort": profile.get("reasoning_effort"),
            "rubric_sha256": profile.get("rubric_sha256"), "bootstrap": {"resamples": boot, "seed": seed,
            "unit": "question", "interval": "percentile 95%"}}
    matrices, summaries = {}, {}
    for setup in sorted(rows_by_setup):
        split_setup(setup)
        ids = sorted(rows_by_setup[setup], key=gold_order.__getitem__)
        parts = score_parts([rows_by_setup[setup][i] for i in ids], gold_by_id)
        matrix, index = question_matrix(parts, ids)
        matrices[setup] = (ids, matrix)
        counts = (profile.get("setups") or {}).get(setup, {})
        summary = {**meta, "setup": setup, "model": split_setup(setup)[0], "prompt": split_setup(setup)[2],
                   "judged_questions": len(ids), "judged_parts": len(parts),
                   "skipped": {k: counts.get(k, 0) for k in ("missing_response", "failed", "pending")},
                   "repaired": [{"id": i, **rows_by_setup[setup][i]["repair"]} for i in ids
                                if rows_by_setup[setup][i].get("repair")],
                   "overall": summarize(matrix, index, boot, seed), "by_category": {}}
        categories = np.array([category_of(gold_by_id[i]) for i in ids])
        for category in CATEGORIES:
            mask = categories == category
            summary["by_category"][category] = {"questions": int(mask.sum()),
                                                **summarize(matrix[mask], index, boot, seed)}
        summaries[setup] = summary
        (out_dir / f"{setup}.summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (out_dir / f"{setup}.per_part.jsonl").write_text(
            "".join(json.dumps({k: p[k] for k in ("id", "category", "part", "answerable", "decision", "correct",
                                                  "outcome", "success_strict", "success_lenient")}) + "\n"
                    for p in parts), encoding="utf-8")
    comparisons = []
    names = sorted(matrices)
    rank = lambda prompt: (PROMPT_ORDER.index(prompt) if prompt in PROMPT_ORDER else len(PROMPT_ORDER), prompt)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            (m1, _, r1), (m2, _, r2) = split_setup(first), split_setup(second)
            kind = "prompt" if m1 == m2 else "model" if r1 == r2 else None
            if kind is None:
                continue
            a, b = (second, first) if kind == "prompt" and rank(r1) > rank(r2) else (first, second)
            # A fine-tuned model is named <base>-<suffix> (e.g. qwen3-8b-sft): put the base first, so b - a
            # reads as the change from fine-tuning.
            if kind == "model" and m1.startswith(m2 + "-"):
                a, b = second, first
            common = sorted(set(matrices[a][0]) & set(matrices[b][0]), key=gold_order.__getitem__)
            if not common:
                continue
            comparisons.append({"kind": kind, "a": a, "b": b, "paired_questions": len(common),
                                "metrics": paired(rows_for(matrices[a], common), rows_for(matrices[b], common),
                                                  index, boot, seed)})
    (out_dir / "comparisons.json").write_text(json.dumps({**meta, "difference": "b - a",
                                                          "comparisons": comparisons}, indent=2) + "\n")
    write_markdown(out_dir / "summary.md", summaries, comparisons, meta, profile)
    return summaries, comparisons


def write_markdown(path, summaries, comparisons, meta, profile):
    head = ["Setup"] + [label for label, _ in TABLE] + ["Judged/Skipped"]
    lines = ["# Terra v3 scores (proposed v1)", "", "| " + " | ".join(head) + " |",
             "|" + "---|" * len(head)]
    for setup, s in summaries.items():
        skipped = sum(s["skipped"].values())
        lines.append("| " + " | ".join([f"`{setup}`"] + [fmt(s["overall"][key]) for _, key in TABLE]
                                       + [f"{s['judged_questions']}/{skipped}"
                                          + (f" ({len(s['repaired'])} quote-repaired)" if s.get("repaired") else "")])
                     + " |")
    if comparisons:
        lines += ["", "## Paired comparisons (b - a, percentage points, 95% paired bootstrap CI)", "",
                  "| Kind | a | b | Questions | " + " | ".join(label for label, key in TABLE if key in COMPARE) + " |",
                  "|" + "---|" * (4 + sum(key in COMPARE for _, key in TABLE))]
        for c in comparisons:
            cells = []
            for _, key in TABLE:
                if key not in COMPARE:
                    continue
                m = c["metrics"].get(key)
                cells.append("n/a" if not m else f"{m['difference'] * 100:+.1f} [{m['ci95'][0] * 100:+.1f}, "
                                                  f"{m['ci95'][1] * 100:+.1f}]{' *' if m['excludes_zero'] else ''}")
            lines.append(f"| {c['kind']} | `{c['a']}` | `{c['b']}` | {c['paired_questions']} | " + " | ".join(cells) + " |")
    b = meta["bootstrap"]
    lines += ["", f"Cells: count/denominator (percent) [95% CI]. Denominators: answerable parts (answer accuracy, "
              f"over-abstention), unanswerable parts (abstention, non-answer, fabrication), questions (whole-question). "
              f"Judged/Skipped = judged questions / questions without a judgment (no response, failed or pending). "
              f"Quote-repaired = judged questions whose Terra quote was snapped to the source offline "
              f"(evaluation/repair_quotes_v3.py; verdicts unchanged).",
              "",
              f"Judge: `{meta['judge_model']}`, effort `{meta['reasoning_effort']}`, rubric sha256 "
              f"`{meta['rubric_sha256']}`. Sample: {profile.get('selection', 'unknown')} "
              f"({profile.get('questions', '?')} questions). CIs: {b['resamples']} question-level bootstrap resamples, "
              f"seed {b['seed']}, percentile intervals; `*` = paired CI excludes 0. "
              "Terra judgments are not yet validated against human labels.", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--judgments", type=Path, nargs="+", required=True,
                        help="judgment .jsonl files, or folders of them")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", type=Path, help="collect_judgments_v3 profile.json (judge, rubric, skip counts)")
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=723)
    args = parser.parse_args()
    missing = [str(p) for p in args.judgments if not p.exists()]
    if missing:
        parser.error(f"judgments not found: {missing}")
    files = [f for p in args.judgments for f in (sorted(p.glob("*.jsonl")) if p.is_dir() else [p])]
    profile = args.profile
    if profile is None:
        guesses = {p / "profile.json" for p in args.judgments if p.is_dir() and (p / "profile.json").exists()}
        profile = next(iter(guesses)) if len(guesses) == 1 else None
    summaries, _ = score(files, args.gold, args.out, profile_path=profile, boot=args.boot, seed=args.seed)
    print((args.out / "summary.md").read_text())


if __name__ == "__main__":
    main()

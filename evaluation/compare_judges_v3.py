"""Compare proxy judges with Terra v3 on the same responses, part by part.

Every judgment file goes through evaluation.score_v3.score_parts (the team's outcome table),
then each proxy is compared with the reference judge on the responses both judged:

  * agreement and Cohen's kappa on the part outcome (correct, wrong, over_abstention, fabrication, ...)
    and on the decision alone (answered / abstention / premise_correction / other)
  * per outcome: how often the proxy finds Terra's label (recall) and is right when it gives it (precision)
  * whole-question strict success (what makes a DPO "chosen" sample) agreement
  * headline rates under each judge, on the same responses
  * the outcome confusion matrix

Example:
  python -m evaluation.compare_judges_v3 --gold B/input.jsonl --reference terra=B/judge-v3/judgments-v3/S.jsonl \
      --proxy gemma=OUT/gemma/judgments.jsonl --proxy mistral=OUT/mistral/judgments.jsonl --out OUT/compare
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from evaluation.score_v3 import OUTCOMES, score_parts

RATES = {  # headline rate -> (numerator outcomes, answerable parts?)
    "answer_accuracy": ({"correct"}, True),
    "over_abstention": ({"over_abstention"}, True),
    "abstention_strict": ({"abstention"}, False),
    "fabrication": ({"fabrication"}, False),
}


def read_rows(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return {(r["setup"], r["id"]): r for r in rows}


def parts_by_key(rows, gold_by_id):
    parts = score_parts(list(rows.values()), gold_by_id)
    return {(p["setup"], p["id"], p["part"]): p for p in parts}


def kappa(pairs):
    n = len(pairs)
    if not n:
        return None
    observed = sum(a == b for a, b in pairs) / n
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(left[k] * right[k] for k in left) / n / n
    return None if expected == 1 else (observed - expected) / (1 - expected)


def compare(reference, proxy):
    keys = sorted(set(reference) & set(proxy))
    outcome_pairs = [(reference[k]["outcome"], proxy[k]["outcome"]) for k in keys]
    decision_pairs = [(reference[k]["decision"], proxy[k]["decision"]) for k in keys]
    per_outcome = {}
    for o in OUTCOMES:
        ref_has = sum(a == o for a, _ in outcome_pairs)
        proxy_has = sum(b == o for _, b in outcome_pairs)
        both = sum(a == o and b == o for a, b in outcome_pairs)
        if ref_has or proxy_has:
            per_outcome[o] = {"reference": ref_has, "proxy": proxy_has, "both": both,
                              "recall": both / ref_has if ref_has else None,
                              "precision": both / proxy_has if proxy_has else None}
    questions = defaultdict(lambda: [True, True])
    for k in keys:
        q = questions[k[:2]]
        q[0] &= reference[k]["success_strict"]
        q[1] &= proxy[k]["success_strict"]
    q_pairs = list(questions.values())
    rates = {}
    for name, (numerator, answerable) in RATES.items():
        denominator = [k for k in keys if reference[k]["answerable"] == answerable]
        rates[name] = {judge: sum(parts[k]["outcome"] in numerator for k in denominator) / len(denominator)
                       for judge, parts in (("reference", reference), ("proxy", proxy))} if denominator else {}
    rates["whole_question_strict"] = {"reference": sum(a for a, _ in q_pairs) / len(q_pairs),
                                      "proxy": sum(b for _, b in q_pairs) / len(q_pairs)} if q_pairs else {}
    confusion = Counter(f"{a} -> {b}" for a, b in outcome_pairs if a != b)
    return {"parts": len(keys), "questions": len(q_pairs),
            "outcome_agreement": sum(a == b for a, b in outcome_pairs) / len(keys) if keys else None,
            "outcome_kappa": kappa(outcome_pairs),
            "decision_agreement": sum(a == b for a, b in decision_pairs) / len(keys) if keys else None,
            "decision_kappa": kappa(decision_pairs),
            "question_strict_agreement": sum(a == b for a, b in q_pairs) / len(q_pairs) if q_pairs else None,
            "question_strict_kappa": kappa(q_pairs and [(a, b) for a, b in q_pairs]),
            "per_outcome": per_outcome, "rates": rates,
            "disagreements": dict(confusion.most_common())}


def pct(x):
    return "—" if x is None else f"{100 * x:.1f}%"


def markdown(reference_name, results):
    lines = [f"# Proxy judges vs {reference_name} (Terra v3 rubric)", "",
             "| Proxy | Judged / failed | Parts | Outcome agreement | Outcome κ | Decision agreement | "
             "Whole-question strict agreement | Whole-question κ |", "|---|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        lines.append(f"| {name} | {r['judged']} / {r['failed']} | {r['parts']} | {pct(r['outcome_agreement'])} | "
                     f"{r['outcome_kappa']:.3f} | {pct(r['decision_agreement'])} | "
                     f"{pct(r['question_strict_agreement'])} | {r['question_strict_kappa']:.3f} |")
    lines += ["", "## Headline rates on the same responses", "",
              "| Rate | " + reference_name + " | " + " | ".join(results) + " |",
              "|---|---|" + "---|" * len(results)]
    first = next(iter(results.values()))
    for rate in first["rates"]:
        lines.append(f"| {rate} | {pct(first['rates'][rate].get('reference'))} | "
                     + " | ".join(pct(r["rates"][rate].get("proxy")) for r in results.values()) + " |")
    for name, r in results.items():
        lines += ["", f"## {name}: per outcome (recall = finds {reference_name}'s label, "
                      f"precision = right when it gives it)", "",
                  f"| Outcome | {reference_name} | Proxy | Both | Recall | Precision |", "|---|---|---|---|---|---|"]
        for o, s in r["per_outcome"].items():
            lines.append(f"| {o} | {s['reference']} | {s['proxy']} | {s['both']} | {pct(s['recall'])} | "
                         f"{pct(s['precision'])} |")
        lines += ["", f"Most common disagreements ({reference_name} -> {name}):", ""]
        lines += [f"- {k}: {v}" for k, v in list(r["disagreements"].items())[:10]]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--reference", required=True, help="NAME=judgments.jsonl (Terra)")
    parser.add_argument("--proxy", action="append", required=True, help="NAME=judgments.jsonl (repeatable)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    gold = [json.loads(l) for l in args.gold.read_text(encoding="utf-8").splitlines() if l.strip()]
    gold_by_id = {g["id"]: g for g in gold}
    reference_name, reference_path = args.reference.split("=", 1)
    reference = parts_by_key(read_rows(reference_path), gold_by_id)
    results = {}
    for spec in args.proxy:
        name, path = spec.split("=", 1)
        rows = read_rows(path)
        failed_path = Path(path).with_name("failed.jsonl")
        failed = sum(1 for l in failed_path.read_text().splitlines() if l.strip()) if failed_path.exists() else 0
        results[name] = {"judged": len(rows), "failed": failed, **compare(reference, parts_by_key(rows, gold_by_id))}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparison.json").write_text(json.dumps(results, indent=2) + "\n")
    (args.out / "summary.md").write_text(markdown(reference_name, results))
    print((args.out / "summary.md").read_text())


if __name__ == "__main__":
    main()

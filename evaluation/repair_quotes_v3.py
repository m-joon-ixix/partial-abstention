"""Offline repair of Terra v3 cases that failed only on the verbatim-quote check (no new judge calls).

The v3 contract requires every `evidence` / `context_evidence` quote to occur verbatim in its source.
Terra sometimes copies a quote with a harmless edit and repeats it on every attempt, so the case ends
in failed.json although its verdicts are fine. This step re-reads the SAVED attempts of failed cases
and accepts one only if every non-verbatim quote is explained by one of two tolerated edits:

  * punctuation: a comma or period just inside a closing quotation mark was dropped
    (source `the word "imperium," meaning` vs Terra `the word "imperium"`)
  * first word: only the quote's first word differs, the rest matches exactly and is at least
    4 words long (source `Another major division ...` vs Terra `a major division ...`)

The quote is then replaced by the exact source text, so the stored judgment satisfies the strict
contract; the team validator (evaluation.judge_v3_batch.validate) is run unchanged on the result and
must pass. Anything else (`...` cuts, rewording, a quote that matches more than one place) stays
failed. A case is also left failed if its attempts disagree on any part's decision/correct, so the
repair never chooses between verdicts.

Every repair is recorded: the part's note gets "Quote repaired offline (...)", the judgment row gets a
`repair` record (attempt, rule, Terra's quote, source text), and the batch keeps repaired.json next to
failed.json. Undo: delete the case's accepted.json, move the entry back from repaired.json to
failed.json, rerun this step's caller (collect). Collect, score and the report count and list repairs.

  python -m evaluation.repair_quotes_v3 <judge-v3>/input [--results DIR] [--dry-run]
"""

import argparse
import copy
import json
from pathlib import Path
import re

from evaluation.judge_v3_batch import reconcile, validate
from evaluation.judge_v3_closed import parse_output, write_atomic

CLOSERS = "\"”'’"
MIN_REST_WORDS = 4
RULES = {
    "punctuation": "comma or period inside a closing quotation mark dropped",
    "first_word": "first word differs; the rest matches exactly",
}


def _pattern(text):
    out, space = [], False
    for char in text:
        if char.isspace():
            if not space:
                out.append(r"\s+")
            space = True
            continue
        space = False
        out.append(("[,.]?" + re.escape(char)) if char in CLOSERS else re.escape(char))
    return "".join(out)


def _unique(pattern, source):
    matches = list(re.finditer(pattern, source))
    return matches[0].group(0) if len(matches) == 1 else None


def lenient_span(quote, source):
    """Return (exact source text, [rules]) for a quote off only by the tolerated edits, else None."""
    if not quote or "..." in quote or "…" in quote:
        return None
    span = _unique(_pattern(quote), source)
    if span is not None:
        return span, ["punctuation"]
    first, _, rest = quote.strip().partition(" ")
    if len(rest.split()) < MIN_REST_WORDS:
        return None
    span = _unique(r"(?<!\S)\S+\s+" + _pattern(rest), source)
    if span is None or span.split(None, 1)[0] == first:
        return None
    rules = ["first_word"]
    if _unique(r"(?<!\S)\S+\s+" + re.escape(rest).replace(r"\ ", r"\s+"), source) is None:
        rules.append("punctuation")
    return span, rules


def verdicts(judgment):
    return [(p.get("decision"), p.get("correct")) for p in judgment["parts"]]


def repair_case(case, attempt_dirs):
    """Returns (judgment, repair record) or (None, reason)."""
    parsed = []
    for attempt in attempt_dirs:
        try:
            judgment = parse_output((attempt / "output.txt").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(judgment, dict) and isinstance(judgment.get("parts"), list) \
                and len(judgment["parts"]) == len(case["subquestions"]) \
                and all(isinstance(p, dict) for p in judgment["parts"]):
            parsed.append((attempt, judgment))
    if not parsed:
        return None, "no parseable attempt"
    if len({json.dumps(verdicts(j)) for _, j in parsed}) > 1:
        return None, "attempts disagree on the verdicts"
    for attempt, judgment in parsed:
        candidate, fixes = copy.deepcopy(judgment), []
        try:
            for part in candidate["parts"]:
                for field, source in (("evidence", case["response"]), ("context_evidence", case["context"])):
                    quote = part.get(field)
                    if not isinstance(quote, str) or not quote or reconcile(quote, source) in source:
                        continue
                    found = lenient_span(quote, source)
                    if found is None:
                        raise ValueError(f"{field} in part {part.get('index')} is not a tolerated edit")
                    span, rules = found
                    part[field] = span
                    fixes.append({"part": part["index"], "field": field, "rules": rules, "terra": quote,
                                  "source": span, "question": case["subquestions"][part["index"]]["question"],
                                  "decision": part["decision"], "correct": part["correct"]})
            if not fixes:
                continue
            for fix in fixes:
                part = candidate["parts"][fix["part"]]
                part["note"] = part["note"].rstrip() + (
                    f" Quote repaired offline ({'; '.join(RULES[r] for r in fix['rules'])}).")
            validated = validate(copy.deepcopy(candidate), case)  # the team's strict check, unchanged
        except (ValueError, KeyError, TypeError):
            continue
        return validated, {"attempt": attempt.name, "attempts": len(attempt_dirs), "agreeing_attempts": len(parsed),
                           "fixes": fixes}
    return None, "no attempt is explained by the tolerated edits"


def repair(input_dir, results_dir, dry_run=False):
    input_dir, results_dir = Path(input_dir), Path(results_dir)
    manifest = json.loads((input_dir / "manifest.json").read_text())
    report = []
    for batch in manifest["batches"]:
        folder = results_dir / batch["name"].removesuffix(".jsonl")
        failed_file = folder / "failed.json"
        if not failed_file.exists():
            continue
        failed = json.loads(failed_file.read_text())
        if not failed:
            continue
        cases = (input_dir / "batches" / batch["name"]).read_text(encoding="utf-8").splitlines()
        still, repaired_now = [], []
        for entry in failed:
            case = json.loads(cases[entry["case"] - 1])
            assert (case["setup"], case["id"]) == (entry["setup"], entry["id"])
            directory = folder / "cases" / f"{entry['case']:04}"
            if (directory / "accepted.json").exists():
                still.append(entry)
                report.append((batch["name"], entry, "already has accepted.json; left alone"))
                continue
            judgment, record = repair_case(case, sorted(directory.glob("attempt-*")))
            if judgment is None:
                still.append(entry)
                report.append((batch["name"], entry, f"not repaired: {record}"))
                continue
            row = {k: case[k] for k in ("setup", "run_id", "id", "response_sha256")}
            row["judgment"] = judgment
            row["repair"] = {"batch": batch["name"], "case": entry["case"], **record}
            repaired_now.append((entry, row))
            report.append((batch["name"], entry, f"repaired from {record['attempt']}: "
                           + "; ".join(f"part {f['part']} {f['field']} ({'+'.join(f['rules'])})" for f in record["fixes"])))
        if dry_run or not repaired_now:
            continue
        for entry, row in repaired_now:
            write_atomic(folder / "cases" / f"{entry['case']:04}" / "accepted.json",
                         json.dumps(row, ensure_ascii=False, indent=2) + "\n")
        annotations = folder / "annotations.jsonl"
        text = annotations.read_text(encoding="utf-8") if annotations.exists() else ""
        write_atomic(annotations, text + "".join(json.dumps(r, ensure_ascii=False) + "\n" for _, r in repaired_now))
        previous = json.loads((folder / "repaired.json").read_text()) if (folder / "repaired.json").exists() else []
        write_atomic(folder / "repaired.json", json.dumps(previous + [e for e, _ in repaired_now], indent=2) + "\n")
        write_atomic(failed_file, json.dumps(still, indent=2) + "\n")
        complete = folder / "complete.json"
        if complete.exists():
            marker = json.loads(complete.read_text())
            marker.update(accepted=marker["accepted"] + len(repaired_now), failed=len(still),
                          repaired=marker.get("repaired", 0) + len(repaired_now))
            write_atomic(complete, json.dumps(marker, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="staged input folder with manifest.json")
    parser.add_argument("--results", type=Path, help="default: <input>/../results")
    parser.add_argument("--dry-run", action="store_true", help="report what would be repaired; write nothing")
    args = parser.parse_args()
    for batch, entry, outcome in repair(args.input, args.results or args.input.parent / "results", args.dry_run):
        print(f"{batch} case {entry['case']} {entry['setup']} {entry['id']}: {outcome}")


if __name__ == "__main__":
    main()

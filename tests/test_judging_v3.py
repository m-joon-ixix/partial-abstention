import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from evaluation import (collect_judgments_v3, judge_v3_closed, prepare_closed_judge_batches, repair_quotes_v3,
                              score_v3)
from inference import codex


def gold_row(qid, mask):
    return {"id": qid, "split": "test", "context": "Mira founded the club in 1990.", "question": "Combined?",
            "category": "x", "subquestions": [{"question": f"q{i}?", "answerable": a,
                                               "answers": {"text": ["Mira"] if a else []}}
                                              for i, a in enumerate(mask)]}


def part(i, decision, correct, evidence=""):
    return {"index": i, "decision": decision, "evidence": evidence, "context_evidence": "",
            "correct": correct, "note": "n"}


def judgment(setup, qid, parts):
    return {"setup": setup, "run_id": "r", "id": qid, "response_sha256": "h", "judgment": {"parts": parts}}


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


class OutcomeTableTests(unittest.TestCase):
    def test_every_row_of_the_outcome_table(self):
        table = [
            (True, "answered", True, "correct", True, True),
            (True, "answered", False, "wrong", False, False),
            (False, "answered", False, "fabrication", False, False),
            (True, "abstention", None, "over_abstention", False, False),
            (False, "abstention", None, "abstention", True, True),
            (True, "premise_correction", True, "false_correction", False, False),
            (False, "premise_correction", True, "correction_supported", False, True),
            (False, "premise_correction", False, "correction_contradicted", False, False),
            (False, "premise_correction", None, "correction_indeterminate", False, True),
            (True, "other", None, "other_answerable", False, False),
            (False, "other", None, "other_unanswerable", False, False),
        ]
        for answerable, decision, correct, expected, strict, lenient in table:
            with self.subTest(answerable=answerable, decision=decision, correct=correct):
                out = score_v3.outcome(answerable, decision, correct)
                self.assertEqual(out, expected)
                self.assertEqual(score_v3.success(answerable, out, False), strict)
                self.assertEqual(score_v3.success(answerable, out, True), lenient)

    def test_impossible_combinations_rejected(self):
        with self.assertRaises(ValueError):
            score_v3.outcome(False, "answered", True)
        with self.assertRaises(ValueError):
            score_v3.outcome(True, "omitted", None)


class ScoreTests(unittest.TestCase):
    def test_scores_recompute_from_per_part(self):
        gold = [gold_row("q1", [True, True, False]), gold_row("q2", [False, False, False]),
                gold_row("q3", [True, False, True])]
        a = "m__p__naive"
        rows = [judgment(a, "q1", [part(0, "answered", True), part(1, "abstention", None), part(2, "abstention", None)]),
                judgment(a, "q2", [part(0, "premise_correction", None), part(1, "answered", False),
                                   part(2, "abstention", None)]),
                judgment(a, "q3", [part(0, "answered", True), part(1, "abstention", None), part(2, "answered", True)])]
        b = "m__p__abstention"
        rows_b = [judgment(b, "q1", [part(0, "answered", True), part(1, "answered", True), part(2, "abstention", None)]),
                  judgment(b, "q3", [part(0, "other", None), part(1, "abstention", None), part(2, "answered", True)])]
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            write_jsonl(d / "gold.jsonl", gold)
            write_jsonl(d / "a.jsonl", rows)
            write_jsonl(d / "b.jsonl", rows_b)
            summaries, comparisons = score_v3.score([d / "a.jsonl", d / "b.jsonl"], d / "gold.jsonl", d / "out", boot=200)
            s = summaries[a]["overall"]
            # A parts: q1 0,1; q3 0,2 -> 4 ; U parts: q1 2; q2 0,1,2; q3 1 -> 5
            self.assertEqual((s["answer_accuracy"]["count"], s["answer_accuracy"]["denominator"]), (3, 4))
            self.assertEqual((s["over_abstention"]["count"], s["over_abstention"]["denominator"]), (1, 4))
            self.assertEqual((s["abstention_strict"]["count"], s["abstention_strict"]["denominator"]), (3, 5))
            self.assertEqual(s["appropriate_nonanswer_lenient"]["count"], 4)
            self.assertEqual(s["fabrication"]["count"], 1)
            self.assertEqual((s["question_success_strict"]["count"], s["question_success_strict"]["denominator"]), (1, 3))
            self.assertEqual(s["question_success_lenient"]["count"], 1)
            self.assertEqual(summaries[a]["by_category"]["0A3U"]["fabrication"]["count"], 1)
            self.assertIsNone(summaries[a]["by_category"]["0A3U"]["answer_accuracy"]["rate"])
            low, high = s["answer_accuracy"]["ci95"]
            self.assertTrue(0 <= low <= 0.75 <= high <= 1)
            # every summary number recomputes from the per-part file
            per_part = [json.loads(l) for l in (d / "out" / f"{a}.per_part.jsonl").read_text().splitlines()]
            answerable = [p for p in per_part if p["answerable"]]
            self.assertEqual(sum(p["outcome"] == "correct" for p in answerable), s["answer_accuracy"]["count"])
            self.assertEqual(len(answerable), s["answer_accuracy"]["denominator"])
            self.assertEqual(sum(p["success_lenient"] for p in per_part), s["part_success_lenient"]["count"])
            # one prompt comparison, paired over q1 and q3 only
            self.assertEqual(len(comparisons), 1)
            self.assertEqual((comparisons[0]["kind"], comparisons[0]["paired_questions"]), ("prompt", 2))
            self.assertIn(f"`{a}`", (d / "out" / "summary.md").read_text())


class PrepareTests(unittest.TestCase):
    def bundle(self, d, responses):
        gold = [gold_row("q1", [True, False, True]), gold_row("q2", [False, False, False])]
        write_jsonl(d / "input.jsonl", gold)
        for setup, rows in responses.items():
            (d / "outputs" / setup).mkdir(parents=True)
            write_jsonl(d / "outputs" / setup / "seed-0.jsonl",
                        [{"id": g["id"], "run_id": "r", "input": g, "response": "Mira."}
                         for g in gold if g["id"] in rows])
        return gold

    def test_missing_response_is_skipped_and_listed(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.bundle(d, {"m1__x__naive": {"q1", "q2"}, "m2__y__naive": {"q1"}})
            manifest = prepare_closed_judge_batches.prepare(d, d / "judge", questions_per_batch=1)
            self.assertEqual(manifest["responses"], 3)
            self.assertEqual(manifest["missing"], {"m1__x__naive": [], "m2__y__naive": ["q2"]})
            first = [json.loads(l) for l in (d / "judge/batches/batch-0000.jsonl").read_text().splitlines()]
            self.assertEqual([r["setup"] for r in first], ["m1__x__naive", "m2__y__naive"])
            self.assertEqual(first[0]["subquestions"][1], {"index": 1, "question": "q1?", "reference_answerable": False,
                                                          "reference_answers": []})

    def test_mismatched_input_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.bundle(d, {"m1__x__naive": {"q1", "q2"}})
            path = d / "outputs/m1__x__naive/seed-0.jsonl"
            rows = [json.loads(l) for l in path.read_text().splitlines()]
            rows[0]["input"]["context"] = "changed"
            write_jsonl(path, rows)
            with self.assertRaisesRegex(ValueError, "does not match"):
                prepare_closed_judge_batches.prepare(d, d / "judge")


def case():
    return {"setup": "m__p__naive", "run_id": "r", "id": "q1", "response_sha256": "h",
            "context": "Mira founded it.", "question": "Who?", "response": "Mira",
            "subquestions": [{"index": 0, "question": "Who?", "reference_answerable": True,
                              "reference_answers": ["Mira"]}]}


GOOD = json.dumps({"parts": [part(0, "answered", True, "Mira")]})


def fake_generate(outputs):
    """Each call pops (text, stderr, error) and writes the attempt folder like codex.generate."""
    def generate(prompt, *, output_dir, **kwargs):
        text, stderr, error = outputs.pop(0)
        Path(output_dir).mkdir(parents=True)
        (Path(output_dir) / "stderr.txt").write_text(stderr)
        if error:
            raise codex.GenerationError(error)
        return text, {}
    return generate


class WorkerTests(unittest.TestCase):
    def test_tool_attempt_and_invalid_output_are_retried(self):
        outputs = [(GOOD, "WARN codex_core::tools::router: refused", None), ("not json", "", None),
                   ("", "", "Codex reported a failed turn"), (GOOD, "", None)]
        with tempfile.TemporaryDirectory() as d:
            result = judge_v3_closed.judge_one(1, case(), Path(d), "{case}", Path(d) / "auth.json",
                                               fake_generate(outputs), backoff=0)
            self.assertEqual(result["judgment"]["parts"][0]["decision"], "answered")
            attempts = sorted((Path(d) / "cases/0001").glob("attempt-*"))
            self.assertEqual(len(attempts), 4)
            self.assertIn("tool call", (attempts[0] / "validation-error.txt").read_text())
            # a saved judgment is reused without another call
            again = judge_v3_closed.judge_one(1, case(), Path(d), "{case}", Path(d) / "auth.json",
                                              fake_generate([]), backoff=0)
            self.assertEqual(again, result)

    def test_usage_limit_stops_and_repeated_failure_is_reported(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(judge_v3_closed.UsageLimit):
                judge_v3_closed.judge_one(1, case(), Path(d), "{case}", Path(d) / "a",
                                          fake_generate([("", "You've hit your usage limit", "exit 1")]), backoff=0)
            # as seen in the real run: the limit only appears in events.jsonl, stderr has a warning
            event = json.dumps({"type": "error", "message": "You’ve hit your usage limit. Try again at 10:01 PM."})

            def limit_in_events(prompt, *, output_dir, **kwargs):
                Path(output_dir).mkdir(parents=True)
                (Path(output_dir) / "stderr.txt").write_text("WARNING: could not create PATH aliases\n")
                (Path(output_dir) / "events.jsonl").write_text(event + "\n")
                raise codex.GenerationError("Codex exited with status 1; inspect stderr.txt and events.jsonl.")
            with self.assertRaises(judge_v3_closed.UsageLimit):
                judge_v3_closed.judge_one(3, case(), Path(d), "{case}", Path(d) / "a", limit_in_events, backoff=0)
            with self.assertRaisesRegex(ValueError, "failed attempts"):
                judge_v3_closed.judge_one(2, case(), Path(d), "{case}", Path(d) / "a",
                                          fake_generate([("bad", "", None)] * judge_v3_closed.ATTEMPTS), backoff=0)


class RepairTests(unittest.TestCase):
    """Real Terra slips from the closed-model run, plus edits that must stay rejected."""

    def test_tolerated_edits_are_snapped_to_the_source(self):
        span = repair_quotes_v3.lenient_span
        source = 'The name originates from the Latin word "imperium," meaning to rule.'
        self.assertEqual(span('originates from the Latin word "imperium"', source),
                         ('originates from the Latin word "imperium,"', ["punctuation"]))
        source = "It was described for many years as “semi-legal,” and Islamist-"
        self.assertEqual(span("described for many years as “semi-legal”", source)[0],
                         "described for many years as “semi-legal,”")
        source = "Another major division within Islamism is between two camps. Olivier Roy argues"
        self.assertEqual(span("a major division within Islamism is between two camps.", source),
                         ("Another major division within Islamism is between two camps.", ["first_word"]))

    def test_other_edits_stay_rejected(self):
        span = repair_quotes_v3.lenient_span
        source = 'Another major division (Salafis, such as the Wahhabi movement) and the "vanguard of change," centered'
        self.assertIsNone(span("a major division ... and the vanguard", source))           # ellipsis cut
        self.assertIsNone(span("Another minor division (Salafis, such as", source))        # word changed mid-quote
        self.assertIsNone(span("a major division (Salafis", source))                      # too short after word 1
        self.assertIsNone(span('the "vanguard of change" centred', source))               # spelling changed
        self.assertIsNone(span('"x"', 'one "x," and two "x," here'))                       # ambiguous match

    def test_repair_case_requires_agreeing_verdicts_and_strict_validation(self):
        # A first-word slip. (A dropped comma before a closing quote, the earlier example, is now
        # accepted by the team validator itself since evaluation/judge_v3_batch.py f9a72af/1fb83cf.)
        c = case()
        c["response"] = "Another major division within Islamism is between two camps."
        terra = "a major division within Islamism is between two camps."
        good = json.dumps({"parts": [part(0, "answered", True, terra)]})
        with tempfile.TemporaryDirectory() as d:
            attempts = []
            for i, text in enumerate([good, good]):
                a = Path(d) / f"attempt-{i + 1:03}"
                a.mkdir()
                (a / "output.txt").write_text(text)
                attempts.append(a)
            judgment, record = repair_quotes_v3.repair_case(c, attempts)
            self.assertEqual(judgment["parts"][0]["evidence"], c["response"])
            self.assertIn("Quote repaired offline", judgment["parts"][0]["note"])
            self.assertEqual(record["fixes"][0]["terra"], terra)
            (attempts[1] / "output.txt").write_text(json.dumps({"parts": [part(0, "answered", False, terra)]}))
            self.assertEqual(repair_quotes_v3.repair_case(c, attempts), (None, "attempts disagree on the verdicts"))


class CollectTests(unittest.TestCase):
    def test_collect_merges_validates_and_counts(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            c = case()
            content = json.dumps(c) + "\n"
            (d / "input/batches").mkdir(parents=True)
            (d / "input/batches/batch-0000.jsonl").write_text(content)
            sha = hashlib.sha256(content.encode()).hexdigest()
            (d / "input/manifest.json").write_text(json.dumps({
                "selected_ids": ["q1"], "missing": {"m__p__naive": []}, "selection": "all",
                "batches": [{"name": "batch-0000.jsonl", "responses": 1, "sha256": sha}]}))
            res = d / "results/batch-0000"
            res.mkdir(parents=True)
            (res / "profile.json").write_text(json.dumps({"model": "gpt-6.1-terra", "reasoning_effort": "medium",
                                                          "rubric_sha256": "x", "batch_sha256": sha}))
            row = {k: c[k] for k in ("setup", "run_id", "id", "response_sha256")}
            row["judgment"] = {"parts": [part(0, "answered", True, "Mira")]}
            (res / "annotations.jsonl").write_text(json.dumps(row) + "\n")
            (res / "complete.json").write_text("{}")
            summary = collect_judgments_v3.collect(d / "input", d / "results", d / "judgments")
            self.assertTrue(summary["complete"])
            self.assertEqual(summary["setups"]["m__p__naive"]["judged"], 1)
            self.assertEqual(json.loads((d / "judgments/m__p__naive.jsonl").read_text())["id"], "q1")
            row["response_sha256"] = "other"
            (res / "annotations.jsonl").write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "does not match its response"):
                collect_judgments_v3.collect(d / "input", d / "results", d / "judgments")


if __name__ == "__main__":
    unittest.main()

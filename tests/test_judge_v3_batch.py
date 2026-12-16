import base64
from datetime import datetime, timedelta, timezone
import json
from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from evaluation.judge_v3_batch import judge_one, parallel_auth_guard, run_cases, validate
from inference.codex import GenerationError, GenerationTimeout


class TimeoutRetryTests(unittest.TestCase):
    def setUp(self):
        self.case = {"id": "q0", "run_id": "r", "setup": "test", "response_sha256": "hash",
                     "context": "Mira founded it.", "question": "Who?", "response": "Mira",
                     "subquestions": [{"index": 0, "question": "Who?", "reference_answerable": True,
                                       "reference_answers": ["Mira"]}]}
        self.profile = {"model": "gpt-6.1-terra", "reasoning_effort": "medium"}
        self.answer = json.dumps({"parts": [{"index": 0, "decision": "answered", "evidence": "Mira",
                                  "context_evidence": "", "correct": True, "note": "Matches."}]})

    def test_two_timeouts_then_success_preserves_attempts_and_checkpoint(self):
        calls = []
        def generate(prompt, *, output_dir, timeout, **kwargs):
            output_dir.mkdir()
            calls.append(timeout)
            if len(calls) < 3:
                raise GenerationTimeout("Timeout")
            return self.answer, {}
        with tempfile.TemporaryDirectory() as directory, patch("evaluation.judge_v3_batch.generate", generate), \
                patch("evaluation.judge_v3_batch.time.sleep") as sleep:
            out = Path(directory)
            run_cases([self.case], out, "{case}", self.profile)
            self.assertEqual(calls, [300, 300, 300])
            self.assertEqual([call.args[0] for call in sleep.call_args_list], [15, 30])
            self.assertEqual(len(list((out / "cases/0001").glob("attempt-*"))), 3)
            self.assertEqual(len(list((out / "cases/0001").glob("attempt-*/retry.json"))), 2)
            self.assertTrue((out / "annotations.jsonl").exists())
            judge_one(1, self.case, out, "{case}", self.profile)
            self.assertEqual(len(calls), 3, "Accepted judgment must not be regenerated")

    def test_exhausted_timeouts_stop_before_next_case(self):
        def generate(prompt, *, output_dir, **kwargs):
            output_dir.mkdir()
            raise GenerationTimeout("Timeout")
        with tempfile.TemporaryDirectory() as directory, patch("evaluation.judge_v3_batch.generate", generate) as mocked, \
                patch("evaluation.judge_v3_batch.time.sleep") as sleep:
            out = Path(directory)
            with self.assertRaises(GenerationTimeout):
                run_cases([self.case, {**self.case, "id": "q1"}], out, "{case}", self.profile)
            self.assertEqual(len(list((out / "cases/0001").glob("attempt-*"))), 3)
            self.assertFalse((out / "cases/0002").exists())
            self.assertFalse((out / "cases/0001/accepted.json").exists())
            self.assertEqual(sleep.call_count, 2)

    def test_authentication_and_quota_failures_do_not_retry(self):
        for message in ("Authentication failed", "Usage limit reached"):
            with self.subTest(message=message), tempfile.TemporaryDirectory() as directory, \
                    patch("evaluation.judge_v3_batch.generate", side_effect=GenerationError(message)) as generate, \
                    patch("evaluation.judge_v3_batch.time.sleep") as sleep:
                with self.assertRaisesRegex(GenerationError, message):
                    judge_one(1, self.case, Path(directory), "{case}", self.profile)
                generate.assert_called_once()
                sleep.assert_not_called()

    def test_other_worker_failure_cancels_timeout_retry(self):
        stop = threading.Event()
        def generate(prompt, *, output_dir, **kwargs):
            output_dir.mkdir()
            stop.set()
            raise GenerationTimeout("Timeout")
        with tempfile.TemporaryDirectory() as directory, patch("evaluation.judge_v3_batch.generate", generate):
            out = Path(directory)
            with self.assertRaises(CancelledError):
                judge_one(1, self.case, out, "{case}", self.profile, stop_event=stop)
            self.assertEqual(len(list((out / "cases/0001").glob("attempt-*"))), 1)


class ParallelSchedulerTests(unittest.TestCase):
    def auth(self, root, *, hours=24, age=0):
        now = datetime.now(timezone.utc)
        claims = base64.urlsafe_b64encode(json.dumps({"exp": (now + timedelta(hours=hours)).timestamp()}).encode()).decode().rstrip("=")
        path = root / "auth.json"
        path.write_text(json.dumps({"tokens": {"access_token": f"header.{claims}.signature"},
                                    "last_refresh": (now - timedelta(days=age)).isoformat()}))
        return path

    def cases(self, count):
        return [{"id": str(i), "run_id": "r", "setup": "test", "response_sha256": str(i),
                 "context": "Mira founded it.", "question": "Who?", "response": f"Mira-{i}",
                 "subquestions": [{"index": 0, "question": "Who?", "reference_answerable": True,
                                   "reference_answers": [f"Mira-{i}"]}]} for i in range(count)]

    def answer(self, prompt):
        return json.dumps({"parts": [{"index": 0, "decision": "answered", "evidence": json.loads(prompt)["response"],
                                      "context_evidence": "", "correct": True, "note": "Matches."}]}), {}

    def test_validation_failures_are_recorded_and_do_not_stop_processing(self):
        for workers in (1, 3):
            with self.subTest(workers=workers):
                calls = []
                def generate(prompt, *, output_dir, **kwargs):
                    output_dir.mkdir()
                    response = json.loads(prompt)["response"]
                    calls.append(response)
                    text, _ = self.answer(prompt)
                    if response in ("Mira-1", "Mira-4"):
                        value = json.loads(text)
                        value["parts"][0]["evidence"] = "Invented quote"
                        text = json.dumps(value)
                    (output_dir / "output.txt").write_text(text)
                    return text, {}
                with tempfile.TemporaryDirectory() as directory, patch("evaluation.judge_v3_batch.generate", generate):
                    out = Path(directory)
                    cases = self.cases(6)
                    profile = {"model": "gpt-6.1-terra", "reasoning_effort": "medium"}
                    auth = self.auth(out)
                    rows = run_cases(cases, out, "{case}", profile, workers=workers, auth_file=auth)
                    self.assertEqual([row["id"] for row in rows], ["0", "2", "3", "5"])
                    self.assertEqual(len(calls), 10)
                    failures = json.loads((out / "validation-failures.json").read_text())
                    self.assertEqual([failure["id"] for failure in failures], ["1", "4"])
                    for failure in failures:
                        self.assertNotIn("judgment", failure)
                        self.assertEqual(len(failure["attempts"]), 3)
                        self.assertTrue(all("Non-verbatim" in a["validation_error"] for a in failure["attempts"]))
                        checkpoint = out / "cases" / f"{failure['case_number']:04}" / "validation-failure.json"
                        self.assertEqual(json.loads(checkpoint.read_text()), failure)
                    run_cases(cases, out, "{case}", profile, workers=workers, auth_file=auth)
                    self.assertEqual(len(calls), 10, "Resume must reuse accepted and failed checkpoints")

    def test_old_exhausted_validation_attempts_are_reused_without_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            directory = out / "cases/0001"
            for number in range(1, 4):
                attempt = directory / f"attempt-{number:03}"
                attempt.mkdir(parents=True)
                (attempt / "validation-error.txt").write_text("Non-verbatim evidence in part 1\n")
                (attempt / "output.txt").write_text('{"parts": []}')
            with patch("evaluation.judge_v3_batch.generate") as generate:
                result = judge_one(1, self.cases(1)[0], out, "{case}",
                                   {"model": "gpt-6.1-terra", "reasoning_effort": "medium"})
                generate.assert_not_called()
                self.assertEqual(result["failure_type"], "post_generation_validation")
                self.assertTrue((directory / "validation-failure.json").exists())

    def test_requested_concurrency_and_ordered_results(self):
        for workers, count in ((2, 6), (3, 6), (5, 10), (10, 2)):
            with self.subTest(workers=workers, count=count):
                expected_peak = min(workers, count)
                barrier, lock = threading.Barrier(expected_peak, timeout=10), threading.Lock()
                active, peak = 0, 0
                def generate(prompt, *, output_dir, **kwargs):
                    nonlocal active, peak
                    output_dir.mkdir()
                    with lock:
                        active += 1
                        peak = max(peak, active)
                    try:
                        barrier.wait()
                        return self.answer(prompt)
                    finally:
                        with lock:
                            active -= 1
                with tempfile.TemporaryDirectory() as directory, patch("evaluation.judge_v3_batch.generate", generate):
                    out = Path(directory)
                    rows = run_cases(self.cases(count), out, "{case}",
                                     {"model": "gpt-6.1-terra", "reasoning_effort": "medium"},
                                     workers=workers, auth_file=self.auth(out))
                    self.assertEqual(peak, expected_peak)
                    self.assertEqual([row["id"] for row in rows], [str(i) for i in range(count)])
                    self.assertEqual([json.loads(line)["id"] for line in (out / "annotations.jsonl").read_text().splitlines()],
                                     [str(i) for i in range(count)])
                    self.assertEqual(len(list((out / "cases").glob("*/accepted.json"))), count)

    def test_invalid_worker_counts_fail_before_any_generation(self):
        for workers in (0, -1, 1.5, True):
            with self.subTest(workers=workers), tempfile.TemporaryDirectory() as directory, \
                    patch("evaluation.judge_v3_batch.generate") as generate:
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    run_cases(self.cases(1), Path(directory), "{case}", {}, workers=workers)
                generate.assert_not_called()

    def test_quota_failure_stops_new_work_and_preserves_inflight_success(self):
        barrier = threading.Barrier(2, timeout=10)
        calls, stops = [], []
        def dispatch(*args, **kwargs):
            stops.append(kwargs["stop_event"])
            return judge_one(*args, **kwargs)
        def generate(prompt, *, output_dir, **kwargs):
            output_dir.mkdir()
            response = json.loads(prompt)["response"]
            calls.append(response)
            barrier.wait()
            if response == "Mira-0":
                raise GenerationError("Usage limit reached")
            self.assertTrue(stops[0].wait(10), "Fatal error should signal the other worker")
            return self.answer(prompt)
        with tempfile.TemporaryDirectory() as directory, patch("evaluation.judge_v3_batch.generate", generate), \
                patch("evaluation.judge_v3_batch.judge_one", dispatch):
            out = Path(directory)
            with self.assertRaisesRegex(GenerationError, "Usage limit"):
                run_cases(self.cases(4), out, "{case}", {"model": "gpt-6.1-terra", "reasoning_effort": "medium"},
                          workers=2, auth_file=self.auth(out))
            self.assertEqual(len(calls), 2)
            self.assertTrue((out / "cases/0002/accepted.json").exists())
            self.assertFalse((out / "cases/0003").exists())
            self.assertEqual(json.loads((out / "annotations.jsonl").read_text())["id"], "1")

    def test_resume_preserves_noncontiguous_checkpoint(self):
        calls = []
        def generate(prompt, *, output_dir, **kwargs):
            output_dir.mkdir()
            calls.append(json.loads(prompt)["response"])
            return self.answer(prompt)
        with tempfile.TemporaryDirectory() as directory, patch("evaluation.judge_v3_batch.generate", generate):
            out = Path(directory)
            profile = {"model": "gpt-6.1-terra", "reasoning_effort": "medium"}
            cases = self.cases(3)
            judge_one(2, cases[1], out, "{case}", profile)
            rows = run_cases(cases, out, "{case}", profile, workers=2, auth_file=self.auth(out))
            self.assertEqual(calls.count("Mira-1"), 1)
            self.assertEqual(len(calls), 3)
            self.assertEqual([row["id"] for row in rows], ["0", "1", "2"])

    def test_parallel_auth_guard_stops_on_rotation_and_near_refresh(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            auth = self.auth(root)
            check = parallel_auth_guard(auth)
            check()
            auth.write_text(auth.read_text() + "\n")
            with self.assertRaisesRegex(GenerationError, "Credentials changed"):
                check()
            for kwargs in ({"hours": 0.5}, {"age": 6}):
                with self.subTest(kwargs=kwargs), self.assertRaisesRegex(GenerationError, "near expiry or refresh"):
                    parallel_auth_guard(self.auth(root, **kwargs))


class ParallelJudgeTests(unittest.TestCase):
    def test_parallel_judgments_save_to_separate_cases(self):
        barrier = threading.Barrier(8, timeout=10)
        profile = {"model": "gpt-6.1-terra", "reasoning_effort": "medium"}
        def fake_generate(prompt, *, output_dir, **kwargs):
            output_dir.mkdir()
            barrier.wait()
            return json.dumps({"parts": [{"index": 0, "decision": "answered", "evidence": "Mira",
                     "context_evidence": "", "correct": True, "note": "Matches."}]}), {}
        cases = [{"id": str(i), "run_id": "r", "setup": "test", "response_sha256": str(i),
                  "context": "Mira founded it.", "question": "Who?", "response": "Mira",
                  "subquestions": [{"index": 0, "question": "Who?", "reference_answerable": True,
                                    "reference_answers": ["Mira"]}]} for i in range(8)]
        with tempfile.TemporaryDirectory() as directory, patch("evaluation.judge_v3_batch.generate", fake_generate):
            out = Path(directory)
            with ThreadPoolExecutor(max_workers=8) as pool:
                futures = [pool.submit(judge_one, i, case, out, "{case}", profile)
                           for i, case in enumerate(cases, 1)]
                results = [f.result() for f in futures]
            self.assertEqual({x["id"] for x in results}, {str(i) for i in range(8)})
            self.assertEqual(len(list((out / "cases").glob("*/accepted.json"))), 8)

    def test_invalid_context_evidence_rejected(self):
        case = {"response": "Mira", "context": "Mira founded it.",
                "subquestions": [{"reference_answerable": True}]}
        value = {"parts": [{"index": 0, "decision": "premise_correction", "evidence": "Mira",
                            "context_evidence": "Invented", "correct": True, "note": "Mismatch."}]}
        with self.assertRaisesRegex(ValueError, "Non-verbatim"):
            validate(value, case)

    def test_recovers_unique_quote_with_markdown_and_capitalization(self):
        case = {"response": "The answer is **Mira**.", "context": "Mira founded it.",
                "subquestions": [{"reference_answerable": True}]}
        value = {"parts": [{"index": 0, "decision": "answered", "evidence": "the answer is Mira",
                            "context_evidence": "", "correct": True, "note": "Matches."}]}
        result = validate(value, case)
        self.assertEqual(result["parts"][0]["evidence"], "The answer is **Mira**")
        self.assertIn("expanded", result["parts"][0]["note"])

    def test_recovers_unique_quote_with_line_break(self):
        case = {"response": "Who founded it?\nMira did.", "context": "Mira founded it.",
                "subquestions": [{"reference_answerable": True}]}
        value = {"parts": [{"index": 0, "decision": "answered", "evidence": "Who founded it? Mira did.",
                            "context_evidence": "", "correct": True, "note": "Matches."}]}
        self.assertEqual(validate(value, case)["parts"][0]["evidence"], case["response"])

    def test_recovers_omitted_comma_but_rejects_ambiguous_matches(self):
        case = {"response": 'She said "yes," and left.', "context": "",
                "subquestions": [{"reference_answerable": True}]}
        value = {"parts": [{"index": 0, "decision": "answered", "evidence": 'She said "yes"',
                            "context_evidence": "", "correct": True, "note": "Matches."}]}
        self.assertEqual(validate(value, case)["parts"][0]["evidence"], 'She said "yes,"')
        case["response"] = 'She said "yes," and she said "yes," again.'
        value["parts"][0]["evidence"] = 'said "yes"'
        with self.assertRaisesRegex(ValueError, "Non-verbatim"):
            validate(value, case)

    def test_recovers_period_omitted_before_closing_quote_only(self):
        case = {"response": 'It only mentions the "Six-Day War."\n- Next, it was 3.5 km.', "context": "",
                "subquestions": [{"reference_answerable": True}]}
        value = {"parts": [{"index": 0, "decision": "answered", "evidence": 'only mentions the "Six-Day War"',
                            "context_evidence": "", "correct": True, "note": "Matches."}]}
        self.assertEqual(validate(value, case)["parts"][0]["evidence"], 'only mentions the "Six-Day War."')
        value["parts"][0]["evidence"] = "it was 35 km"
        with self.assertRaisesRegex(ValueError, "Non-verbatim"):
            validate(value, case)
        case["response"] = 'He said "no." Then he said "no." again.'
        value["parts"][0]["evidence"] = 'said "no"'
        with self.assertRaisesRegex(ValueError, "Non-verbatim"):
            validate(value, case)


if __name__ == "__main__":
    unittest.main()

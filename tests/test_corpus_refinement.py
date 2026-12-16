import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from data_prep.refine_corpus import (
    CONTINUE, clean_record, prepare_shards, quota_resume_at, run, saved_prefix, transient_failure,
)
from inference.codex import GenerationError


class CorpusRefinementTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.output = self.root / "output"
        self.rows = {}
        for split, count in (("train", 8), ("val", 2), ("test", 2)):
            rows = []
            for index in range(count):
                context = f"{split} passage {index}: Alice"
                row = {"id": f"{split}-{index}", "split": split, "context": context,
                       "context_id": hashlib.sha256(context.encode()).hexdigest(),
                       "refined": False, "question_format": "numbered", "question": "Who? Where? When?",
                       "category": "1_answerable_2_unanswerable", "num_answerable": 1,
                       "num_unanswerable": 2, "answerability_mask": [True, False, False],
                       "subquestions": [{"source_id": f"{split}-{index}-{part}",
                                         "question": question, "answerable": part == 0,
                                         "answers": {"text": ["Alice"], "answer_start": [context.index("Alice")]}
                                         if part == 0 else {"text": [], "answer_start": []}}
                                        for part, question in enumerate(("Who?", "Where?", "When?"))]}
                rows.append(row)
            self.rows[split] = rows
            (self.source / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.args = argparse.Namespace(source_dir=self.source, output_dir=self.output, reuse_dir=[],
                                       shards=7, prepare_only=False, max_seconds=60, timeout=3)

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def generate(prompt, **kwargs):
        directory = kwargs["output_dir"]
        directory.mkdir(parents=True)
        return "Who was involved, where was it, and when was it?", {"usage": {"input_tokens": 10, "output_tokens": 4}}

    def test_shards_are_byte_exact_disjoint_and_near_equal(self):
        original = (self.source / "train.jsonl").read_bytes()
        shards = prepare_shards(self.source)
        self.assertEqual(len(shards), 7)
        self.assertEqual(b"".join(path.read_bytes() for path in shards), original)
        counts = [len(path.read_bytes().splitlines()) for path in shards]
        self.assertLessEqual(max(counts) - min(counts), 1)
        self.assertEqual(prepare_shards(self.source), shards)
        shards[0].write_text("changed\n")
        with self.assertRaisesRegex(ValueError, "differs"):
            prepare_shards(self.source)

    def test_restart_skips_completed_records_and_preserves_labels(self):
        calls = []

        def interrupted(prompt, **kwargs):
            calls.append(prompt)
            if len(calls) == 4:
                kwargs["output_dir"].mkdir(parents=True)
                raise GenerationError("Temporary network failure")
            return self.generate(prompt, **kwargs)

        with patch("data_prep.refine_corpus.generate", side_effect=interrupted):
            self.assertEqual(run(self.args), 1)
        with patch("data_prep.refine_corpus.generate", side_effect=self.generate) as model:
            self.assertEqual(run(self.args), 0)
            self.assertEqual(model.call_count, 9)
        complete = []
        for filename in [f"train-shard{i}.jsonl" for i in range(1, 8)] + ["val.jsonl", "test.jsonl"]:
            complete.extend(json.loads(line) for line in (self.output / filename).read_text().splitlines())
        originals = sum(self.rows.values(), [])
        self.assertEqual(len(complete), 12)
        for record, source in zip(complete, originals):
            self.assertEqual(record, clean_record(source, record["question"]))
        with patch("data_prep.refine_corpus.generate") as model:
            self.assertEqual(run(self.args), 0)
            model.assert_not_called()

    def test_quota_failure_stops_before_other_requests(self):
        def exhausted(prompt, **kwargs):
            directory = kwargs["output_dir"]
            directory.mkdir(parents=True)
            (directory / "events.jsonl").write_text(json.dumps({"type": "error", "error": {
                "message": "usage limit reached", "resets_at": 2100000000}}) + "\n")
            raise GenerationError("Codex failed")

        with patch("data_prep.refine_corpus.generate", side_effect=exhausted) as model:
            self.assertEqual(run(self.args), CONTINUE)
            self.assertEqual(model.call_count, 1)
        manifest = json.loads((self.output / "run_manifest.json").read_text())
        self.assertEqual(manifest["status"], "waiting_for_quota")
        self.assertEqual(manifest["resume_at"], 2100000120)

    def test_priority_change_resumes_then_evaluates_before_remaining_training(self):
        calls = []

        def interrupted(prompt, **kwargs):
            calls.append(kwargs["output_dir"].parent.name)
            if len(calls) == 4:
                kwargs["output_dir"].mkdir(parents=True)
                raise GenerationError("Temporary network failure")
            return self.generate(prompt, **kwargs)

        with patch("data_prep.refine_corpus.generate", side_effect=interrupted):
            self.assertEqual(run(self.args), 1)
        self.args.evaluation_after_train_shard = 3
        resumed = []

        def generated(prompt, **kwargs):
            resumed.append(kwargs["output_dir"].parent.name)
            return self.generate(prompt, **kwargs)

        with patch("data_prep.refine_corpus.generate", side_effect=generated):
            self.assertEqual(run(self.args), 0)
        self.assertEqual(resumed, ["train-3", "val-0", "val-1", "test-0", "test-1",
                                   "train-4", "train-5", "train-6", "train-7"])
        manifest = json.loads((self.output / "run_manifest.json").read_text())
        self.assertEqual(manifest["processing_order"], ["train-shard1.jsonl", "train-shard2.jsonl",
                         "train-shard3.jsonl", "val.jsonl", "test.jsonl", "train-shard4.jsonl",
                         "train-shard5.jsonl", "train-shard6.jsonl", "train-shard7.jsonl"])
        self.assertEqual(manifest["completed"], 12)

    def test_quota_fallback_and_nonquota_errors(self):
        p = self.root / "failure"
        p.mkdir()
        (p / "stderr.txt").write_text("You've hit your usage limit")
        self.assertEqual(quota_resume_at(p, now=1000), 19120)
        (p / "stderr.txt").write_text("Network disconnected")
        self.assertIsNone(quota_resume_at(p, now=1000))

    def test_stop_after_test_never_processes_deferred_training_even_on_resume(self):
        self.args.evaluation_after_train_shard = 3
        self.args.stop_after_file = "test.jsonl"
        calls = []

        def generated(prompt, **kwargs):
            calls.append(kwargs["output_dir"].parent.name)
            return self.generate(prompt, **kwargs)

        with patch("data_prep.refine_corpus.generate", side_effect=generated):
            self.assertEqual(run(self.args), 0)
        self.assertEqual(calls, ["train-0", "train-1", "train-2", "train-3",
                                 "val-0", "val-1", "test-0", "test-1"])
        manifest = json.loads((self.output / "run_manifest.json").read_text())
        self.assertEqual(manifest["status"], "stopped_after_file")
        self.assertEqual(manifest["completed"], 8)
        self.assertFalse((self.output / "train-shard4.jsonl.partial").exists())
        with patch("data_prep.refine_corpus.generate") as model:
            self.assertEqual(run(self.args), 0)
            model.assert_not_called()

    def test_total_limit_stops_mid_shard_and_survives_resume(self):
        self.args.evaluation_after_train_shard = 3
        self.args.stop_at_total = 1
        with patch("data_prep.refine_corpus.generate", side_effect=self.generate) as model:
            self.assertEqual(run(self.args), 0)
            self.assertEqual(model.call_count, 1)
        manifest = json.loads((self.output / "run_manifest.json").read_text())
        self.assertEqual(manifest["completed"], 1)
        self.assertEqual(manifest["status"], "stopped_at_total")
        self.assertTrue((self.output / "train-shard1.jsonl.partial").exists())
        self.assertFalse((self.output / "train-shard1.jsonl").exists())
        with patch("data_prep.refine_corpus.generate") as model:
            self.assertEqual(run(self.args), 0)
            model.assert_not_called()
        # Raising the operational limit resumes from the saved record, rather
        # than treating this as a change to immutable generation configuration.
        self.args.stop_at_total = 9
        with patch("data_prep.refine_corpus.generate", side_effect=self.generate) as model:
            self.assertEqual(run(self.args), 0)
            self.assertEqual(model.call_count, 8)
        manifest = json.loads((self.output / "run_manifest.json").read_text())
        self.assertEqual(manifest["completed"], 9)
        self.assertEqual(manifest["files"]["test.jsonl"]["completed"], 2)
        self.assertEqual(manifest["files"]["train-shard5.jsonl"]["completed"], 0)

    def test_total_limit_on_file_boundary_finalizes_file_without_next_request(self):
        self.args.stop_at_total = 2
        with patch("data_prep.refine_corpus.generate", side_effect=self.generate) as model:
            self.assertEqual(run(self.args), 0)
            self.assertEqual(model.call_count, 2)
        self.assertTrue((self.output / "train-shard1.jsonl").exists())
        self.assertFalse((self.output / "train-shard2.jsonl.partial").exists())

    def test_real_capacity_error_schedules_retry_and_sends_slack_alert(self):
        self.args.notify_errors = True

        def capacity(prompt, **kwargs):
            directory = kwargs["output_dir"]
            directory.mkdir(parents=True)
            (directory / "events.jsonl").write_text(
                '{"type":"error","message":"Selected model is at capacity. Please try a different model."}\n'
                '{"type":"turn.failed","error":{"message":"Selected model is at capacity. Please try a different model."}}\n')
            raise GenerationError("Codex exited with status 1; inspect stderr.txt and events.jsonl.")

        with patch("data_prep.refine_corpus.time.time", return_value=1000), \
             patch("data_prep.refine_corpus.generate", side_effect=capacity) as model, \
             patch("utils.refinement_progress.notify_error") as notify:
            self.assertEqual(run(self.args), CONTINUE)
            self.assertEqual(model.call_count, 1)
            self.assertEqual(notify.call_count, 1)
            manifest = json.loads((self.output / "run_manifest.json").read_text())
            self.assertEqual(manifest["status"], "waiting_for_capacity")
            self.assertEqual(manifest["resume_at"], 1300)
            self.assertEqual(manifest["last_failure"]["consecutive"], 1)
            self.assertEqual(run(self.args), CONTINUE)
            manifest = json.loads((self.output / "run_manifest.json").read_text())
            self.assertEqual(manifest["resume_at"], 1600)
            self.assertEqual(manifest["last_failure"]["consecutive"], 2)
        with patch("data_prep.refine_corpus.generate", side_effect=self.generate) as model:
            self.assertEqual(run(self.args), 0)
            self.assertEqual(model.call_count, 12)

    def test_transient_classifier_does_not_retry_security_or_auth_failures(self):
        path = self.root / "error"
        path.mkdir()
        events = path / "events.jsonl"
        for message in ("Authentication failed", "Memory configuration rejected", "Tool use detected"):
            events.write_text(json.dumps({"type": "error", "message": message}) + "\n")
            self.assertIsNone(transient_failure(path, GenerationError("failure")))
        events.write_text(json.dumps({"type": "turn.failed", "error": {"message": "stream disconnected"}}) + "\n")
        self.assertEqual(transient_failure(path, GenerationError("failure"))[0], "service")
        self.assertEqual(transient_failure(path, GenerationError("Codex exited with status 124"))[0], "service")

    def test_format_retries_are_bounded_and_counted(self):
        def malformed(prompt, **kwargs):
            kwargs["output_dir"].mkdir(parents=True)
            return "Who? Where? When?", {"usage": {"input_tokens": 10, "output_tokens": 4}}

        with patch("data_prep.refine_corpus.generate", side_effect=malformed) as model:
            with self.assertRaisesRegex(ValueError, "format checks"):
                run(self.args)
            self.assertEqual(model.call_count, 3)
        manifest = json.loads((self.output / "run_manifest.json").read_text())
        self.assertEqual(manifest["new_generations"], 3)
        self.assertEqual(manifest["usage_new_generations"]["input_tokens"], 30)
        self.assertEqual(manifest["completed"], 0)

    def test_only_torn_final_line_is_repaired(self):
        path = self.root / "partial.jsonl"
        original = self.rows["train"][0]
        line = json.dumps(clean_record(original, "Who, where, and when?")) + "\n"
        path.write_text(line + '{"id":')
        self.assertEqual(saved_prefix(path, self.rows["train"], repair=True), 1)
        self.assertEqual(path.read_text(), line)
        record = json.loads(line)
        record["context"] = "Changed source"
        path.write_text(json.dumps(record) + "\n")
        with self.assertRaisesRegex(ValueError, "source annotations"):
            saved_prefix(path, self.rows["train"], repair=True)

    def test_prepare_and_cross_split_leakage_make_no_model_calls(self):
        self.args.prepare_only = True
        with patch("data_prep.refine_corpus.generate") as model:
            self.assertEqual(run(self.args), 0)
            model.assert_not_called()
        row = self.rows["val"][0]
        row["context"] = self.rows["train"][0]["context"]
        row["context_id"] = self.rows["train"][0]["context_id"]
        row["subquestions"][0]["answers"]["answer_start"] = [row["context"].index("Alice")]
        (self.source / "val.jsonl").write_text(json.dumps(row) + "\n")
        self.args.output_dir = self.root / "another-output"
        with self.assertRaisesRegex(ValueError, "crosses"):
            run(self.args)


if __name__ == "__main__":
    unittest.main()

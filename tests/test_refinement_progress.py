from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from utils.refinement_progress import EDT, FILES, error_report_text, next_report_at, notify_error, progress_snapshot, report_text, run


class RefinementProgressTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.output = Path(self.temp.name).resolve()
        self.manifest = {"status": "running", "files": {
            filename: {"total": 2, "completed": 0} for _, filename in FILES}}
        (self.output / "run_manifest.json").write_text(json.dumps(self.manifest))
        self.now = datetime(2026, 10, 29, 5, 30, tzinfo=timezone.utc).timestamp()

    def tearDown(self):
        self.temp.cleanup()

    def test_first_report_is_3am_edt_not_est(self):
        scheduled = datetime.fromtimestamp(next_report_at(self.now), timezone.utc)
        self.assertEqual(scheduled, datetime(2026, 10, 29, 7, tzinfo=timezone.utc))
        local = scheduled.astimezone(EDT)
        self.assertEqual(local.hour, 3)
        self.assertEqual(local.utcoffset().total_seconds(), -4 * 3600)
        for index in range(8):
            following = next_report_at(scheduled.timestamp() + index * 3 * 3600)
            self.assertEqual(following, scheduled.timestamp() + (index + 1) * 3 * 3600)

    def test_counts_complete_lines_in_current_outputs_not_stale_manifest(self):
        (self.output / "train-shard1.jsonl.partial").write_text('{}\n{}\n{"unfinished":')
        (self.output / "val.jsonl").write_text('{}\n')
        manifest, counts = progress_snapshot(self.output)
        self.assertEqual(counts["train1"]["completed"], 2)
        self.assertEqual(counts["val"]["completed"], 1)
        message = report_text(manifest, counts, {"train1": 1}, self.now)
        self.assertIn("train1: 2/2 (+1 since previous report)", message)
        for label, _ in FILES:
            self.assertIn(f"{label}:", message)

    def test_scheduling_does_not_send_immediate_message(self):
        with patch("utils.refinement_progress.time.time", return_value=self.now), \
             patch("utils.refinement_progress.schedule_report", return_value="123") as submit, \
             patch("utils.refinement_progress.slack_notify") as slack:
            self.assertEqual(run(self.output, schedule_only=True), 0)
            slack.assert_not_called()
            submit.assert_called_once_with(self.output, next_report_at(self.now))
            with self.assertRaisesRegex(ValueError, "already scheduled"):
                run(self.output, schedule_only=True)

    def test_report_queues_next_and_prevents_duplicate_slot(self):
        slot = int(self.now) - 1
        with patch("utils.refinement_progress.time.time", return_value=self.now), \
             patch("utils.refinement_progress.schedule_report", return_value="123") as submit, \
             patch("utils.refinement_progress.slack_notify", return_value=200) as slack:
            self.assertEqual(run(self.output, slot=slot), 0)
            self.assertEqual(run(self.output, slot=slot), 0)
            self.assertEqual(slack.call_count, 1)
            self.assertEqual(submit.call_count, 1)
        state = json.loads((self.output / "slack_reports.json").read_text())
        self.assertEqual(state["next_job_id"], "123")
        self.assertEqual(state["last_http_status"], 200)

    def test_no_early_message_and_webhook_failure_keeps_next_report(self):
        with patch("utils.refinement_progress.time.time", return_value=self.now), \
             patch("utils.refinement_progress.schedule_report", return_value="123") as submit, \
             patch("utils.refinement_progress.slack_notify", return_value=None) as slack:
            with self.assertRaisesRegex(ValueError, "before"):
                run(self.output, slot=int(self.now) + 60)
            slack.assert_not_called()
            submit.assert_not_called()
            self.assertEqual(run(self.output, slot=int(self.now) - 1), 1)
            submit.assert_called_once()
        self.assertEqual(json.loads((self.output / "slack_reports.json").read_text())["next_job_id"], "123")

    def test_completed_corpus_sends_final_report_without_rescheduling(self):
        for _, filename in FILES:
            (self.output / filename).write_text('{}\n{}\n')
        with patch("utils.refinement_progress.time.time", return_value=self.now), \
             patch("utils.refinement_progress.schedule_report") as submit, \
             patch("utils.refinement_progress.slack_notify", return_value=200) as slack:
            self.assertEqual(run(self.output, slot=int(self.now) - 1), 0)
            submit.assert_not_called()
            slack.assert_called_once()

    def test_intentional_stop_sends_final_report_without_rescheduling(self):
        self.manifest["status"] = "stopped_after_file"
        (self.output / "run_manifest.json").write_text(json.dumps(self.manifest))
        with patch("utils.refinement_progress.time.time", return_value=self.now), \
             patch("utils.refinement_progress.schedule_report") as submit, \
             patch("utils.refinement_progress.slack_notify", return_value=200) as slack:
            self.assertEqual(run(self.output, slot=int(self.now) - 1), 0)
            submit.assert_not_called()
            slack.assert_called_once()

    def test_total_limit_sends_final_report_without_rescheduling(self):
        self.manifest.update({"status": "stopped_at_total", "stop_at_total": 10})
        (self.output / "run_manifest.json").write_text(json.dumps(self.manifest))
        with patch("utils.refinement_progress.time.time", return_value=self.now), \
             patch("utils.refinement_progress.schedule_report") as submit, \
             patch("utils.refinement_progress.slack_notify", return_value=200) as slack:
            self.assertEqual(run(self.output, slot=int(self.now) - 1), 0)
            submit.assert_not_called()
            self.assertIn("Requested stopping total: 10 records", slack.call_args.args[0])

    def test_stop_file_and_dry_run_do_not_send_or_schedule(self):
        with patch("utils.refinement_progress.slack_notify") as slack, \
             patch("utils.refinement_progress.schedule_report") as submit:
            self.assertEqual(run(self.output, dry_run=True), 0)
            (self.output / "STOP_SLACK_REPORTS").touch()
            self.assertEqual(run(self.output, slot=0), 0)
            slack.assert_not_called()
            submit.assert_not_called()

    def test_error_alert_contains_reason_and_retry_time(self):
        manifest = {"status": "waiting_for_capacity", "completed": 760, "total": 23120,
                    "resume_at": next_report_at(self.now),
                    "last_failure": {"reason": "Terra is temporarily at capacity.", "record_id": "test-record"}}
        text = error_report_text(manifest, self.now)
        self.assertIn("Terra is temporarily at capacity", text)
        self.assertIn("760/23,120", text)
        self.assertIn("03:00:00 AM EDT", text)
        with patch("utils.refinement_progress.slack_notify", return_value=200) as slack:
            self.assertEqual(notify_error(manifest), 200)
            slack.assert_called_once()
        manifest["status"] = "failed"
        self.assertIn("none scheduled", error_report_text(manifest, self.now))


if __name__ == "__main__":
    unittest.main()

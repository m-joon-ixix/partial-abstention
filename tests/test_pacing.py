from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from data_prep.pacing import RequestPacer, calibrate, save_json
from data_prep.refine_corpus import quota_resume_at


class PacingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.now = 1000.0
        self.policy = {"initial_interval_seconds": 20, "steady_interval_seconds": 10,
                       "switch_at": 2000, "window_minutes": 300}
        save_json(self.root / "pacing.json", self.policy)

    def tearDown(self):
        self.temp.cleanup()

    def sleep(self, seconds):
        self.now += seconds

    def pacer(self):
        return RequestPacer(self.root, clock=lambda: self.now, sleep=self.sleep)

    def test_start_spacing_includes_generation_time_and_survives_restart(self):
        p = self.pacer()
        self.assertTrue(p.acquire(3000))
        self.now += 5  # Simulate a five-second CLI call.
        self.assertTrue(p.acquire(3000))
        self.assertEqual(self.now, 1020)
        self.now += 5
        self.assertTrue(self.pacer().acquire(3000))
        self.assertEqual(self.now, 1040)

    def test_hot_reload_and_fresh_window_interval_without_burst(self):
        p = self.pacer()
        p.acquire(3000)
        self.policy["initial_interval_seconds"] = 30
        save_json(self.root / "pacing.json", self.policy)
        p.acquire(3000)
        self.assertEqual(self.now, 1030)
        self.now = 2000
        p.acquire(3000)
        p.acquire(3000)
        self.assertEqual(self.now, 2010)
        self.assertEqual(p.status()["phase"], "fresh_windows")

    def test_time_budget_defers_request_and_invalid_policy_fails_closed(self):
        p = self.pacer()
        p.acquire(3000)
        self.assertFalse(p.acquire(1010))
        self.assertEqual(self.now, 1000)
        self.policy["initial_interval_seconds"] = -1
        save_json(self.root / "pacing.json", self.policy)
        with self.assertRaisesRegex(ValueError, "Invalid pacing"):
            p.acquire(3000)

    def test_quota_retry_uses_calibrated_reset_if_server_omits_it(self):
        (self.root / "events.jsonl").write_text('{"type":"error","message":"usage limit reached"}\n')
        self.assertEqual(quota_resume_at(self.root, now=1000, fallback_reset=1600), 1720)
        p = self.pacer()
        self.assertEqual(p.next_reset_at(), 2000)
        self.now = 2000
        self.assertEqual(p.next_reset_at(), 20000)

    def test_calibration_uses_remaining_budget_and_distinct_future_rate(self):
        entries = []
        # Sixty percent consumed across 57 requests in 95 minutes.
        for index, stamp in enumerate(list(range(4300, 10000, 100)) + [10010, 10020]):
            directory = self.root / f"request-{index}"
            directory.mkdir()
            (directory / "metadata.json").write_text(json.dumps({
                "created_at_utc": datetime.fromtimestamp(stamp, timezone.utc).isoformat()}))
            entries.append({"directory": str(directory)})
        (self.root / "request_usage.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in entries))
        with patch("data_prep.pacing.time.time", return_value=10060):
            policy = calibrate(self.root, observed_at=10000, used_percent=60,
                               elapsed_minutes=95, target_minutes=290, window_minutes=300)
        self.assertEqual(policy["observed_requests"], 57)
        self.assertEqual(policy["requests_after_observation"], 2)
        self.assertAlmostEqual(policy["initial_interval_seconds"], 11640 / 35)
        self.assertAlmostEqual(policy["steady_interval_seconds"], 17400 / 95)
        self.assertEqual(policy["switch_at"], 22300)


if __name__ == "__main__":
    unittest.main()

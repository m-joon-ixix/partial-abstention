"""Persistent request spacing calibrated from an observed subscription window."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time


def save_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


class RequestPacer:
    def __init__(self, output, *, clock=None, sleep=None):
        self.policy_path = output / "pacing.json"
        self.state_path = output / "pacing_state.json"
        self.clock = clock or time.time
        self.sleep = sleep or time.sleep
        state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
        self.last_started_at = state.get("last_request_started_at", 0)

    def policy(self):
        if not self.policy_path.exists():
            return None
        policy = json.loads(self.policy_path.read_text())
        for field in ("initial_interval_seconds", "steady_interval_seconds", "switch_at"):
            if not isinstance(policy.get(field), (int, float)) or not math.isfinite(policy[field]) or policy[field] <= 0:
                raise ValueError(f"Invalid pacing setting: {field}")
        return policy

    def status(self):
        policy = self.policy()
        if policy is None:
            return {"enabled": False, "interval_seconds": 0}
        initial = self.clock() < policy["switch_at"]
        interval = policy["initial_interval_seconds"] if initial else policy["steady_interval_seconds"]
        return {"enabled": True, "interval_seconds": interval,
                "phase": "remaining_current_window" if initial else "fresh_windows",
                "estimated_first_exhaustion_at": policy.get("estimated_first_exhaustion_at"),
                "estimated_first_reset_at": policy["switch_at"]}

    def due_at(self):
        return self.last_started_at + self.status()["interval_seconds"]

    def next_reset_at(self):
        policy = self.policy()
        if policy is None:
            return None
        first = policy["switch_at"]
        now = self.clock()
        if now < first:
            return first
        period = policy.get("window_minutes", 300) * 60
        return first + (math.floor((now - first) / period) + 1) * period

    def acquire(self, deadline):
        while True:
            now = self.clock()
            due = self.due_at()
            if max(now, due) >= deadline:
                return False
            if due <= now:
                self.last_started_at = now
                save_json(self.state_path, {"last_request_started_at": now})
                return True
            self.sleep(min(1, due - now))


def calibrate(output, *, observed_at, used_percent, elapsed_minutes, target_minutes, window_minutes):
    if not (0 < used_percent < 100 and 0 < elapsed_minutes < target_minutes < window_minutes):
        raise ValueError("Require 0 < used < 100 and elapsed < target < window")
    cutoff = observed_at - elapsed_minutes * 60
    observed, subsequent = 0, 0
    with (output / "request_usage.jsonl").open() as stream:
        entries = [json.loads(line) for line in stream if line.endswith("\n")]
    # The ledger is chronological. Read only metadata around this observation,
    # avoiding a traversal of all historical generation artifacts.
    for entry in reversed(entries):
        metadata = json.loads((Path(entry["directory"]) / "metadata.json").read_text())
        start = datetime.fromisoformat(metadata["created_at_utc"]).timestamp()
        if start < cutoff:
            break
        if start <= observed_at:
            observed += 1
        else:
            subsequent += 1
    if observed == 0:
        raise ValueError("No generation requests in the observed window")
    first_target = observed_at + (target_minutes - elapsed_minutes) * 60
    first_reset = observed_at + (window_minutes - elapsed_minutes) * 60
    # Reserve one additional request for the call interrupted while stopping the
    # old worker. Usage percentages and per-request usage remain estimates.
    remaining_requests = observed * (100 - used_percent) / used_percent - subsequent - 1
    now = time.time()
    if remaining_requests <= 0 or now >= first_target:
        raise ValueError("The observation is too old to calibrate remaining-window pacing")
    policy = {
        "version": 1, "observed_at": observed_at, "observed_used_percent": used_percent,
        "observed_elapsed_minutes": elapsed_minutes, "observed_requests": observed,
        "requests_after_observation": subsequent, "target_exhaustion_minutes": target_minutes,
        "window_minutes": window_minutes, "estimated_first_exhaustion_at": first_target,
        "switch_at": first_reset, "initial_interval_seconds": (first_target - now) / remaining_requests,
        "steady_interval_seconds": target_minutes * 60 / (observed * 100 / used_percent),
        "calibrated_at_utc": datetime.fromtimestamp(now, timezone.utc).isoformat(),
        "limitation": "Estimated from user-observed usage; other activity and caching can change consumption.",
    }
    save_json(output / "pacing.json", policy)
    return policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--observed-at", required=True, help="ISO timestamp, including UTC offset")
    parser.add_argument("--used-percent", type=float, required=True)
    parser.add_argument("--elapsed-minutes", type=float, required=True)
    parser.add_argument("--target-minutes", type=float, default=290)
    parser.add_argument("--window-minutes", type=float, default=300)
    args = parser.parse_args()
    stamp = datetime.fromisoformat(args.observed_at)
    if stamp.tzinfo is None:
        parser.error("Observation timestamp must include a UTC offset")
    print(json.dumps(calibrate(args.output_dir.resolve(), observed_at=stamp.timestamp(),
                               used_percent=args.used_percent, elapsed_minutes=args.elapsed_minutes,
                               target_minutes=args.target_minutes, window_minutes=args.window_minutes), indent=2))


if __name__ == "__main__":
    main()

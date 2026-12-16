"""Report corpus refinement to Slack on a fixed three-hour EDT schedule."""

import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import time

from .slack import ROOT, slack_notify


EDT = timezone(timedelta(hours=-4), "EDT")
INTERVAL = 3 * 3600
# 03:00 EDT = 07:00 UTC, one hour after a UTC three-hour boundary.
UTC_PHASE = 3600
FILES = [(f"train{i}", f"train-shard{i}.jsonl") for i in range(1, 8)] + [
    ("val", "val.jsonl"), ("test", "test.jsonl")]


def next_report_at(now):
    return (math.floor((now - UTC_PHASE) / INTERVAL) + 1) * INTERVAL + UTC_PHASE


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def completed_lines(output, filename):
    # A partial file can be renamed while the reporter opens it. Retry the path
    # lookup, and count only complete lines; a request in flight is not completed.
    for _ in range(3):
        final = output / filename
        path = final if final.exists() else output / (filename + ".partial")
        try:
            with path.open("rb") as stream:
                return sum(line.endswith(b"\n") for line in stream)
        except FileNotFoundError:
            continue
    return 0


def progress_snapshot(output):
    manifest = json.loads((output / "run_manifest.json").read_text())
    counts = {}
    for label, filename in FILES:
        state = manifest["files"][filename]
        counts[label] = {"completed": completed_lines(output, filename), "total": state["total"]}
    return manifest, counts


def report_text(manifest, counts, previous, now):
    total = sum(state["completed"] for state in counts.values())
    target = sum(state["total"] for state in counts.values())
    stamp = datetime.fromtimestamp(now, EDT).strftime("%Y-%m-%d %I:%M %p EDT")
    lines = [f"*Terra / medium refinement — {stamp}*", f"Status: {manifest['status']}",
             f"Total refined records: {total:,}/{target:,}",
             "Completed records by split/shard (includes reused refinements):"]
    pacing = manifest.get("pacing", {})
    if manifest.get("stop_at_total"):
        lines.insert(3, f"Requested stopping total: {manifest['stop_at_total']:,} records")
    if pacing.get("enabled"):
        lines.insert(3, f"Pace: at least {pacing['interval_seconds']:.1f}s between new requests")
    for label, state in counts.items():
        delta = state["completed"] - previous.get(label, 0)
        lines.append(f"{label}: {state['completed']:,}/{state['total']:,} (+{delta:,} since previous report)")
    if manifest.get("status") != "running" and manifest.get("last_failure", {}).get("reason"):
        lines.append(f"Reason: {manifest['last_failure']['reason']}")
    if manifest.get("status", "").startswith("waiting_for_") and manifest.get("resume_at"):
        reset = datetime.fromtimestamp(manifest["resume_at"], EDT).strftime("%Y-%m-%d %I:%M %p EDT")
        lines.append(f"Scheduled retry: {reset}")
    return "\n".join(lines)


def error_report_text(manifest, now):
    failure = manifest.get("last_failure", {})
    reason = failure.get("reason") or manifest.get("error") or "Unspecified error; inspect the job log."
    stamp = datetime.fromtimestamp(now, EDT).strftime("%Y-%m-%d %I:%M %p EDT")
    lines = [f"*Terra / medium refinement error — {stamp}*", f"Status: {manifest['status']}",
             f"Reason: {reason}", f"Saved progress: {manifest['completed']:,}/{manifest['total']:,}"]
    if failure.get("record_id"):
        lines.append(f"Record: {failure['record_id']}")
    if manifest.get("resume_at") and manifest["status"].startswith("waiting_for_"):
        retry = datetime.fromtimestamp(manifest["resume_at"], EDT).strftime("%Y-%m-%d %I:%M:%S %p EDT")
        lines.append(f"Next retry planned for: {retry} (Slurm start may be delayed)")
    else:
        lines.append("Next retry: none scheduled; intervention is required.")
    return "\n".join(lines)


def notify_error(manifest):
    status = slack_notify(error_report_text(manifest, time.time()))
    print(f"Slack error notification HTTP status: {status}", flush=True)
    return status


def schedule_report(output, slot):
    env = os.environ.copy()
    project = output.parent.parent
    env["PART_ABS_ROOT"] = str(project)
    env["PART_ABS_REPORT_SLOT"] = str(slot)
    delay = max(1, math.ceil(slot - time.time()))
    result = subprocess.run([
        "sbatch", "--parsable", f"--begin=now+{delay}seconds", "--export=ALL",
        f"--output={project / 'logs' / 'refine-progress-%j.out'}",
        str(ROOT / "jobs/unity/notify_refinement.sbatch"),
    ], env=env, cwd=ROOT, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"Slack report scheduling failed: {result.stderr.strip()}")
    job_id = result.stdout.strip().split(";")[0]
    if not job_id.isdigit():
        raise ValueError("Unexpected Slurm job ID")
    return job_id


def run(output, *, schedule_only=False, dry_run=False, slot=None):
    output = output.resolve()
    manifest, counts = progress_snapshot(output)
    now = time.time()
    state_path = output / "slack_reports.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"previous_counts": {}}
    text = report_text(manifest, counts, state["previous_counts"], now)
    if dry_run:
        print(text)
        print("Next report:", datetime.fromtimestamp(next_report_at(now), EDT).isoformat())
        return 0
    with (output / ".slack-report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(state_path.read_text()) if state_path.exists() else {"previous_counts": {}}
        if (output / "STOP_SLACK_REPORTS").exists():
            print("Slack reporting stopped by STOP_SLACK_REPORTS")
            return 0
        if schedule_only:
            if state.get("next_report_at", 0) > now:
                raise ValueError("A future report is already scheduled; cancel it before scheduling another")
            next_slot = next_report_at(now)
            state.update({"timezone": "EDT (UTC-4)", "next_report_at": next_slot,
                          "next_job_id": schedule_report(output, next_slot)})
            atomic_json(state_path, state)
            print(json.dumps({"job_id": state["next_job_id"],
                              "first_report": datetime.fromtimestamp(next_slot, EDT).isoformat()}))
            return 0
        if slot is None:
            raise ValueError("A scheduled report slot is required")
        if slot > now + 1:
            raise ValueError("Refusing to send before the requested report time")
        if state.get("last_attempted_slot", 0) >= slot:
            print("This report slot was already attempted; no duplicate message sent")
            return 0
        finished = (manifest.get("status") in ("stopped_after_file", "stopped_at_total")
                    or all(state["completed"] == state["total"] for state in counts.values()))
        # Queue the next report before posting, so a webhook failure or a process
        # interruption cannot silently stop the rest of the reporting schedule.
        if not finished:
            next_slot = next_report_at(now)
            state.update({"next_report_at": next_slot, "next_job_id": schedule_report(output, next_slot)})
        else:
            state.pop("next_report_at", None)
            state.pop("next_job_id", None)
        state["last_attempted_slot"] = slot
        atomic_json(state_path, state)
        text = report_text(manifest, counts, state["previous_counts"], now)
        status = slack_notify(text)
        state["last_http_status"] = status
        state["last_attempted_at"] = datetime.fromtimestamp(now, timezone.utc).isoformat()
        if status == 200:
            state["previous_counts"] = {label: item["completed"] for label, item in counts.items()}
        atomic_json(state_path, state)
        print(f"Slack report HTTP status: {status}; next job: {state.get('next_job_id', 'none (corpus complete)')}")
        return 0 if status == 200 else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--schedule-only", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--slot", type=int)
    args = parser.parse_args()
    return run(args.output_dir, schedule_only=args.schedule_only, dry_run=args.dry_run, slot=args.slot)


if __name__ == "__main__":
    raise SystemExit(main())

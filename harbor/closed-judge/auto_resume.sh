#!/usr/bin/env bash
# Unattended Terra v3 judging across subscription usage windows.
#
#   PART_ABS_JUDGE_INPUT=<bundle>/judge-v3/input [PART_ABS_JUDGE_WORKERS=8] \
#     setsid nohup bash harbor/closed-judge/auto_resume.sh >> <log> 2>&1 &
#
# Loop: run.sh -> if the run stopped on the Codex usage limit, read "try again at H:MM AM/PM" (UTC,
# the container clock), wait until 2 min after it, rerun. Any other stop (5 failures in a row, login,
# Docker, an unreadable reset time, 3 runs in a row with no progress) ends the loop for a human to
# look at. When every batch is complete, one pass with PART_ABS_JUDGE_RETRY_FAILED=1 retries the
# failed cases, then collect -> score -> report run (no usage).
#
# Optional PART_ABS_AUTO_START_AT=<date, e.g. 2026-11-12T05:05Z>: wait for a known reset before the first run.
#
# Stop gracefully: touch <results>/STOP (no new window is started; a running window finishes).
# Stop now:        kill -TERM -- -<pgid in <results>/auto_resume.pid>, then check `docker ps`.
# Windows is kept awake for the whole loop, including the waits.
#
# Test hooks: PART_ABS_AUTO_RUN (command instead of run.sh), PART_ABS_AUTO_STDOUT (verifier stdout
# file instead of the newest Harbor one), PART_ABS_AUTO_TICK (seconds per wait step, default 60),
# PART_ABS_AUTO_NOW (fixed "now" for the parser), PART_ABS_AUTO_BUFFER_MIN (default 2), PART_ABS_AUTO_NO_AWAKE=1, PART_ABS_AUTO_NO_REPORT=1.
set -uo pipefail
task="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$task/../.." && pwd)"
cd "$root"
input="$(cd "${PART_ABS_JUDGE_INPUT:?set PART_ABS_JUDGE_INPUT}" && pwd)"
results="${PART_ABS_JUDGE_OUTPUT:-$(dirname "$input")/results}"
mkdir -p "$results"
results="$(cd "$results" && pwd)"
export PART_ABS_JUDGE_INPUT="$input" PART_ABS_JUDGE_OUTPUT="$results"
run_cmd="${PART_ABS_AUTO_RUN:-bash $task/run.sh}"
tick="${PART_ABS_AUTO_TICK:-60}"
python="$root/.venv/bin/python"
total="$(jq '.batches | length' "$input/manifest.json")"

log() { echo "[auto $(date -u +%FT%TZ)] $*"; }
# Epoch -> ISO time (UTC); GNU date takes -d @epoch, BSD/macOS date takes -r epoch.
iso_utc() { date -u -d "@$1" +%FT%TZ 2>/dev/null || date -u -r "$1" +%FT%TZ; }
accepted() { find "$results" -path '*/cases/*/accepted.json' 2>/dev/null | wc -l; }
completed() { find "$results" -maxdepth 2 -name complete.json 2>/dev/null | wc -l; }
failed_in_complete() {
  local n=0 f
  for f in "$results"/batch-*/complete.json; do [[ -f $f ]] && n=$((n + $(jq .failed "$f"))); done
  echo "$n"
}
stopped() { [[ -f "$results/STOP" ]]; }

# Prints the epoch (UTC) 2 minutes after the reset time in a usage-limit stop line; fails otherwise.
reset_epoch() {
  "$python" - "$1" "${PART_ABS_AUTO_NOW:-}" "${PART_ABS_AUTO_BUFFER_MIN:-2}" <<'PY'
import re, sys
from datetime import datetime, timedelta, timezone
text, now, buffer = sys.argv[1], sys.argv[2], int(sys.argv[3])
now = datetime.fromisoformat(now) if now else datetime.now(timezone.utc)
m = re.search(r"try again (?:on |at )?(?:([A-Z][a-z]{2,8}\.? \d{1,2}(?:st|nd|rd|th)?,? (?:\d{4},? )?)(?:at )?)?(\d{1,2}:\d{2} ?[AP]M)", text)
if not m:
    sys.exit(1)
clock = datetime.strptime(m.group(2).replace(" ", ""), "%I:%M%p").time()
if m.group(1):  # e.g. "Nov 13th, 1:00 PM" (weekly limit)
    day = re.sub(r"(st|nd|rd|th)|[.,]", "", m.group(1)).split()
    month = datetime.strptime(day[0][:3], "%b").month
    year = int(day[2]) if len(day) > 2 else now.year
    when = datetime(year, month, int(day[1]), clock.hour, clock.minute, tzinfo=timezone.utc)
    if when < now - timedelta(days=180):
        when = when.replace(year=when.year + 1)
else:
    when = datetime.combine(now.date(), clock, timezone.utc)
    if when <= now - timedelta(minutes=10):
        when += timedelta(days=1)
if when > now + timedelta(days=8):
    sys.exit(1)
print(int((when + timedelta(minutes=buffer)).timestamp()))
PY
}

wait_until() {
  log "waiting until $(iso_utc "$1") for the usage window to reset"
  while (( $(date +%s) < $1 )); do
    stopped && { log "STOP file found; exiting."; exit 0; }
    sleep "$tick"
  done
}

if [[ -z "${PART_ABS_AUTO_NO_AWAKE:-}" ]]; then
  # shellcheck source=../keep_awake.sh
  source "$task/../keep_awake.sh"
  keep_awake_start
  trap 'keep_awake_stop' EXIT
fi
echo "$(ps -o pgid= $$ | tr -d ' ')" > "$results/auto_resume.pid"
rm -f "$results/STOP"
log "start: $(accepted) judgments, $(completed)/$total batches complete"

retry="" retry_done="" no_progress=0
if [[ -n "${PART_ABS_AUTO_START_AT:-}" ]]; then wait_until "$(date -u -d "$PART_ABS_AUTO_START_AT" +%s 2>/dev/null ||
  "$python" -c 'import sys, datetime as d; print(int(d.datetime.fromisoformat(sys.argv[1].replace("Z", "+00:00")).timestamp()))' "$PART_ABS_AUTO_START_AT")"; fi
while :; do
  stopped && { log "STOP file found; exiting."; exit 0; }
  if (( $(completed) == total )); then
    [[ -n "$retry_done" || "$(failed_in_complete)" == 0 ]] && break
    [[ -z "$retry" ]] && log "all batches complete; one more pass for $(failed_in_complete) failed case(s)"
    retry=1
  fi
  before="$(accepted)"
  marker="$results/.run-start"; touch "$marker"  # find -newer works with GNU and BSD find
  log "run: $before judgments, $(completed)/$total batches complete${retry:+ (retrying failed cases)}"
  PART_ABS_JUDGE_RETRY_FAILED="$retry" $run_cmd
  status=$?
  if [[ -n "${PART_ABS_AUTO_STDOUT:-}" ]]; then
    out="$PART_ABS_AUTO_STDOUT"
  else
    out="$(find "$root/outputs/harbor-judge" -name test-stdout.txt -newer "$marker" -print0 2>/dev/null \
           | xargs -0 ls -t 2>/dev/null | head -1)"
  fi
  last="$( [[ -n "$out" && -f "$out" ]] && grep -a '^Stopped:' "$out" | tail -1 )"
  after="$(accepted)"
  log "run ended (exit $status): +$((after - before)) judgments, $(completed)/$total batches complete"
  if (( after == before )); then no_progress=$((no_progress + 1)); else no_progress=0; fi
  if [[ -n "$retry" && "$last" != *"usage limit"* ]]; then
    retry_done=1; continue  # the failed-case pass is done (whatever it achieved)
  fi
  if [[ "$last" == *"usage limit"* ]]; then
    (( no_progress >= 3 )) && { log "3 runs in a row made no progress; stopping. Last: $last"; exit 1; }
    if ! epoch="$(reset_epoch "$last")"; then
      log "could not read the reset time; stopping. Last: $last"; exit 1
    fi
    (( no_progress > 0 && epoch <= $(date +%s) )) && epoch=$(( $(date +%s) + 10 * tick ))  # still limited: check again in 10 min
    wait_until "$epoch"
    continue
  fi
  if (( $(completed) == total )); then
    continue
  fi
  log "stopped for a reason other than the usage limit; leaving it for a human. Last: ${last:-<none>}"
  exit 1
done

log "judging finished: $(accepted) judgments, $(completed)/$total batches, $(failed_in_complete) failed"
if [[ -z "${PART_ABS_AUTO_NO_REPORT:-}" ]]; then
  judge="$(dirname "$input")"
  "$python" -m evaluation.collect_judgments_v3 "$input" &&
  "$python" -m evaluation.score_v3 --gold "$root/data/test/test.jsonl" \
      --judgments "$judge/judgments-v3" --out "$judge/scores-v3" &&
  "$python" -m evaluation.report_v3 "$judge/scores-v3" --out "$judge/report.html" &&
  log "report: $judge/report.html" || { log "collect/score/report failed"; exit 1; }
fi
log "done."

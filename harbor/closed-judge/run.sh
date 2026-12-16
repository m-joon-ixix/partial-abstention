#!/usr/bin/env bash
# Host launcher: Terra v3 judging of every pending staged batch through Harbor (resumable).
#
#   PART_ABS_JUDGE_INPUT=<bundle>/judge-v3/input \
#   [PART_ABS_JUDGE_OUTPUT=<bundle>/judge-v3/results] [PART_ABS_JUDGE_WORKERS=8] \
#   [PART_ABS_JUDGE_MAX_BATCHES=1] [PART_ABS_JUDGE_RETRY_FAILED=1] \
#   bash harbor/closed-judge/run.sh
#
# Input comes from evaluation/prepare_closed_judge_batches.py. The Codex login
# ($CODEX_HOME/auth.json, default ~/.codex) is copied into a private temp dir mounted at
# /credentials; a refreshed token is copied back only if the host copy did not change meanwhile.
set -euo pipefail
task="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$task/../.." && pwd)"
# shellcheck source=../keep_awake.sh
source "$task/../keep_awake.sh"
harbor="${PART_ABS_HARBOR:-$root/.venv/bin/harbor}"
input="$(cd "${PART_ABS_JUDGE_INPUT:?set PART_ABS_JUDGE_INPUT to the staged batches folder}" && pwd)"
[[ -f "$input/manifest.json" ]] || { echo "No manifest.json in $input" >&2; exit 1; }
output="${PART_ABS_JUDGE_OUTPUT:-$(dirname "$input")/results}"
mkdir -p "$output"
output="$(cd "$output" && pwd)"
auth="${CODEX_HOME:-$HOME/.codex}/auth.json"
[[ -f "$auth" ]] || { echo "Missing Codex login ($auth)" >&2; exit 1; }
[[ "$(jq -r .auth_mode "$auth")" == chatgpt ]] || { echo "Codex is not logged in with ChatGPT; refusing." >&2; exit 1; }
[[ -n "${OPENAI_API_KEY:-}" ]] && { echo "Unset OPENAI_API_KEY first." >&2; exit 1; }

export PART_ABS_UID="$(id -u)" PART_ABS_GID="$(id -g)" PART_ABS_WORKSPACE="$root"
export PART_ABS_JUDGE_INPUT="$input" PART_ABS_JUDGE_OUTPUT="$output"
export PART_ABS_JUDGE_WORKERS="${PART_ABS_JUDGE_WORKERS:-8}"
export PART_ABS_JUDGE_MAX_BATCHES="${PART_ABS_JUDGE_MAX_BATCHES:-}"
export PART_ABS_JUDGE_RETRY_FAILED="${PART_ABS_JUDGE_RETRY_FAILED:-}"
export PART_ABS_PROXY_LOG="$output/logs/proxy"
mkdir -p "$PART_ABS_PROXY_LOG"
export PART_ABS_AUTH_DIR="$(mktemp -d "${TMPDIR:-/tmp}/pa-judge-auth.XXXXXXXX")"
chmod 700 "$PART_ABS_AUTH_DIR"
cp "$auth" "$PART_ABS_AUTH_DIR/auth.json"
cp "$auth" "$PART_ABS_AUTH_DIR/original.json"
chmod 600 "$PART_ABS_AUTH_DIR/auth.json" "$PART_ABS_AUTH_DIR/original.json"
cleanup() {
  local status=$? updated
  keep_awake_stop
  if ! cmp -s "$PART_ABS_AUTH_DIR/original.json" "$PART_ABS_AUTH_DIR/auth.json"; then
    if cmp -s "$PART_ABS_AUTH_DIR/original.json" "$auth"; then
      updated="$(mktemp "$(dirname "$auth")/.pa-auth.XXXXXXXX")"
      cp "$PART_ABS_AUTH_DIR/auth.json" "$updated"; chmod 600 "$updated"; mv "$updated" "$auth"
      echo "Copied the refreshed Codex login back to the host."
    else
      echo "WARNING: the host Codex login changed during the run; the refreshed copy was NOT copied back." >&2
      status=1
    fi
  fi
  rm -rf "$PART_ABS_AUTH_DIR"
  exit "$status"
}
trap cleanup EXIT
cd "$root"
# A crash (e.g. a reboot) leaves this task's networks behind on its fixed subnets; remove only
# empty ones, otherwise the next run fails with "Pool overlaps".
for net in $(docker network ls --format '{{.Name}}' | grep '^closed-judge__' || true); do
  if [[ "$(docker network inspect -f '{{len .Containers}}' "$net")" == 0 ]]; then docker network rm "$net" >/dev/null; fi
done
keep_awake_start
"$harbor" run -p "$task" -a nop -o outputs/harbor-judge \
  --job-name "closed-judge-$(date -u +%Y%m%dT%H%M%S)" --yes

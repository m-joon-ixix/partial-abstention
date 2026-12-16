#!/usr/bin/env bash
# Host launcher: isolated closed-model generation for one bundle through Harbor.
#
#   PART_ABS_BUNDLE=outputs/closed-test/<bundle> \
#   PART_ABS_CLAUDE_DIR=~/.claude \
#   [PART_ABS_GEN_MODELS="claude codex"] [PART_ABS_GEN_LIMIT=4] [PART_ABS_GEN_WORKERS=3] \
#   bash harbor/closed-gen/run.sh
#
# Credentials: copies of $CODEX_HOME/auth.json (default ~/.codex) and
# $PART_ABS_CLAUDE_DIR/.credentials.json (default $CLAUDE_CONFIG_DIR, else ~/.claude) go into a
# private temp dir mounted at /credentials. Refreshed tokens are copied back only if the host
# copy did not change meanwhile. Nothing is printed from either file.
set -euo pipefail
task="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$task/../.." && pwd)"
# shellcheck source=../keep_awake.sh
source "$task/../keep_awake.sh"
harbor="${PART_ABS_HARBOR:-$root/.venv/bin/harbor}"
bundle="$(cd "${PART_ABS_BUNDLE:?set PART_ABS_BUNDLE to the bundle folder}" && pwd)"
[[ -f "$bundle/plan.json" ]] || { echo "No plan.json in $bundle" >&2; exit 1; }
codex_auth="${CODEX_HOME:-$HOME/.codex}/auth.json"
claude_auth="${PART_ABS_CLAUDE_DIR:-${CLAUDE_CONFIG_DIR:-$HOME/.claude}}/.credentials.json"
models="${PART_ABS_GEN_MODELS:-claude codex}"
[[ " $models " == *" codex "* && ! -f "$codex_auth" ]] && { echo "Missing Codex login ($codex_auth)" >&2; exit 1; }
[[ " $models " == *" claude "* && ! -f "$claude_auth" ]] && { echo "Missing Claude login ($claude_auth)" >&2; exit 1; }
if [[ " $models " == *" codex "* ]] && [[ "$(jq -r .auth_mode "$codex_auth")" != chatgpt ]]; then
  echo "Codex is not logged in with ChatGPT (subscription); refusing." >&2; exit 1
fi
[[ -n "${ANTHROPIC_API_KEY:-}${OPENAI_API_KEY:-}" ]] && { echo "Unset API-key variables first." >&2; exit 1; }

export PART_ABS_UID="$(id -u)" PART_ABS_GID="$(id -g)" PART_ABS_WORKSPACE="$root" PART_ABS_BUNDLE="$bundle"
export PART_ABS_GEN_MODELS="$models" PART_ABS_GEN_LIMIT="${PART_ABS_GEN_LIMIT:-}"
export PART_ABS_GEN_WORKERS="${PART_ABS_GEN_WORKERS:-3}"
export PART_ABS_PROXY_LOG="$bundle/logs/proxy"
mkdir -p "$PART_ABS_PROXY_LOG"
export PART_ABS_AUTH_DIR="$(mktemp -d "${TMPDIR:-/tmp}/pa-gen-auth.XXXXXXXX")"
chmod 700 "$PART_ABS_AUTH_DIR"
mkdir -m 700 "$PART_ABS_AUTH_DIR/codex" "$PART_ABS_AUTH_DIR/claude" "$PART_ABS_AUTH_DIR/originals"
stage() {  # stage <host file> <name>
  [[ -f "$1" ]] || return 0
  cp "$1" "$PART_ABS_AUTH_DIR/$2"
  cp "$1" "$PART_ABS_AUTH_DIR/originals/${2//\//_}"
  chmod 600 "$PART_ABS_AUTH_DIR/$2" "$PART_ABS_AUTH_DIR/originals/${2//\//_}"
}
copy_back() {  # copy_back <host file> <name>
  local staged="$PART_ABS_AUTH_DIR/$2" original="$PART_ABS_AUTH_DIR/originals/${2//\//_}" updated
  [[ -f "$original" && -f "$staged" ]] || return 0
  cmp -s "$original" "$staged" && return 0
  if cmp -s "$original" "$1"; then
    updated="$(mktemp "$(dirname "$1")/.pa-auth.XXXXXXXX")"
    cp "$staged" "$updated"; chmod 600 "$updated"; mv "$updated" "$1"
    echo "Copied refreshed $2 back to the host login."
  else
    echo "WARNING: host $1 changed during the run; refreshed $2 was NOT copied back." >&2
    return 1
  fi
}
stage "$codex_auth" codex/auth.json
stage "$claude_auth" claude/.credentials.json
cleanup() {
  local status=$?
  keep_awake_stop
  copy_back "$codex_auth" codex/auth.json || status=1
  copy_back "$claude_auth" claude/.credentials.json || status=1
  rm -rf "$PART_ABS_AUTH_DIR"
  exit "$status"
}
trap cleanup EXIT
cd "$root"
# A crash (e.g. a reboot) leaves this task's networks behind on its fixed subnets; remove only
# empty ones, otherwise the next run fails with "Pool overlaps".
for net in $(docker network ls --format '{{.Name}}' | grep '^closed-gen__' || true); do
  if [[ "$(docker network inspect -f '{{len .Containers}}' "$net")" == 0 ]]; then docker network rm "$net" >/dev/null; fi
done
keep_awake_start
"$harbor" run -p "$task" -a nop -o outputs/harbor-gen \
  --job-name "closed-gen-$(date -u +%Y%m%dT%H%M%S)" --yes

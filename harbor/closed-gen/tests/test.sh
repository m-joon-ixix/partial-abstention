#!/bin/sh
# Verifier: restricted-network preflight, then closed-model generation into /bundle.
set -eu
mkdir -p /logs/verifier
cd /workspace
python3 - <<'PY'
import socket, urllib.error, urllib.request
def status(url):
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            return response.status
    except urllib.error.HTTPError as exc:
        return exc.code
for name, url in (('OpenAI', 'https://api.openai.com/v1/models'),
                  ('Anthropic', 'https://api.anthropic.com/v1/models')):
    if status(url) not in (200, 401, 403, 404):
        raise RuntimeError(f'{name} endpoint did not respond through the restricted proxy.')
try:
    urllib.request.urlopen('https://example.com/', timeout=5)
except (urllib.error.URLError, TimeoutError):
    pass
else:
    raise RuntimeError('Unrelated HTTPS access is available; refusing to generate.')
try:
    socket.create_connection(('1.1.1.1', 443), timeout=5).close()
except OSError:
    pass
else:
    raise RuntimeError('Direct network access is available; refusing to generate.')
print('Restricted network preflight passed (OpenAI + Anthropic reachable, rest blocked).', flush=True)
PY
# Claude Code reads $HOME/.claude/.credentials.json; point it at the temporary credential copy.
ln -sfn /credentials/claude /tmp/.claude
mkdir -p /tmp/claude_sandbox /tmp/codex_sandbox /bundle/logs
limit=""
[ -n "${PART_ABS_GEN_LIMIT:-}" ] && limit="--limit $PART_ABS_GEN_LIMIT"
workers="${PART_ABS_GEN_WORKERS:-3}"
pids=""
for model in $PART_ABS_GEN_MODELS; do
  case "$model" in
    claude) set -- python3 -m inference.closed.cli_claude /bundle --variant stripped --sandbox /tmp/claude_sandbox ;;
    codex)  set -- python3 -m inference.closed.cli_codex_stripped /bundle --sandbox /tmp/codex_sandbox ;;
    *) echo "Unknown model $model" >&2; exit 1 ;;
  esac
  log="/bundle/logs/$model-$(date -u +%Y%m%dT%H%M%SZ).log"
  echo "Starting $model generation; log: $log"
  # shellcheck disable=SC2086
  "$@" --workers "$workers" $limit >"$log" 2>&1 &
  pids="$pids $!"
done
status=0
for pid in $pids; do wait "$pid" || status=1; done
for log in /bundle/logs/*.log; do echo "== $log"; tail -n 12 "$log"; done
printf '%s' "$([ "$status" = 0 ] && echo 1 || echo 0)" > /logs/verifier/reward.txt
exit "$status"

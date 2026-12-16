#!/bin/sh
# Verifier: restricted-network preflight, then Terra v3 judging of every pending batch.
set -eu
mkdir -p /logs/verifier
cd /workspace
python3 - <<'PY'
import socket, urllib.error, urllib.request
try:
    with urllib.request.urlopen('https://api.openai.com/v1/models', timeout=10) as response:
        allowed = response.status
except urllib.error.HTTPError as exc:
    allowed = exc.code
if allowed not in (200, 401, 403):
    raise RuntimeError('OpenAI endpoint did not respond through the restricted proxy.')
for url in ('https://example.com/', 'https://api.anthropic.com/v1/models'):
    try:
        urllib.request.urlopen(url, timeout=5)
    except (urllib.error.URLError, TimeoutError):
        pass
    else:
        raise RuntimeError(f'{url} is reachable; refusing to judge.')
try:
    socket.create_connection(('1.1.1.1', 443), timeout=5).close()
except OSError:
    pass
else:
    raise RuntimeError('Direct network access is available; refusing to judge.')
print('Restricted network preflight passed (OpenAI only).', flush=True)
PY
status=0
python3 -m evaluation.judge_v3_closed || status=$?
printf '%s' "$([ "$status" = 0 ] && echo 1 || echo 0)" > /logs/verifier/reward.txt
exit "$status"

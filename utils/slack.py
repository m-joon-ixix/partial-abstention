"""Optional Slack notifications shared by project scripts.

Importing this module does not read credentials or make network calls.
"""

import json
from pathlib import Path
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import yaml


ROOT = Path(__file__).resolve().parents[1]


def slack_notify(message: str, *, secrets_file=None, **kwargs):
    """Post using slack.webhook_url; notification failures never stop a job.

    Return the HTTP status, or None when unconfigured/unsuccessful. No retries
    are made, since a timed-out notification may already have been delivered.
    """
    message = "-" * 50 + "\n" + message

    try:
        path = Path(secrets_file) if secrets_file is not None else ROOT / 'configs/secret.yml'
        if not path.is_absolute():
            path = ROOT / path
        if not path.exists():
            return None
        settings = yaml.safe_load(path.read_text()) or {}
        slack_webhook_url = (settings.get('slack') or {}).get('webhook_url')
        if not slack_webhook_url:
            return None
        if not isinstance(slack_webhook_url, str):
            raise ValueError('Slack webhook URL must be text.')
        slack_webhook_url = slack_webhook_url.strip()
        if not slack_webhook_url:
            return None
        # https://docs.slack.dev/messaging/sending-messages-using-incoming-webhooks/
        data = {'text': message, 'blocks': [
            {'type': 'section', 'text': {'type': 'mrkdwn', 'text': message}},
        ]}
        params = [{'type': 'mrkdwn', 'text': f'*{key}*\n{value}'} for key, value in kwargs.items()]
        if params:
            data['blocks'].append({'type': 'section', 'fields': params})
        request = Request(slack_webhook_url, data=json.dumps(data).encode('utf-8'),
                          headers={'Content-Type': 'application/json'}, method='POST')
        with urlopen(request, timeout=10) as response:
            return response.status
    except HTTPError as exc:
        print(f'Slack notification failed (HTTP {exc.code}); saved results are unaffected.', file=sys.stderr)
    except Exception as exc:
        # HTTP/YAML exceptions can contain the private URL or other secret text.
        print(f'Slack notification failed ({type(exc).__name__}); saved results are unaffected.', file=sys.stderr)
    return None

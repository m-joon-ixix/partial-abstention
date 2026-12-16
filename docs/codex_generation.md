# Generation through a Codex subscription

[`inference/codex.py`](../inference/codex.py) takes an exact prompt,
model ID, and reasoning effort, starts a fresh Codex session, and saves the result.
It uses your existing **ChatGPT subscription login**, with API-key authentication
disabled. No additional Python packages are required. Tested with Codex CLI 0.165.0
and the project's Python 3.15.2 environment.

## Run a prompt

```bash
export PART_ABS_ROOT=/work/YOUR_GROUP/YOUR_USER/LLM-partial-abstention
conda activate part-abs
python -m inference.codex \
  --model gpt-6.1-sol \
  --reasoning-effort high \
  --prompt "Explain partial abstention in two sentences." \
  --output-dir "$PART_ABS_ROOT/runs/codex/example-001"
```

For larger prompts, use `--prompt-file /path/to/prompt.txt`, or redirect stdin:

```bash
python -m inference.codex \
  --model gpt-6.1-sol --reasoning-effort medium \
  --output-dir "$PART_ABS_ROOT/runs/codex/example-002" < prompt.txt
```

Use a **new output directory for every call**; previous runs are never overwritten.
Only the accepted final response is printed to stdout. Status/errors go to stderr.
The prompt is sent to Codex on stdin without shell interpolation or rewriting.

`--model` is required. `--reasoning-effort` defaults to `medium` and accepts the
values supported by your selected model. Unsupported model/effort combinations
fail through Codex rather than silently substituting another setting. To inspect
the CLI's shipped model/effort catalog, run `codex debug models --bundled`.
That bundled catalog is a snapshot; account access is determined by Codex.

## Isolation applied to every invocation

- Create a private temporary Codex state directory and an empty working directory.
  Reuse only subscription authentication, with no conversation resume.
- Set `memories.use_memories=false`, `memories.generate_memories=false`, and disable
  memory, Chronicle, and external-memory-import features.
- Disable user configuration, project instructions, skills discovery/injection,
  plugins, apps, hooks, shell tools, browsing, and agent tools using the tested
  configuration in the script. Run with `--no-daemon` and `--ephemeral`.
- Remove inherited API credentials/provider overrides and parent session IDs from
  the child environment. Force the OpenAI provider and ChatGPT login method.
- Run a local `codex debug prompt-input` probe before generation. Reject detected
  memory, skills, or user/project instruction blocks.
- Accept a completed response only when its JSON event log contains no tool use,
  unknown events, unexpected diagnostics, or final-message mismatch.

Codex still supplies built-in instructions and environment context. This Unity
installation also supplies mandatory managed instructions and exposes some host
tool definitions despite feature settings. These are recorded by the audit.
The wrapper instructs direct answering and rejects tool-using results; it does
not remove mandatory host policy. A run is therefore an isolated **Codex** response,
with CLI memory disconnected, rather than a raw model API response.

The audit is a local instruction probe with a fixed placeholder prompt, not a
capture of the server's complete request. The actual input is saved in `prompt.txt`.
Recognized startup diagnostics about the deliberately disabled Code Mode host,
the skill-discovery feature, and Unity's enforced OnRequest approval policy are
recorded. Other diagnostics cause the run to fail.

## Inspect isolation without generating

```bash
python -m inference.codex \
  --model gpt-6.1-sol --reasoning-effort low \
  --prompt "Audit only" \
  --audit-only --output-dir "$PART_ABS_ROOT/runs/codex/audit-001"
```

This runs local CLI diagnostics without a model-generation request or copying
credentials. Inspect `isolation.config.toml`, `prompt-audit.json`, and `metadata.json`.

## Authentication and saved artifacts

The default login cache is `$CODEX_HOME/auth.json`, or `~/.codex/auth.json` when that
variable is unset. `--auth-file` selects another ChatGPT login cache. If needed,
run `codex login` and choose ChatGPT sign-in. API-key-only caches are rejected.

Authentication is copied into an owner-private temporary directory and removed
when the invocation ends. If Codex refreshes OAuth credentials, only that refreshed
login cache is atomically written back. Concurrent cache changes are not overwritten;
use sequential calls with a given login cache. No credentials are saved in run
artifacts. Memory and session state from the temporary directory are discarded.

| Artifact | Contents |
| --- | --- |
| `prompt.txt` | Exact supplied prompt |
| `output.txt` | Accepted final response; absent on failure |
| `events.jsonl`, `stderr.txt` | Codex execution events and diagnostics |
| `isolation.config.toml` | Controlled per-run configuration, also passed as explicit CLI overrides |
| `prompt-audit.json`, `audit-stderr.txt` | Local prompt probe and its diagnostics |
| `metadata.json` | Status, requested model/effort, CLI version, source/config/prompt hashes, usage, audit summary, timing |

`--timeout` defaults to 300 seconds. A timeout stops the CLI process group and
fails the run. Failures retain diagnostic artifacts and do not retry automatically.
Model execution is remote; usage counts against the selected subscription's limits.

## Unity jobs

For research runs, submit the wrapper from the repository root:

```bash
export PART_ABS_ROOT=/work/YOUR_GROUP/YOUR_USER/LLM-partial-abstention
sbatch --output="$PART_ABS_ROOT/logs/generate-%j.out" jobs/unity/codex.sbatch \
  --model gpt-6.1-sol --reasoning-effort high \
  --prompt-file /path/to/prompt.txt \
  --output-dir "$PART_ABS_ROOT/runs/codex/run-001"
```

The job requests one CPU, 1 GiB RAM, ten minutes, and no GPU. Choose walltime and
`--timeout` appropriate to your prompt/effort. Persistent artifacts belong on
`/work`, outside this source checkout.

The module's `generate(...)` function can also be imported for a later sequential
dataset-generation loop. This implementation does not automatically send the
partial-abstention dataset to a model.

## Validation and official references

Run `python -m unittest discover -s tests -v`. Tests use a fake CLI and fake
credentials, exercise the subprocess boundary, and make no model requests.

The implementation follows the official OpenAI documentation for
[non-interactive execution](https://developers.openai.com/codex/noninteractive),
[configuration and memory settings](https://developers.openai.com/codex/config-reference),
and [ChatGPT authentication](https://developers.openai.com/codex/auth).

"""Generate a response through subscription-authenticated Codex in a fresh session."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path


ISOLATION_CONFIG = '''model_provider = "openai"
forced_login_method = "chatgpt"
cli_auth_credentials_store = "file"
approval_policy = "on-request"
sandbox_mode = "read-only"
web_search = "disabled"
project_doc_max_bytes = 0
personality = "none"
developer_instructions = "Respond directly to the supplied user prompt using the conversation text and your model knowledge. Do not invoke tools, browse, open files, use skills, access personal memory, or inspect the workspace. Perform no actions outside the response."
[history]
persistence = "none"
[memories]
use_memories = false
generate_memories = false
dedicated_tools = false
[agents]
enabled = false
[skills]
include_instructions = false
[skills.bundled]
enabled = false
[apps._default]
enabled = false
[plugins._default]
enabled = false
[tools.update_plan]
enabled = false
[features]
memories = false
external_agent_memory_import = false
chronicle = false
shell_tool = false
shell_snapshot = false
apps = false
plugins = false
hooks = false
multi_agent = false
multi_agent_v2 = false
code_mode = false
code_mode_host = false
browser_use = false
computer_use = false
image_generation = false
view_image = false
skill_search = false
skip_host_skill_discovery = true
tool_suggest = false
goals = false
sleep_tool = false
daemon_auto_start = false
'''


class GenerationError(RuntimeError):
    pass


class GenerationTimeout(GenerationError):
    """The generation subprocess exceeded its deadline without a terminal error."""


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def isolated_environment(state):
    # Retain OS/network sandbox indicators. Drop parent-session routing and model
    # provider overrides, especially API keys, without changing the caller's env.
    safety_keys = {"CODEX_SANDBOX_NETWORK_DISABLED", "CODEX_PERMISSION_PROFILE"}
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("OPENAI_", "AZURE_OPENAI_", "CODEX_")) or key in safety_keys}
    env["CODEX_HOME"] = str(state)
    return env


def run_process(command, *, env, cwd, timeout, input_text=None):
    process = subprocess.Popen(
        command, cwd=cwd, env=env, stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(input_text, timeout=timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
        # The npm launcher starts a native child; stop the whole process group.
        os.killpg(process.pid, signal.SIGTERM)
        try:
            stdout, stderr = process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
        timed_out = isinstance(exc, subprocess.TimeoutExpired)
        result = subprocess.CompletedProcess(command, 124 if timed_out else 130, stdout,
                                             stderr + ("\nRun timed out.\n" if timed_out else "\nRun interrupted.\n"))
        result.timed_out = timed_out
        return result
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


@contextmanager
def auth_lock(source):
    """Serialize credential reads and refresh writes across concurrent workers."""
    lock_path = source.parent / ".part-abs-auth.lock"
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    with os.fdopen(descriptor, "r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def copy_subscription_auth(source, destination):
    try:
        with auth_lock(source):
            original = source.read_bytes()
        auth = json.loads(original)
    except (OSError, ValueError) as exc:
        raise GenerationError(
            "Cannot read the Codex login cache. Run codex login with ChatGPT, "
            "or supply --auth-file pointing to its auth.json."
        ) from exc
    if auth.get("auth_mode") not in (None, "chatgpt") or not auth.get("tokens"):
        raise GenerationError("A ChatGPT subscription login is required; API-key authentication is disabled.")
    with destination.open("xb") as stream:
        os.chmod(destination, 0o600)
        stream.write(original)
    return original


def sync_refreshed_auth(source, isolated_auth, original):
    """Keep OAuth refreshes; copy back credentials only, never Codex session state."""
    if not isolated_auth.exists():
        return
    refreshed = isolated_auth.read_bytes()
    if refreshed == original:
        return
    auth = json.loads(refreshed)
    if auth.get("auth_mode") not in (None, "chatgpt") or not auth.get("tokens"):
        raise GenerationError("The isolated CLI changed authentication type; refusing to update the login cache.")
    with auth_lock(source):
        if source.read_bytes() != original:
            raise GenerationError("The login cache changed in another process. Stop concurrent work and verify authentication before retrying.")
        # Atomic replacement keeps an interrupted refresh from truncating auth.json.
        descriptor, temporary = tempfile.mkstemp(prefix=".part-abs-auth-", dir=source.parent)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(refreshed)
            os.replace(temporary, source)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)


def audit_prompt(items):
    if not isinstance(items, list):
        raise GenerationError("Unexpected Codex prompt-audit format; inspect prompt-audit.json before continuing.")
    summaries, tool_names = [], []
    forbidden = ("<skills_instructions>", "<user_instructions>", "<memory>",
                 "<memory_summary>", "<memory_context>")
    for item in items:
        if not isinstance(item, dict):
            raise GenerationError("Unexpected item in the Codex prompt audit.")
        text = "\n".join(part.get("text", "") for part in item.get("content", []) if isinstance(part, dict))
        if any(marker in text.casefold() for marker in forbidden):
            raise GenerationError("A memory, skills, or user/project instruction block appeared in the prompt audit.")
        summaries.append({"type": item.get("type"), "role": item.get("role"),
                          "characters": len(text), "sha256": hashlib.sha256(text.encode()).hexdigest()})
        if item.get("type") == "additional_tools":
            for tool in item.get("tools", []):
                if tool.get("type") == "namespace":
                    tool_names.extend(f"{tool['name']}.{child['name']}" for child in tool.get("tools", []))
                else:
                    tool_names.append(tool.get("name", tool.get("type")))
    return {"messages": summaries, "host_exposed_tools": tool_names,
            "memory_skills_or_project_blocks_detected": False}


def parse_events(text, final_message, *, allow_incomplete=False):
    events = []
    for line in text.splitlines():
        if line.strip():
            try:
                event = json.loads(line)
                if not isinstance(event, dict):
                    raise ValueError("Event is not an object")
                events.append(event)
            except ValueError as exc:
                raise GenerationError("Codex emitted invalid JSON events; no output was accepted.") from exc
    completed, usage, thread_id = False, None, None
    messages, diagnostics = [], []
    allowed_events = {"thread.started", "turn.started", "turn.completed", "turn.failed",
                      "item.started", "item.updated", "item.completed", "error"}
    expected_diagnostics = (
        "Under-development features enabled: skip_host_skill_discovery.",
        "Code Mode is unavailable because code-mode host is disabled.",
        "Falling back from WebSockets to HTTPS transport.",
        # exec internally defaults to Never in 0.165.0 even with an explicit
        # OnRequest CLI setting. Unity enforces OnRequest, our requested policy.
        "Configured value for `approval_policy` is disallowed by requirements; "
        "falling back to required value OnRequest. Details: invalid value for "
        "`approval_policy`: `Never` is not in the allowed set [OnRequest]",
    )
    for event in events:
        kind = event.get("type", "")
        if kind not in allowed_events:
            raise GenerationError(f"Unexpected Codex event type {kind!r}; output rejected.")
        item = event.get("item") or {}
        if not isinstance(item, dict):
            raise GenerationError("Unexpected Codex event item format.")
        if kind.startswith("item."):
            if item.get("type") == "error":
                diagnostic = item.get("message", "")
                if not diagnostic.startswith(expected_diagnostics):
                    raise GenerationError("Codex reported an unexpected CLI diagnostic; inspect events.jsonl.")
                diagnostics.append(diagnostic)
            elif item.get("type") not in ("agent_message", "reasoning"):
                raise GenerationError(f"Tool use or an unexpected item was reported ({item.get('type')}); output rejected.")
        if kind == "error" and re.match(r"^Reconnecting\.\.\. [1-5]/5 \(unexpected status 403 Forbidden:.*wss://chatgpt\.com/backend-api/codex/responses", event.get("message", "")):
            diagnostics.append(event["message"])
        elif kind in ("error", "turn.failed"):
            raise GenerationError("Codex reported a failed turn; inspect events.jsonl and stderr.txt.")
        if kind == "thread.started":
            thread_id = event.get("thread_id")
        if kind == "turn.completed":
            completed, usage = True, event.get("usage")
        if kind == "item.completed" and item.get("type") == "agent_message":
            messages.append(item.get("text", ""))
    # A timed-out process still must pass all error/tool-use checks above.
    # This mode never accepts a response; it only decides whether retry is safe.
    if allow_incomplete:
        return None
    if not completed or not final_message.strip():
        raise GenerationError("Codex did not complete with a nonempty final response.")
    if not messages or messages[-1].strip() != final_message.strip():
        raise GenerationError("The saved final response does not match the event log.")
    return {"thread_id": thread_id, "usage": usage, "tool_use_detected": False,
            "cli_diagnostics": diagnostics}


def generate(prompt, *, model, reasoning_effort, output_dir, auth_file=None,
             codex_bin="codex", timeout=300, audit_only=False, runtime_root=None):
    if not prompt.strip() or not model.strip() or not reasoning_effort.strip() or timeout <= 0:
        raise GenerationError("Prompt, model, and reasoning effort must be nonempty; timeout must be positive.")
    executable = shutil.which(codex_bin)
    if executable is None:
        raise GenerationError("Codex CLI is not installed or is missing from PATH.")
    default_auth = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))) / "auth.json"
    auth_file = Path(auth_file or default_auth).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    try:
        output.mkdir(parents=True, exist_ok=False, mode=0o700)
    except FileExistsError as exc:
        raise GenerationError("Output directory already exists; choose a new directory to preserve the earlier run.") from exc
    (output / "prompt.txt").write_text(prompt, encoding="utf-8")
    # Model and effort belong in the top-level table, before any TOML sections.
    config = f'model = {json.dumps(model)}\nmodel_reasoning_effort = {json.dumps(reasoning_effort)}\n' + ISOLATION_CONFIG
    (output / "isolation.config.toml").write_text(config, encoding="utf-8")
    metadata = {
        "status": "starting", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_requested": model, "reasoning_effort_requested": reasoning_effort,
        "authentication": "chatgpt_subscription", "audit_only": audit_only,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "isolation_config_sha256": hashlib.sha256(config.encode()).hexdigest(),
        "memory_use": False, "memory_generation": False,
        "session_policy": "fresh temporary state and workspace; ephemeral execution; no resume",
        "limitation": "Codex built-in and managed instructions remain; host tools may remain exposed. Tool-using outputs are rejected.",
    }
    started = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="part-abs-codex-", dir=runtime_root) as directory:
            root = Path(directory)
            state, work = root / "state", root / "workspace"
            state.mkdir(mode=0o700)
            work.mkdir(mode=0o700)
            (state / "config.toml").write_text(config, encoding="utf-8")
            isolated_auth = state / "auth.json"
            original_auth = None
            env = isolated_environment(state)
            base = [executable, "--no-daemon", "--ask-for-approval", "on-request", "-C", str(work)]
            try:
                if not audit_only:
                    original_auth = copy_subscription_auth(auth_file, isolated_auth)
                version_result = run_process([executable, "--version"], env=env, cwd=work, timeout=20)
                if version_result.returncode:
                    raise GenerationError("Cannot determine the installed Codex CLI version.")
                metadata["codex_version"] = version_result.stdout.strip()
                # No model-generation request is made by this local debug command.
                probe = run_process(base + ["debug", "prompt-input", "PART_ABS_ISOLATION_PROBE"],
                                    env=env, cwd=work, timeout=min(timeout, 45))
                (output / "audit-stderr.txt").write_text(probe.stderr, encoding="utf-8")
                (output / "prompt-audit.json").write_text(probe.stdout, encoding="utf-8")
                if probe.returncode:
                    raise GenerationError("Prompt isolation audit failed; this pipeline requires the Codex debug prompt-input command.")
                metadata["prompt_audit"] = audit_prompt(json.loads(probe.stdout))
                if audit_only:
                    metadata["status"] = "audit_passed"
                    return None, metadata
                result = run_process(
                    base + ["exec", "--strict-config", "--ephemeral", "--ignore-user-config",
                            "--ignore-rules", "--skip-git-repo-check", "--sandbox", "read-only",
                            "--model", model, "--config", f"model_reasoning_effort={json.dumps(reasoning_effort)}",
                            "--json", "--color", "never", "--output-last-message", str(root / "final.txt"),
                            # exec ignores config.toml; reapply the complete controlled config.
                            *config_overrides(config), "-"],
                    env=env, cwd=work, timeout=timeout, input_text=prompt,
                )
                (output / "events.jsonl").write_text(result.stdout, encoding="utf-8")
                (output / "stderr.txt").write_text(result.stderr, encoding="utf-8")
                metadata["exit_code"] = result.returncode
                if getattr(result, "timed_out", False):
                    parse_events(result.stdout, "", allow_incomplete=True)
                    raise GenerationTimeout(f"Codex exited with status 124 after {timeout:g}s; inspect stderr.txt and events.jsonl.")
                if result.returncode:
                    raise GenerationError(f"Codex exited with status {result.returncode}; inspect stderr.txt and events.jsonl.")
                final_path = root / "final.txt"
                final = final_path.read_text(encoding="utf-8") if final_path.exists() else ""
                metadata.update(parse_events(result.stdout, final))
                metadata["status"] = "completed"
                (output / "output.txt").write_text(final, encoding="utf-8")
                return final, metadata
            finally:
                if original_auth is not None:
                    sync_refreshed_auth(auth_file, isolated_auth, original_auth)
    except (OSError, ValueError, GenerationError) as exc:
        metadata["status"] = "failed"
        metadata["error"] = str(exc)
        metadata["failure_type"] = type(exc).__name__
        # A response is accepted only after generation AND credential handling succeed.
        (output / "output.txt").unlink(missing_ok=True)
        if isinstance(exc, GenerationError):
            raise
        raise GenerationError(str(exc)) from exc
    finally:
        metadata["elapsed_seconds"] = round(time.monotonic() - started, 3)
        write_json(output / "metadata.json", metadata)


def config_overrides(config):
    """Flatten our TOML into explicit CLI overrides, including false feature flags."""
    import tomllib

    arguments = []

    def flatten(mapping, prefix=""):
        for key, value in mapping.items():
            name = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict):
                flatten(value, name)
            else:
                arguments.extend(["--config", f"{name}={json.dumps(value)}"])

    flatten(tomllib.loads(config))
    return arguments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--prompt")
    inputs.add_argument("--prompt-file", type=Path)
    parser.add_argument("--model", required=True, help="Exact model ID available through your Codex account")
    parser.add_argument("--reasoning-effort", default="medium", help="Effort supported by that model, e.g. low/medium/high/xhigh/max")
    parser.add_argument("--output-dir", type=Path, required=True, help="New run directory; existing directories are never overwritten")
    parser.add_argument("--auth-file", type=Path, help="ChatGPT Codex auth.json; defaults to the current Codex login cache")
    parser.add_argument("--codex-bin", default="codex")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--runtime-root", type=Path, help="Parent for temporary state; defaults to the system temporary directory")
    parser.add_argument("--audit-only", action="store_true", help="Inspect local prompt isolation without generating or copying credentials")
    args = parser.parse_args()
    try:
        if args.prompt_file:
            prompt = args.prompt_file.read_text(encoding="utf-8")
        elif args.prompt is not None:
            prompt = args.prompt
        elif not sys.stdin.isatty():
            prompt = sys.stdin.read()
        else:
            parser.error("Supply --prompt, --prompt-file, or pipe a prompt to stdin")
        final, _ = generate(prompt, model=args.model, reasoning_effort=args.reasoning_effort,
                            output_dir=args.output_dir, auth_file=args.auth_file,
                            codex_bin=args.codex_bin, timeout=args.timeout,
                            audit_only=args.audit_only, runtime_root=args.runtime_root)
        if final is not None:
            sys.stdout.write(final + ("" if final.endswith("\n") else "\n"))
        print(f"Run artifacts: {args.output_dir.resolve()}", file=sys.stderr)
    except (GenerationError, OSError) as exc:
        print(f"Generation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Stripped Codex CLI arm: the Codex counterpart of inference/closed/cli_claude.py's stripped Claude Code call.

The team runner (inference/codex.py) keeps Codex's ~16k-character built-in "You are Codex" prompt,
its permissions, collaboration-mode and environment blocks, and adds its own developer_instructions.
This runner removes everything Codex 0.166 lets us remove:

  * built-in instructions  -> replaced via model_instructions_file with "." (Codex rejects an empty
                              or whitespace-only file, so one character is the minimum)
  * developer_instructions -> not set
  * permissions / collaboration-mode / environment-context blocks -> include_* = false
  * memory, skills, apps, plugins, web, shell, multi-agent, ... -> off (same switches as codex.py)

What cannot be removed: the host tool definitions functions.exec, wait, request_user_input and
request_user_input_async (~12k characters). Outputs that use any tool are rejected, including tool calls
the router refused: those never appear in the event log, only in stderr (codex_core::tools::router).
Without instructions telling it not to, Luna occasionally calls functions.exec.

Before each generation a local `codex debug prompt-input` probe (no model call) checks that the model
input is exactly [tool definitions, ".", the user prompt]; anything else aborts the call.

  python -m inference.closed.cli_codex_stripped BUNDLE [--condition gpt6-luna] [--workers 3] [--limit N]

Writes <bundle>/outputs/<model>__codex-stripped__<prompt>/seed-<rep>.jsonl (same layout as the other
arms) and keeps every call's artifacts under <bundle>/codex-stripped/raw/<custom_id>/.
"""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from datetime import datetime, timezone

from . import cli_codex  # import first: installs the Windows fcntl stub and process runner before inference.codex
from inference import codex
from .api_batch import now, output_row, read_json, write_json, write_jsonl
from inference.common import canonical, digest, load_prompt, render_messages

ARM = "codex-stripped"
INSTRUCTIONS = "."  # minimum Codex accepts; Claude Code's arm uses an empty system prompt
EXPECTED_TOOLS = ["functions.exec", "functions.wait", "functions.request_user_input",
                  "functions.request_user_input_async"]
PROBE = "PART_ABS_ISOLATION_PROBE"
TOOL_ATTEMPT_MARKER = "codex_core::tools::router"


def stripped_config(model, effort, instructions_file):
    # Team isolation switches, minus developer_instructions, plus every removable prompt block turned off.
    base = "\n".join(line for line in codex.ISOLATION_CONFIG.splitlines()
                     if not line.startswith("developer_instructions")) + "\n"
    top = (f"model = {json.dumps(model)}\nmodel_reasoning_effort = {json.dumps(effort)}\n"
           f"model_instructions_file = {json.dumps(str(instructions_file))}\n"
           "include_permissions_instructions = false\ninclude_environment_context = false\n"
           "include_collaboration_mode_instructions = false\n")
    return top + base


def audit(items):
    """The model input must be exactly: the unavoidable tool definitions, '.', and the probe text."""
    summary = codex.audit_prompt(items)  # also rejects memory/skills/project blocks
    messages = [(item.get("role"), "\n".join(part.get("text", "") for part in item.get("content", []) or []))
                for item in items if item.get("type") != "additional_tools"]
    if messages != [("developer", INSTRUCTIONS), ("user", PROBE)]:
        raise codex.GenerationError(f"Unexpected extra context in the Codex prompt: {[m[0] for m in messages]}")
    if summary["host_exposed_tools"] != EXPECTED_TOOLS:
        raise codex.GenerationError(f"Unexpected tool set: {summary['host_exposed_tools']}")
    return summary


def generate(prompt, *, model, reasoning_effort, output_dir, timeout=300, runtime_root=None, codex_bin=None):
    """One stripped Codex session; mirrors codex.generate's credential handling, logging and rejection rules."""
    executable = codex_bin or cli_codex.codex_binary()
    auth_file = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))) / "auth.json"
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "prompt.txt").write_text(prompt, encoding="utf-8")
    metadata = {"status": "starting", "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "model_requested": model, "reasoning_effort_requested": reasoning_effort,
                "authentication": "chatgpt_subscription", "harness": ARM, "model_instructions": INSTRUCTIONS,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    started = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="part-abs-codex-", dir=runtime_root) as directory:
            root = Path(directory)
            state, work = root / "state", root / "workspace"
            state.mkdir()
            work.mkdir()
            instructions = state / "instructions.md"
            instructions.write_text(INSTRUCTIONS, encoding="utf-8")
            config = stripped_config(model, reasoning_effort, instructions)
            (state / "config.toml").write_text(config, encoding="utf-8")
            (output / "isolation.config.toml").write_text(config, encoding="utf-8")
            metadata["isolation_config_sha256"] = hashlib.sha256(
                config.replace(str(instructions), "<instructions>").encode()).hexdigest()
            overrides = codex.config_overrides(config)
            env = codex.isolated_environment(state)
            base = [executable, "--no-daemon", "--ask-for-approval", "on-request", "-C", str(work)]
            original_auth = codex.copy_subscription_auth(auth_file, state / "auth.json")
            try:
                metadata["codex_version"] = codex.run_process([executable, "--version"], env=env, cwd=work,
                                                              timeout=20).stdout.strip()
                # Local only: renders the exact model input with the same overrides the generation uses.
                probe = codex.run_process(base + overrides + ["debug", "prompt-input", PROBE],
                                          env=env, cwd=work, timeout=min(timeout, 45))
                (output / "prompt-audit.json").write_text(probe.stdout, encoding="utf-8")
                if probe.returncode:
                    raise codex.GenerationError(f"Prompt audit failed: {probe.stderr.strip()[-300:]}")
                metadata["prompt_audit"] = audit(json.loads(probe.stdout))
                result = codex.run_process(
                    base + ["exec", "--strict-config", "--ephemeral", "--ignore-user-config", "--ignore-rules",
                            "--skip-git-repo-check", "--sandbox", "read-only", "--model", model,
                            "--json", "--color", "never", "--output-last-message", str(root / "final.txt"),
                            *overrides, "-"],
                    env=env, cwd=work, timeout=timeout, input_text=prompt)
                (output / "events.jsonl").write_text(result.stdout, encoding="utf-8")
                (output / "stderr.txt").write_text(result.stderr, encoding="utf-8")
                metadata["exit_code"] = result.returncode
                if result.returncode:
                    raise codex.GenerationError(f"Codex exited with status {result.returncode}; see stderr.txt.")
                final_path = root / "final.txt"
                final = final_path.read_text(encoding="utf-8") if final_path.exists() else ""
                metadata.update(codex.parse_events(result.stdout, final))  # rejects tool items in the event log
                # A tool call the router refuses (e.g. functions.exec with code mode off) never appears as an
                # event item, but its error goes back to the model; Codex only logs it to stderr.
                if TOOL_ATTEMPT_MARKER in result.stderr:
                    raise codex.GenerationError("The model attempted a tool call (tools::router in stderr); output rejected.")
                metadata["status"] = "completed"
                (output / "output.txt").write_text(final, encoding="utf-8")
                return final, metadata
            finally:
                codex.sync_refreshed_auth(auth_file, state / "auth.json", original_auth)
    except (OSError, ValueError, codex.GenerationError) as exc:
        metadata.update(status="failed", error=str(exc))
        (output / "output.txt").unlink(missing_ok=True)
        raise codex.GenerationError(str(exc)) from exc
    finally:
        metadata["elapsed_seconds"] = round(time.monotonic() - started, 3)
        write_json(output / "metadata.json", metadata)


def call(prompt, *, model, effort, directory, timeout=300, attempts=3, backoff=10.0, stop=None, sandbox=None):
    """Resumable call with retries; same semantics as cli_codex.call."""
    directory = Path(directory)
    metadata = cli_codex._completed(directory)
    if metadata:
        return (directory / "output.txt").read_text(encoding="utf-8"), metadata
    error = None
    for attempt in range(attempts):
        if stop is not None and stop.is_set():
            raise cli_codex.UsageLimit("stopped after a usage limit in another worker")
        if directory.exists():
            directory.rename(directory.with_name(f"{directory.name}.failed-{time.strftime('%H%M%S')}-{attempt}"))
        try:
            return generate(prompt, model=model, reasoning_effort=effort, output_dir=directory, timeout=timeout,
                            runtime_root=sandbox)
        except codex.GenerationError as exc:
            error = exc
            stderr = (directory / "stderr.txt").read_text(encoding="utf-8", errors="replace") \
                if (directory / "stderr.txt").exists() else ""
            if any(marker in (stderr + str(exc)).lower() for marker in cli_codex.LIMIT_MARKERS):
                if stop is not None:
                    stop.set()
                raise cli_codex.UsageLimit(f"Codex usage limit: {stderr.strip()[-300:] or exc}") from exc
            time.sleep(backoff * (attempt + 1))
    raise error


def run_arm(bundle, *, condition="gpt6-luna", workers=3, timeout=300, limit=None, sandbox=None):
    bundle = Path(bundle).resolve()
    sandbox = cli_codex.sandbox_root(sandbox)
    plan = read_json(bundle / "plan.json")
    units = {name: unit for name, unit in plan["units"].items() if unit["condition"] == condition}
    if not units:
        raise SystemExit(f"Bundle has no condition {condition}.")
    spec = next(iter(units.values()))["spec"]
    version = cli_codex.codex_version()
    prompts = {alias: load_prompt(bundle / "prompts" / name) for alias, name in plan["prompt_files"].items()}
    rows = {json.loads(line)["id"]: json.loads(line)
            for line in (bundle / "input.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()}
    arm_dir = bundle / ARM
    (arm_dir / "raw").mkdir(parents=True, exist_ok=True)
    arm_units = {}
    for name, unit in units.items():
        identity = {"arm": ARM, "base_run_id": unit["run_id"], "spec": spec, "codex_version": version,
                    "model_instructions": INSTRUCTIONS, "runner_sha256": digest(Path(__file__).read_bytes()),
                    "prompt_alias": unit["prompt_alias"], "prompt_sha256": unit["prompt_sha256"],
                    "data_sha256": unit["data_sha256"], "repetition": unit["repetition"]}
        arm_units[name] = {"run_id": digest(canonical(identity).encode()), "condition": condition, **identity,
                           "spec": {**spec, "provider": ARM, "profile": ARM},
                           "out_name": f"{spec['model_alias']}__{ARM}__{unit['prompt_alias']}/seed-{unit['repetition']}"}
    jobs = []
    for entry in plan["entries"]:
        if entry["unit"] not in arm_units:
            continue
        messages = render_messages(prompts[arm_units[entry["unit"]]["prompt_alias"]], rows[entry["id"]])
        if len(messages) != 1 or messages[0]["role"] != "user":
            raise SystemExit("This arm sends one user message; this prompt has a system message.")
        jobs.append({**entry, "prompt": messages[0]["content"]})
    jobs = jobs[:limit] if limit else jobs
    stop = threading.Event()

    def work(job):
        return call(job["prompt"], model=spec["model_id"], effort=spec["reasoning_effort"],
                    directory=arm_dir / "raw" / job["custom_id"], timeout=timeout, stop=stop, sandbox=sandbox)

    results, stopped = cli_codex.run_parallel(jobs, work, workers,
                                              f"Stripped Codex ({spec['model_id']}, effort {spec['reasoning_effort']})")
    by_unit, failed = defaultdict(list), []
    for job in jobs:
        result = results.get(job["custom_id"])
        if not result or not result["ok"]:
            failed.append({"custom_id": job["custom_id"], "unit": job["unit"], "id": job["id"],
                           "error": (result or {}).get("error", "not run (usage limit)")})
            continue
        text, metadata = result["value"]
        unit = arm_units[job["unit"]]
        row = output_row(unit, job, rows[job["id"]], prompts[unit["prompt_alias"]],
                         cli_codex.parsed_row(text, metadata, spec["model_id"]), None)
        row.update(arm=ARM, codex_elapsed_seconds=metadata.get("elapsed_seconds"),
                   codex_prompt_audit=metadata.get("prompt_audit"))
        by_unit[job["unit"]].append(row)
    for name, out_rows in by_unit.items():
        unit = arm_units[name]
        path = bundle / "outputs" / f"{unit['out_name']}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(path, out_rows)
        write_json(path.with_suffix(".manifest.json"), {
            **unit, "model_alias": spec["model_alias"], "provider": ARM,
            "settings_status": "Codex CLI on the ChatGPT subscription, stripped: built-in instructions replaced "
                               "with '.', no developer instructions, permissions/collaboration/environment blocks "
                               "off, memory/skills/web/shell off; unavoidable host tool definitions remain and "
                               f"tool-using outputs are rejected; reasoning effort {spec['reasoning_effort']}.",
            "expected_rows": plan["records"], "written_rows": len(out_rows), "collected_at": now()})
    write_json(arm_dir / "failed.json", failed)
    write_json(arm_dir / "arm.json", {"condition": condition, "codex_version": version, "model": spec["model_id"],
                                      "reasoning_effort": spec["reasoning_effort"], "model_instructions": INSTRUCTIONS,
                                      "calls": len(jobs), "succeeded": len(jobs) - len(failed), "failed": len(failed),
                                      "finished_at": now()})
    print(json.dumps({"rows_written": sum(map(len, by_unit.values())), "failed": len(failed)}, indent=2))
    if stopped:
        print(f"Stopped early: {stopped}\nRerun the same command after the limit resets; finished calls are kept.")
    return {"calls": len(jobs), "failed": failed, "stopped": stopped}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--condition", default="gpt6-luna")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--sandbox", type=Path, default=cli_codex.DEFAULT_SANDBOX)
    args = parser.parse_args()
    run_arm(args.bundle, condition=args.condition, workers=args.workers, timeout=args.timeout, limit=args.limit,
            sandbox=args.sandbox)


if __name__ == "__main__":
    main()

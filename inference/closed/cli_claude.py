"""Claude Code CLI arm of the harness ablation.

Sends exactly the requests of an API bundle's Anthropic condition through `claude -p` on the
Claude subscription, from an empty sandbox folder, and writes outputs in the same layout as
inference/closed/api_batch.py, so the judge and scorer read both arms unchanged.

Variants (both: no tools, no settings files, no MCP servers, no skills, thinking off):
  stripped  the prompt's own system message replaces Claude Code's system prompt
            (an empty file when the prompt has none)
  default   Claude Code's default system prompt; the prompt's system message is appended

ANTHROPIC_* variables are removed from the child environment, so calls always use the
subscription login, never an API key. Raw stream-json output of every call is kept under
<bundle>/cli-<variant>/raw/, so an interrupted run resumes where it stopped.
"""

import argparse
from collections import defaultdict
import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time

from .api_batch import now, output_row, read_json, write_json, write_jsonl
from inference.common import canonical, digest, load_prompt, render_messages

DEFAULT_SANDBOX = Path(tempfile.gettempdir()) / "claude_sandbox"  # parent of each call's temporary workspace
VARIANTS = ("stripped", "default")
FINISH = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length", "refusal": "refusal"}
LIMIT_MARKERS = ("usage limit", "limit reached", "rate limit", "out of credits")


class UsageLimit(RuntimeError):
    """The subscription refused the call; stop instead of burning retries."""


# Haiku 5.5 thinks adaptively by default. Claude Code's alwaysThinkingEnabled=false,
# MAX_THINKING_TOKENS=0, CLAUDE_CODE_DISABLE_THINKING and CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING
# all still produced thinking (tested with Claude Code 2.1.318). Merging thinking=disabled into the
# request body works; Claude Code's default clear_thinking context edit must be emptied with it,
# or the API rejects the request.
EXTRA_BODY = {"thinking": {"type": "disabled"}, "context_management": {"edits": []}}
# Claude Code 2.1.322 loads these built-in plugins even with --setting-sources "" and an empty HOME
# (~0 tokens each, no tools/skills exposed here); they are switched off anyway, and a call that still
# reports a loaded plugin is rejected.
BUILTIN_PLUGINS = ("cc-plugin-agents-md", "cc-plugin-privacy", "cc-plugin-plugin-authoring", "cc-plugin-telemetry")
SETTINGS = {"alwaysThinkingEnabled": False, "enabledPlugins": {f"{name}@builtin": False for name in BUILTIN_PLUGINS}}


def child_env(max_tokens):
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("CLAUDE", "ANTHROPIC"))}
    env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(max_tokens)  # same output cap as the API arm
    env["CLAUDE_CODE_EXTRA_BODY"] = json.dumps(EXTRA_BODY)
    env["DISABLE_AUTOUPDATER"] = "1"
    # No telemetry/error reporting/update checks: only the inference host is contacted (the
    # isolated Harbor run's egress proxy allows nothing else).
    env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    return env


def command(binary, spec, variant, system_file, settings_file):
    cmd = [binary, "-p", "--model", spec["model_id"], "--effort", spec["effort"], "--tools", "",
           "--setting-sources", "", "--strict-mcp-config", "--disable-slash-commands",
           "--no-session-persistence", "--output-format", "stream-json", "--verbose",
           "--settings", str(settings_file)]
    if variant == "stripped":
        cmd += ["--system-prompt-file", str(system_file)]
    elif Path(system_file).read_text(encoding="utf-8"):
        cmd += ["--append-system-prompt-file", str(system_file)]
    return cmd


def check_sandbox(path):
    path = Path(path).resolve()
    if not path.is_dir():
        raise SystemExit(f"Sandbox folder does not exist: {path}")
    if any(path.iterdir()):
        raise SystemExit(f"Sandbox folder must be empty (nothing for Claude Code to pick up): {path}")
    for parent in [path, *path.parents]:
        for marker in (".git", "CLAUDE.md", "CLAUDE.local.md", ".claude"):
            if (parent / marker).exists() and parent != Path.home():
                raise SystemExit(f"{parent / marker} would be visible to Claude Code; use another sandbox.")
    if (Path.home() / "CLAUDE.md").exists() or (Path.home() / ".claude" / "CLAUDE.md").exists():
        raise SystemExit("A user-level CLAUDE.md exists and would be loaded; move it aside first.")
    return path


def parse_stream(stdout, expected_model):
    """Pure parser for `--output-format stream-json --verbose` output of one call."""
    events = []
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    init = next((e for e in events if e.get("type") == "system" and e.get("subtype") == "init"), {})
    result = next((e for e in reversed(events) if e.get("type") == "result"), None)
    messages = [e["message"] for e in events if e.get("type") == "assistant" and "message" in e]
    blocks = [b for m in messages for b in m.get("content", [])]
    limits = [e.get("rate_limit_info", {}) for e in events if e.get("type") == "rate_limit_event"]
    if any(info.get("status") == "rejected" for info in limits):
        raise UsageLimit("Subscription rate limit rejected the call.")
    if result is None:
        return {"ok": False, "error": "no result event in CLI output"}
    text = result.get("result") if isinstance(result.get("result"), str) else ""
    if result.get("is_error") or result.get("subtype") != "success":
        if any(marker in text.lower() for marker in LIMIT_MARKERS):
            raise UsageLimit(text.strip()[:300])
        return {"ok": False, "error": {k: result.get(k) for k in
                                       ("subtype", "is_error", "result", "terminal_reason", "stop_reason")}}
    if init.get("tools") or init.get("mcp_servers") or any(b.get("type") == "tool_use" for b in blocks):
        return {"ok": False, "error": "tools were exposed or used; response rejected"}
    if init.get("plugins"):
        return {"ok": False, "error": f"plugins were loaded: {[p.get('name') for p in init['plugins']]}"}
    usage = result.get("usage") or {}
    thinking_tokens = (usage.get("output_tokens_details") or {}).get("thinking_tokens") or 0
    if thinking_tokens or any(b.get("type") in {"thinking", "redacted_thinking"} for b in blocks):
        return {"ok": False, "error": f"model thought ({thinking_tokens} tokens) although thinking must be off"}
    total_input = sum(usage.get(k) or 0 for k in
                      ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    models = sorted((result.get("modelUsage") or {}).keys())
    if models and models != [expected_model]:
        return {"ok": False, "error": f"unexpected models used: {models}"}
    response = text.strip() or "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
    if not response:  # same rule as the Codex arm: an empty answer is retried, never saved as valid
        return {"ok": False, "error": "empty response"}
    stop = result.get("stop_reason")
    return {"ok": True, "response": response, "finish_reason": FINISH.get(stop, stop), "stop_reason": stop,
            "stop_details": None, "refusal": None,
            "thinking_blocks": sum(b.get("type") in {"thinking", "redacted_thinking"} for b in blocks),
            "reasoning_tokens": (usage.get("output_tokens_details") or {}).get("thinking_tokens"),
            "input_tokens": total_input, "output_tokens": usage.get("output_tokens"), "usage": usage,
            "model_returned": messages[-1].get("model") if messages else None,
            "response_id": messages[-1].get("id") if messages else None, "request_id": None,
            "num_turns": result.get("num_turns"), "model_usage": result.get("modelUsage"),
            "duration_api_ms": result.get("duration_api_ms"),
            "list_cost_usd": result.get("total_cost_usd"), "cli_tools": init.get("tools")}


def default_runner(cmd, stdin, cwd, env, timeout):
    return subprocess.run(cmd, input=stdin, text=True, encoding="utf-8", errors="replace",
                          capture_output=True, cwd=cwd, env=env, timeout=timeout)


def run_one(job, ctx):
    raw_path = ctx["raw"] / f"{job['custom_id']}.json"
    if raw_path.exists():
        saved = read_json(raw_path)
        if saved.get("parsed", {}).get("ok"):
            return saved["parsed"]
    last = None
    for attempt in range(1, ctx["attempts"] + 1):
        if ctx["stop"].is_set():
            raise UsageLimit("stopped after an earlier usage-limit refusal")
        started = time.time()
        try:
            proc = ctx["runner"](job["cmd"], job["stdin"], ctx["sandbox"], ctx["env"], ctx["timeout"])
            stdout, stderr, code = proc.stdout or "", proc.stderr or "", proc.returncode
            parsed = parse_stream(stdout, job["model_id"])
        except subprocess.TimeoutExpired:
            stdout, stderr, code, parsed = "", "", None, {"ok": False, "error": "timeout"}
        except UsageLimit:
            ctx["stop"].set()
            raise
        if code not in (0, None) and parsed.get("ok"):
            parsed = {"ok": False, "error": f"exit code {code}"}
        write_json(raw_path, {"custom_id": job["custom_id"], "attempt": attempt, "returncode": code,
                              "seconds": round(time.time() - started, 2), "finished_at": now(),
                              "stdout": stdout, "stderr": stderr[-4000:], "parsed": parsed})
        if parsed["ok"]:
            return parsed
        last = parsed
        time.sleep(ctx["backoff"] * attempt)
    return last


def build_jobs(bundle, plan, condition, variant, arm_dir, binary, version, max_tokens):
    units = {name: unit for name, unit in plan["units"].items() if unit["condition"] == condition}
    if not units:
        raise SystemExit(f"Bundle has no condition {condition}.")
    spec = next(iter(units.values()))["spec"]
    if spec["provider"] != "anthropic":
        raise SystemExit("The CLI arm mirrors an Anthropic condition.")
    prompts = {alias: load_prompt(bundle / "prompts" / name) for alias, name in plan["prompt_files"].items()}
    rows = {json.loads(line)["id"]: json.loads(line)
            for line in (bundle / "input.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()}
    settings_file = arm_dir / "settings.json"
    arm_dir.mkdir(parents=True, exist_ok=True)
    write_json(settings_file, SETTINGS)
    system_files = {}
    for alias, prompt in prompts.items():
        first = render_messages(prompt, next(iter(rows.values())))
        system = first[0]["content"] if first[0]["role"] == "system" else ""
        # The system message has no fields, so it is identical for every record.
        path = arm_dir / "system" / f"{alias}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(system, encoding="utf-8", newline="\n")
        system_files[alias] = path
    profile = f"cli-{variant}"
    cli_units, jobs = {}, []
    for name, unit in units.items():
        alias, rep = unit["prompt_alias"], unit["repetition"]
        template = command("claude", spec, variant, system_files[alias], settings_file)
        identity = {"arm": profile, "base_run_id": unit["run_id"], "spec": spec, "claude_version": version,
                    "command": [str(Path(a).name) if "system" in a or a.endswith("settings.json") else a
                                for a in template],
                    "extra_body": EXTRA_BODY, "settings": SETTINGS,
                    "max_output_tokens": max_tokens, "prompt_alias": alias, "prompt_sha256": unit["prompt_sha256"],
                    "data_sha256": unit["data_sha256"], "repetition": rep}
        cli_units[name] = {"run_id": digest(canonical(identity).encode()), "condition": condition, **identity,
                           "spec": {**spec, "provider": "claude-code-cli", "profile": profile},
                           "cli_name": f"{spec['model_alias']}__{profile}__{alias}/seed-{rep}"}
    for entry in plan["entries"]:
        if entry["unit"] not in cli_units:
            continue
        unit = cli_units[entry["unit"]]
        messages = render_messages(prompts[unit["prompt_alias"]], rows[entry["id"]])
        jobs.append({"custom_id": entry["custom_id"], "unit": entry["unit"], "id": entry["id"],
                     "model_id": spec["model_id"], "stdin": messages[-1]["content"],
                     "cmd": command(binary, spec, variant, system_files[unit["prompt_alias"]], settings_file)})
    return cli_units, jobs, prompts, rows


def run_cli_arm(bundle, *, variant="stripped", condition="haiku55", sandbox=DEFAULT_SANDBOX, workers=3,
                timeout=300, attempts=3, backoff=5.0, limit=None, binary=None, runner=default_runner,
                version=None, check=True):
    bundle = Path(bundle).resolve()  # the CLI runs from the sandbox, so every path it gets must be absolute
    plan = read_json(bundle / "plan.json")
    max_tokens = read_json(next((bundle / "configs").glob("*.json")))["max_output_tokens"]
    sandbox = check_sandbox(sandbox) if check else Path(sandbox).resolve()
    binary = binary or shutil.which("claude")
    if not binary:
        raise SystemExit("Claude Code (claude) is not on PATH.")
    if version is None:
        version = subprocess.run([binary, "--version"], capture_output=True, text=True).stdout.strip()
    arm_dir = bundle / f"cli-{variant}"
    (arm_dir / "raw").mkdir(parents=True, exist_ok=True)
    units, jobs, prompts, rows = build_jobs(bundle, plan, condition, variant, arm_dir, binary, version, max_tokens)
    if limit:
        jobs = jobs[:limit]
    ctx = {"raw": arm_dir / "raw", "sandbox": str(sandbox), "env": child_env(max_tokens), "timeout": timeout,
           "attempts": attempts, "backoff": backoff, "runner": runner, "stop": threading.Event()}
    results, stopped, done = {}, None, 0
    print(f"CLI arm ({variant}): {len(jobs)} calls, {workers} at a time, from {sandbox}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_one, job, ctx): job for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            job = futures[future]
            try:
                results[job["custom_id"]] = future.result()
            except UsageLimit as exc:
                stopped = stopped or str(exc)
                continue
            done += 1
            if done % 20 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} calls finished")
    by_unit, failed = defaultdict(list), []
    for job in jobs:
        parsed = results.get(job["custom_id"])
        if not parsed or not parsed.get("ok"):
            failed.append({"custom_id": job["custom_id"], "unit": job["unit"], "id": job["id"],
                           "error": (parsed or {}).get("error", "not run (usage limit)")})
            continue
        unit = units[job["unit"]]
        row = output_row({**unit, "repetition": unit["repetition"]}, job, rows[job["id"]],
                         prompts[unit["prompt_alias"]], parsed, None)
        row.update(arm=unit["arm"], cli_num_turns=parsed["num_turns"], cli_model_usage=parsed["model_usage"],
                   cli_duration_api_ms=parsed["duration_api_ms"], cli_list_cost_usd=parsed["list_cost_usd"])
        by_unit[job["unit"]].append(row)
    for name, out_rows in by_unit.items():
        unit = units[name]
        path = bundle / "outputs" / f"{unit['cli_name']}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(path, out_rows)
        write_json(path.with_suffix(".manifest.json"), {
            **unit, "model_alias": unit["spec"]["model_alias"], "provider": "claude-code-cli",
            "settings_status": "Claude Code CLI on the subscription; harness system prompt "
                               + ("replaced by the prompt's own system message" if variant == "stripped"
                                  else "kept (default)") + "; no tools; repetitions are unseeded samples.",
            "sandbox": str(sandbox), "expected_rows": plan["records"], "written_rows": len(out_rows),
            "collected_at": now()})
    write_json(arm_dir / "failed.json", failed)
    write_json(arm_dir / "arm.json", {"variant": variant, "condition": condition, "claude_version": version,
                                      "sandbox": str(sandbox), "removed_env_prefixes": ["CLAUDE", "ANTHROPIC"],
                                      "extra_body": EXTRA_BODY,
                                      "calls": len(jobs), "succeeded": len(jobs) - len(failed),
                                      "failed": len(failed), "finished_at": now()})
    print(json.dumps({"rows_written": sum(map(len, by_unit.values())), "failed": len(failed)}, indent=2))
    if stopped:
        print(f"Stopped early: {stopped}\nRerun the same command after the limit resets; finished calls are kept.")
    return {"calls": len(jobs), "failed": failed, "stopped": stopped}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--variant", choices=VARIANTS, default="stripped")
    parser.add_argument("--condition", default="haiku55")
    parser.add_argument("--sandbox", type=Path, default=DEFAULT_SANDBOX)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--limit", type=int, help="Run only the first N calls (smoke test)")
    parser.add_argument("--dry-run", action="store_true", help="Print the first call's command and stdin")
    args = parser.parse_args()
    if args.dry_run:
        bundle = args.bundle.resolve()
        plan = read_json(bundle / "plan.json")
        max_tokens = read_json(next((bundle / "configs").glob("*.json")))["max_output_tokens"]
        arm_dir = bundle / f"cli-{args.variant}"
        _, jobs, _, _ = build_jobs(bundle, plan, args.condition, args.variant, arm_dir, "claude", "dry-run", max_tokens)
        print(json.dumps({"calls": len(jobs), "first_command": jobs[0]["cmd"], "first_stdin": jobs[0]["stdin"]},
                         indent=2, ensure_ascii=False))
        return
    run_cli_arm(args.bundle, variant=args.variant, condition=args.condition, sandbox=args.sandbox,
                workers=args.workers, timeout=args.timeout, limit=args.limit)


if __name__ == "__main__":
    main()

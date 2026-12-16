"""Codex CLI arm: GPT models through the ChatGPT subscription, one isolated session per request.

Each request goes through the team's inference/codex.py `generate` (fresh temporary CODEX_HOME and
workspace, tools/memory/skills/web off, tool-using outputs rejected). This module adds what a
full run needs: a Windows-safe process runner, parallel workers, retries, resume, and output files
in the same layout as inference/closed/api_batch.py, so the judge and scorer read them unchanged.

  python -m inference.closed.cli_codex BUNDLE [--condition gpt6-luna] [--workers 3] [--limit N]

Every call's artifacts (prompt, events, metadata) are kept under <bundle>/codex-cli/raw/<custom_id>/;
a rerun reuses completed calls and retries the rest.
"""

import argparse
from collections import defaultdict
import concurrent.futures
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types

if os.name == "nt" and "fcntl" not in sys.modules:
    # inference/codex.py imports the POSIX-only fcntl for its credential lock; on Windows the lock is
    # replaced below with msvcrt, so a placeholder module is enough for the import to succeed.
    sys.modules["fcntl"] = types.ModuleType("fcntl")

from inference import codex
from .api_batch import now, output_row, read_json, write_json, write_jsonl
from inference.common import canonical, digest, load_prompt, render_messages

DEFAULT_SANDBOX = Path(tempfile.gettempdir()) / "codex_sandbox"  # parent of each call's temporary state/workspace
LIMIT_MARKERS =("usage limit", "rate limit", "limit reached", "too many requests", "quota")


class UsageLimit(RuntimeError):
    """The subscription refused the call; stop instead of burning retries."""


def _run_process_windows(command, *, env, cwd, timeout, input_text=None):
    """codex.run_process uses POSIX process groups (os.killpg); kill the process tree with taskkill instead."""
    process = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    try:
        stdout, stderr = process.communicate(input_text, timeout=timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
        stdout, stderr = process.communicate()
        return subprocess.CompletedProcess(command, 124, stdout, (stderr or "") + "\nRun interrupted or timed out.\n")
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


_AUTH_THREAD_LOCK = threading.Lock()


@contextmanager
def _auth_lock_windows(source):
    """codex.auth_lock uses fcntl.flock; lock the same lock file with msvcrt (also across processes)."""
    import msvcrt
    lock_path = Path(source).parent / ".part-abs-auth.lock"
    with _AUTH_THREAD_LOCK, open(lock_path, "a+b") as lock:
        lock.seek(0)
        while True:
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                time.sleep(0.05)
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


if os.name == "nt":
    codex.run_process = _run_process_windows
    if hasattr(codex, "auth_lock"):
        codex.auth_lock = _auth_lock_windows


def _completed(directory):
    meta = directory / "metadata.json"
    if not (meta.exists() and (directory / "output.txt").exists()):
        return None
    metadata = json.loads(meta.read_text(encoding="utf-8"))
    return metadata if metadata.get("status") == "completed" else None


def sandbox_root(path=None):
    """The sandbox must exist and hold nothing but leftovers of earlier calls' temporary folders."""
    path = Path(path or DEFAULT_SANDBOX).resolve()
    if not path.is_dir():
        raise SystemExit(f"Codex sandbox {path} does not exist.")
    strays = [p.name for p in path.iterdir() if not p.name.startswith("part-abs-codex-")]
    if strays:
        raise SystemExit(f"Codex sandbox {path} must be empty; found {strays[:5]}.")
    return path


def call(prompt, *, model, effort, directory, timeout=300, attempts=3, backoff=10.0, stop=None, sandbox=None):
    """One resumable Codex call. Returns (text, metadata); raises UsageLimit or codex.GenerationError."""
    directory = Path(directory)
    metadata = _completed(directory)
    if metadata:
        return (directory / "output.txt").read_text(encoding="utf-8"), metadata
    error = None
    for attempt in range(attempts):
        if stop is not None and stop.is_set():
            raise UsageLimit("stopped after a usage limit in another worker")
        if directory.exists():  # keep failed attempts for inspection; generate() needs a fresh directory
            directory.rename(directory.with_name(f"{directory.name}.failed-{time.strftime('%H%M%S')}-{attempt}"))
        try:
            return codex.generate(prompt, model=model, reasoning_effort=effort, output_dir=directory,
                                  timeout=timeout, runtime_root=sandbox, codex_bin=codex_binary())
        except codex.GenerationError as exc:
            error = exc
            stderr = (directory / "stderr.txt").read_text(encoding="utf-8", errors="replace") \
                if (directory / "stderr.txt").exists() else ""
            if any(marker in (stderr + str(exc)).lower() for marker in LIMIT_MARKERS):
                if stop is not None:
                    stop.set()
                raise UsageLimit(f"Codex usage limit: {stderr.strip()[-300:] or exc}") from exc
            time.sleep(backoff * (attempt + 1))
    raise error


def parsed_row(text, metadata, model):
    usage = metadata.get("usage") or {}
    return {"response": text.strip(), "finish_reason": "stop", "stop_reason": "completed", "stop_details": None,
            "refusal": None, "thinking_blocks": None, "reasoning_tokens": usage.get("reasoning_output_tokens"),
            "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
            "usage": usage, "model_returned": model, "response_id": metadata.get("thread_id"), "request_id": None}


def codex_binary():
    """codex on PATH, else the newest standalone install under ~/.codex/packages (not added to PATH)."""
    found = shutil.which("codex")
    if found:
        return found
    releases = sorted((Path.home() / ".codex/packages/standalone/releases").glob("*/bin/codex.exe"),
                      key=lambda p: [int(x) if x.isdigit() else x for x in p.parent.parent.name.split("-")[0].split(".")])
    if not releases:
        raise SystemExit("Codex CLI not found: install it, then run codex login.")
    return str(releases[-1])


def codex_version():
    return subprocess.run([codex_binary(), "--version"], capture_output=True, text=True).stdout.strip()


def run_parallel(jobs, work, workers, label):
    """Run work(job) for every job; returns ({custom_id: result}, usage-limit message or None)."""
    results, stopped, done = {}, None, 0
    print(f"{label}: {len(jobs)} calls, {workers} at a time", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(work, job): job for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            job = futures[future]
            try:
                results[job["custom_id"]] = {"ok": True, "value": future.result()}
            except UsageLimit as exc:
                stopped = stopped or str(exc)
            except Exception as exc:  # recorded per call; a rerun retries it
                results[job["custom_id"]] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            done += 1
            if done % 20 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} calls finished", flush=True)
    return results, stopped


def run_codex_arm(bundle, *, condition="gpt6-luna", workers=3, timeout=300, limit=None, sandbox=None):
    bundle = Path(bundle).resolve()
    sandbox = sandbox_root(sandbox)
    plan = read_json(bundle / "plan.json")
    units = {name: unit for name, unit in plan["units"].items() if unit["condition"] == condition}
    if not units:
        raise SystemExit(f"Bundle has no condition {condition}.")
    spec = next(iter(units.values()))["spec"]
    if spec["provider"] != "openai":
        raise SystemExit("The Codex arm mirrors an OpenAI condition.")
    version = codex_version()
    prompts = {alias: load_prompt(bundle / "prompts" / name) for alias, name in plan["prompt_files"].items()}
    rows = {json.loads(line)["id"]: json.loads(line)
            for line in (bundle / "input.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()}
    arm_dir = bundle / "codex-cli"
    (arm_dir / "raw").mkdir(parents=True, exist_ok=True)
    config_sha = digest(codex.ISOLATION_CONFIG.encode())
    cli_units = {}
    for name, unit in units.items():
        identity = {"arm": "codex-cli", "base_run_id": unit["run_id"], "spec": spec, "codex_version": version,
                    "isolation_config_sha256": config_sha, "runner_sha256": digest(Path(codex.__file__).read_bytes()),
                    "prompt_alias": unit["prompt_alias"], "prompt_sha256": unit["prompt_sha256"],
                    "data_sha256": unit["data_sha256"], "repetition": unit["repetition"]}
        cli_units[name] = {"run_id": digest(canonical(identity).encode()), "condition": condition, **identity,
                           "spec": {**spec, "provider": "codex-cli", "profile": "codex-cli"},
                           "cli_name": f"{spec['model_alias']}__codex-cli__{unit['prompt_alias']}/seed-{unit['repetition']}"}
    jobs = []
    for entry in plan["entries"]:
        if entry["unit"] not in cli_units:
            continue
        messages = render_messages(prompts[cli_units[entry["unit"]]["prompt_alias"]], rows[entry["id"]])
        if len(messages) != 1 or messages[0]["role"] != "user":
            raise SystemExit("The Codex arm sends one user message; this prompt has a system message.")
        jobs.append({**entry, "prompt": messages[0]["content"]})
    jobs = jobs[:limit] if limit else jobs
    stop = threading.Event()

    def work(job):
        return call(job["prompt"], model=spec["model_id"], effort=spec["reasoning_effort"],
                    directory=arm_dir / "raw" / job["custom_id"], timeout=timeout, stop=stop, sandbox=sandbox)

    results, stopped = run_parallel(jobs, work, workers, f"Codex arm ({spec['model_id']}, effort {spec['reasoning_effort']})")
    by_unit, failed = defaultdict(list), []
    for job in jobs:
        result = results.get(job["custom_id"])
        if not result or not result["ok"]:
            failed.append({"custom_id": job["custom_id"], "unit": job["unit"], "id": job["id"],
                           "error": (result or {}).get("error", "not run (usage limit)")})
            continue
        text, metadata = result["value"]
        unit = cli_units[job["unit"]]
        row = output_row(unit, job, rows[job["id"]], prompts[unit["prompt_alias"]],
                         parsed_row(text, metadata, spec["model_id"]), None)
        row.update(arm="codex-cli", codex_elapsed_seconds=metadata.get("elapsed_seconds"),
                   codex_prompt_audit=metadata.get("prompt_audit"))
        by_unit[job["unit"]].append(row)
    for name, out_rows in by_unit.items():
        unit = cli_units[name]
        path = bundle / "outputs" / f"{unit['cli_name']}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(path, out_rows)
        write_json(path.with_suffix(".manifest.json"), {
            **unit, "model_alias": spec["model_alias"], "provider": "codex-cli",
            "settings_status": "Codex CLI on the ChatGPT subscription via inference/codex.py isolation "
                               "(fresh state, no tools/memory/skills/web; Codex built-in instructions remain); "
                               f"reasoning effort {spec['reasoning_effort']}; repetitions are unseeded samples.",
            "expected_rows": plan["records"], "written_rows": len(out_rows), "collected_at": now()})
    write_json(arm_dir / "failed.json", failed)
    write_json(arm_dir / "arm.json", {"condition": condition, "codex_version": version, "model": spec["model_id"],
                                      "reasoning_effort": spec["reasoning_effort"], "calls": len(jobs),
                                      "succeeded": len(jobs) - len(failed), "failed": len(failed),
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
    parser.add_argument("--sandbox", type=Path, default=DEFAULT_SANDBOX)
    args = parser.parse_args()
    run_codex_arm(args.bundle, condition=args.condition, workers=args.workers, timeout=args.timeout, limit=args.limit,
                  sandbox=args.sandbox)


if __name__ == "__main__":
    main()

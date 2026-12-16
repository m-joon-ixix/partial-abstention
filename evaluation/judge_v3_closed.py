"""Terra v3 judge worker for staged batches, run inside the closed-judge Harbor container.

Same judging contract as the team worker evaluation/judge_v3_batch.py -- same rubric file, model
(gpt-6.1-terra, medium), one response per call, and its `validate` imported unchanged
(`check_parallel_auth` copied in verbatim) -- with these additions:

  * a Codex tool call the router refused appears only in stderr (codex_core::tools::router);
    such an attempt is rejected and retried, like an invalid JSON output
  * transient Codex failures (403 / reconnect / failed turn) are retried; a usage limit stops the run
  * all batches of one manifest are judged in order, each into its own folder with a
    complete.json marker, so one container run works through everything that is still pending
  * a case that fails all attempts is listed in failed.json and the batch carries on; the run stops
    after STOP_AFTER_FAILURES consecutive failed cases (likely a systematic problem)
  * a credentials refresh mid-batch pauses scheduling, then the batch resumes with the new login

Container paths: /workspace (repo, read-only), /judge-input (manifest.json + batches/, read-only),
/judge-output (writable), /credentials/auth.json. Env: PART_ABS_JUDGE_WORKERS (default 8),
PART_ABS_JUDGE_MAX_BATCHES (optional, smoke tests), PART_ABS_JUDGE_RETRY_FAILED=1 (give the failed
cases of completed batches another round of attempts; off by default so reruns spend nothing on them).
"""

import base64
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import time

from evaluation.judge_v3_batch import validate
from inference import codex

MODEL, EFFORT = "gpt-6.1-terra", "medium"
ATTEMPTS = 4
STOP_AFTER_FAILURES = 5
TOOL_ATTEMPT_MARKER = "codex_core::tools::router"
LIMIT_MARKERS = ("usage limit", "rate limit", "limit reached", "too many requests", "quota")


def check_parallel_auth(path):
    """Avoid parallel calls near a token-expiry or scheduled refresh boundary.

    Copied verbatim from the team worker (evaluation/judge_v3_batch.py at main), which dropped it
    when it went sequential (branch terra-shards-2026-11-10); kept here so this worker does not
    break when that branch is merged.
    """
    raw = path.read_bytes()
    auth = json.loads(raw)
    token = auth["tokens"]["access_token"].split(".")[1]
    claims = json.loads(base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)))
    now = datetime.now(timezone.utc)
    expiry = datetime.fromtimestamp(claims["exp"], timezone.utc)
    refreshed = datetime.fromisoformat(auth["last_refresh"].replace("Z", "+00:00"))
    if expiry <= now + timedelta(hours=1) or refreshed <= now - timedelta(days=7):
        raise ValueError("Login is near expiry or refresh; renew it before running parallel workers")
    return hashlib.sha256(raw).hexdigest()


class UsageLimit(RuntimeError):
    pass


class CredentialsChanged(RuntimeError):
    pass


def write_atomic(path, text):
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def parse_output(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(text)


def judge_one(number, case, out, rubric, auth_file, generate=codex.generate, backoff=10.0):
    directory = out / "cases" / f"{number:04}"
    directory.mkdir(parents=True, exist_ok=True)
    accepted = directory / "accepted.json"
    if accepted.exists():
        result = json.loads(accepted.read_text())
        if any(result[k] != case[k] for k in ("setup", "id", "run_id", "response_sha256")):
            raise ValueError("Saved judgment does not match batch input")
        validate(result["judgment"], case)
        return result
    payload = {k: case[k] for k in ("context", "question", "subquestions", "response")}
    prompt = rubric.replace("{case}", json.dumps(payload, ensure_ascii=False, indent=2))
    errors = []
    for retry in range(ATTEMPTS):
        attempt = directory / f"attempt-{len(list(directory.glob('attempt-*'))) + 1:03}"
        try:
            text, _ = generate(prompt, model=MODEL, reasoning_effort=EFFORT, output_dir=attempt,
                               auth_file=str(auth_file), timeout=300)
        except codex.GenerationError as exc:
            # Codex 0.166 reports the subscription limit as an "error" event in events.jsonl (stderr
            # only has unrelated warnings), so both files are checked.
            logs = "".join((attempt / name).read_text(errors="replace")
                           for name in ("stderr.txt", "events.jsonl") if (attempt / name).exists())
            if any(m in (logs + str(exc)).lower() for m in LIMIT_MARKERS):
                hit = next((line for line in logs.splitlines() if "limit" in line.lower()), str(exc))
                raise UsageLimit(f"Codex usage limit: {hit.strip()[-300:]}") from exc
            errors.append(f"generation: {exc}")
            time.sleep(backoff * (retry + 1))
            continue
        stderr = (attempt / "stderr.txt").read_text(errors="replace") if (attempt / "stderr.txt").exists() else ""
        if TOOL_ATTEMPT_MARKER in stderr:
            (attempt / "validation-error.txt").write_text("Judge attempted a tool call (tools::router in stderr)\n")
            errors.append("tool attempt")
            continue
        try:
            judgment = validate(parse_output(text), case)
        except (ValueError, KeyError, TypeError) as exc:
            (attempt / "validation-error.txt").write_text(str(exc) + "\n")
            errors.append(f"invalid: {exc}")
            continue
        result = {k: case[k] for k in ("setup", "run_id", "id", "response_sha256")}
        result["judgment"] = judgment
        write_atomic(accepted, json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        return result
    raise ValueError(f"{ATTEMPTS} failed attempts: {errors}")


def judge_batch(batch, data, out, rubric, rubric_sha, auth_file, workers, state, generate=codex.generate):
    """Judge one batch; returns (accepted results by case number, failures by case number)."""
    cases = [json.loads(line) for line in data.splitlines() if line.strip()]
    if len(cases) != batch["responses"] or len({(c["setup"], c["id"]) for c in cases}) != len(cases):
        raise ValueError(f"{batch['name']}: wrong or duplicate cases")
    profile = {"model": MODEL, "reasoning_effort": EFFORT, "backend": "harbor_codex_subscription",
               "worker": "evaluation.judge_v3_closed", "rubric_sha256": rubric_sha,
               "batch": batch["name"], "batch_sha256": batch["sha256"], "judgments": len(cases)}
    out.mkdir(parents=True, exist_ok=True)
    profile_file = out / "profile.json"
    if profile_file.exists() and json.loads(profile_file.read_text()) != profile:
        raise ValueError(f"{batch['name']}: existing profile differs; refusing to mix judgments")
    write_atomic(profile_file, json.dumps(profile, indent=2) + "\n")
    results, failures = {}, {}
    pending = list(enumerate(cases, 1))
    while pending:
        auth_hash = check_parallel_auth(auth_file)
        queue, pending, changed = iter(pending), [], False
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {}

            def submit_next():
                nonlocal changed
                if changed or state["stop"]:
                    return
                if hashlib.sha256(auth_file.read_bytes()).hexdigest() != auth_hash:
                    changed = True
                    return
                item = next(queue, None)
                if item is not None:
                    futures[pool.submit(judge_one, *item, out, rubric, auth_file, generate)] = item

            for _ in range(workers):
                submit_next()
            while futures:
                done, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in done:
                    number, case = futures.pop(future)
                    try:
                        results[number] = future.result()
                        state["consecutive_failures"] = 0
                    except UsageLimit as exc:
                        state["stop"] = str(exc)
                        pending.append((number, case))
                    except Exception as exc:  # recorded, never replaced by a guess
                        failures[number] = {"case": number, "setup": case["setup"], "id": case["id"],
                                            "error": str(exc)[:1000]}
                        state["consecutive_failures"] += 1
                        if state["consecutive_failures"] >= STOP_AFTER_FAILURES:
                            state["stop"] = f"{STOP_AFTER_FAILURES} consecutive failed cases; last: {exc}"
                    submit_next()
                write_atomic(out / "annotations.jsonl",
                             "".join(json.dumps(results[i], ensure_ascii=False) + "\n" for i in sorted(results)))
                print(f"  {batch['name']}: {len(results)}/{len(cases)} accepted, {len(failures)} failed", flush=True)
        pending += list(queue) if changed or state["stop"] else []
        if state["stop"]:
            break
        if changed:
            print("  Credentials were refreshed; resuming the batch with the new login.", flush=True)
    write_atomic(out / "failed.json", json.dumps(list(failures.values()), indent=2) + "\n")
    if not state["stop"] and len(results) + len(failures) == len(cases):
        write_atomic(out / "complete.json", json.dumps(
            {"batch": batch["name"], "batch_sha256": batch["sha256"], "rubric_sha256": rubric_sha,
             "accepted": len(results), "failed": len(failures)}, indent=2) + "\n")
    return results, failures


def main():
    if not Path("/.dockerenv").exists():
        raise RuntimeError("Judge must run in Docker.")
    root, source, output = Path("/workspace"), Path("/judge-input"), Path("/judge-output")
    auth_file = Path("/credentials/auth.json")
    rubric = (root / "prompts/judge/v3.txt").read_text()
    if rubric.count("{case}") != 1:
        raise ValueError("Rubric must contain exactly one case placeholder")
    rubric_sha = hashlib.sha256(rubric.encode()).hexdigest()
    manifest = json.loads((source / "manifest.json").read_text())
    workers = int(os.environ.get("PART_ABS_JUDGE_WORKERS") or 8)
    limit = int(os.environ.get("PART_ABS_JUDGE_MAX_BATCHES") or 0)
    retry_failed = os.environ.get("PART_ABS_JUDGE_RETRY_FAILED") == "1"
    state, ran = {"stop": None, "consecutive_failures": 0}, 0
    for batch in manifest["batches"]:
        out = output / batch["name"].removesuffix(".jsonl")
        marker = out / "complete.json"
        if marker.exists():
            saved = json.loads(marker.read_text())
            if saved["batch_sha256"] != batch["sha256"] or saved["rubric_sha256"] != rubric_sha:
                raise ValueError(f"{batch['name']}: completed with a different batch or rubric")
            if not saved["failed"] or not retry_failed:
                continue
        if limit and ran >= limit:
            break
        data = (source / "batches" / batch["name"]).read_text(encoding="utf-8")
        if hashlib.sha256(data.encode()).hexdigest() != batch["sha256"]:
            raise ValueError(f"{batch['name']} does not match the manifest")
        print(f"Judging {batch['name']} ({batch['responses']} responses, {workers} workers)", flush=True)
        if marker.exists():
            marker.unlink()  # retry the failed cases of an otherwise complete batch
        judge_batch(batch, data, out, rubric, rubric_sha, auth_file, workers, state)
        ran += 1
        if state["stop"]:
            raise SystemExit(f"Stopped: {state['stop']}\nFinished judgments are kept; rerun to continue.")
    print("No pending batches." if not ran else f"Finished {ran} batch(es).", flush=True)


if __name__ == "__main__":
    main()

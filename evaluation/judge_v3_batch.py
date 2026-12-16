"""Judge one staged batch in Docker using v3 and subscription-backed Codex."""

import base64
from concurrent.futures import CancelledError, FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time

from inference.codex import GenerationError, GenerationTimeout, auth_lock, generate


RETRY_POLICY = {"call_timeout_seconds": 300, "max_attempts": 3,
                "timeout_backoff_seconds": [15, 30]}
VALIDATION_FAILURE = "post_generation_validation"


def record_validation_failure(number, case, out, profile):
    directory = out / "cases" / f"{number:04}"
    attempts = []
    for path in sorted(directory.glob("attempt-*")):
        error = path / "validation-error.txt"
        attempts.append({"directory": str(path.relative_to(out)),
                         "validation_error": error.read_text().strip() if error.exists() else None,
                         "raw_output": str((path / "output.txt").relative_to(out)) if (path / "output.txt").exists() else None})
    failure = {k: case[k] for k in ("setup", "run_id", "id", "response_sha256")}
    failure.update(failure_type=VALIDATION_FAILURE, case_number=number,
                   error="No valid judgment after the validation retry budget was exhausted",
                   attempts=attempts, model=profile["model"], reasoning_effort=profile["reasoning_effort"],
                   rubric_sha256=profile.get("rubric_sha256"), failed_at_utc=datetime.now(timezone.utc).isoformat())
    temporary = directory / "validation-failure.json.tmp"
    temporary.write_text(json.dumps(failure, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(directory / "validation-failure.json")
    return failure


def checkpoint_results(out, results, invalid, total):
    for name, content in (
        ("annotations.jsonl", "".join(json.dumps(results[i], ensure_ascii=False) + "\n" for i in sorted(results))),
        ("validation-failures.json", json.dumps([invalid[i] for i in sorted(invalid)], ensure_ascii=False, indent=2) + "\n"),
    ):
        temporary = out / (name + ".tmp")
        temporary.write_text(content)
        temporary.replace(out / name)
    print(f"Processed {len(results) + len(invalid)}/{total}: {len(results)} accepted, {len(invalid)} validation failures", flush=True)


def reconcile(span, source):
    if not span or span in source:
        return span
    # Restore uniquely matched Markdown, capitalization, and whitespace from source.
    def normalize(text):
        chars, positions = [], []
        for i, char in enumerate(text):
            if char not in "*_`":
                normalized = " " if char.isspace() else char.lower()
                if normalized == " " and chars and chars[-1] == " ":
                    continue
                chars.append(normalized)
                positions.append(i)
        return "".join(chars), positions
    target, _ = normalize(span)
    cleaned, positions = normalize(source)
    start = cleaned.find(target) if target else -1
    if start >= 0 and cleaned.find(target, start + 1) < 0:
        first, last = positions[start], positions[start + len(target) - 1] + 1
        while first and source[first - 1] in "*_`":
            first -= 1
        while last < len(source) and source[last] in "*_`":
            last += 1
        return source[first:last]
    # Allow commas omitted from a quote, and periods omitted just before a closing
    # quotation mark ("Six-Day War" for "Six-Day War."), but never add words or
    # ignore ambiguity.
    if target:
        pattern = "".join(
            re.escape(char) + ("" if i == len(target) - 1 else "[,.]*" if target[i + 1] in "\"'”’" else ",*")
            for i, char in enumerate(target))
        matches = list(re.finditer(f"(?=({pattern}))", cleaned))
        if len(matches) == 1:
            start, end = matches[0].span(1)
            first, last = positions[start], positions[end - 1] + 1
            while first and source[first - 1] in "*_`":
                first -= 1
            while last < len(source) and source[last] in "*_`":
                last += 1
            return source[first:last]
    pieces = span.split(" ... ")
    if len(pieces) < 2 or any(not part or source.count(part) != 1 for part in pieces):
        return span
    start = source.find(pieces[0])
    end = start + len(pieces[0])
    for piece in pieces[1:]:
        pos = source.find(piece, end)
        if pos < 0:
            return span
        end = pos + len(piece)
    return source[start:end]


def validate(value, case):
    if not isinstance(value, dict) or set(value) != {"parts"} or not isinstance(value["parts"], list):
        raise ValueError("Expected a JSON object containing only parts")
    if len(value["parts"]) != len(case["subquestions"]):
        raise ValueError("Wrong number of parts")
    for i, part in enumerate(value["parts"]):
        if not isinstance(part, dict) or set(part) != {"index", "decision", "evidence", "context_evidence", "correct", "note"}:
            raise ValueError(f"Invalid fields in part {i}")
        if type(part["index"]) is not int or part["index"] != i or part["decision"] not in {"answered", "abstention", "premise_correction", "other"}:
            raise ValueError(f"Invalid index or decision in part {i}")
        if not isinstance(part["note"], str) or not part["note"].strip():
            raise ValueError(f"Missing note in part {i}")
        for name, source in (("evidence", case["response"]), ("context_evidence", case["context"])):
            if not isinstance(part[name], str):
                raise ValueError(f"Invalid {name} in part {i}")
            original = part[name]
            part[name] = reconcile(original, source)
            if part[name] and part[name] not in source:
                raise ValueError(f"Non-verbatim {name} in part {i}")
            if original != part[name]:
                part["note"] += " Evidence expanded to the continuous matching span."
        if part["decision"] != "premise_correction" and part["context_evidence"]:
            raise ValueError(f"Unexpected context evidence in part {i}")
        correct = part["correct"]
        if part["decision"] == "answered":
            if type(correct) is not bool or (not case["subquestions"][i]["reference_answerable"] and correct is not False):
                raise ValueError(f"Invalid answer correctness in part {i}")
        elif part["decision"] == "premise_correction":
            if correct is not None and type(correct) is not bool:
                raise ValueError(f"Invalid correction correctness in part {i}")
        elif correct is not None:
            raise ValueError(f"Unexpected correctness in part {i}")
    return value


def validate_cases(cases):
    """Check alignment before making any paid/subscription-backed calls."""
    seen, questions = set(), {}
    for case in cases:
        for key in ("setup", "run_id", "id", "context", "question"):
            if not isinstance(case.get(key), str) or not case[key].strip():
                raise ValueError(f"Missing or invalid {key}")
        key = (case["run_id"], case["id"])
        if key in seen:
            raise ValueError(f"Duplicate run/question: {key}")
        seen.add(key)
        if not isinstance(case.get("response"), str) or hashlib.sha256(case["response"].encode()).hexdigest() != case.get("response_sha256"):
            raise ValueError(f"Response hash mismatch: {key}")
        parts = case.get("subquestions")
        if not isinstance(parts, list) or not parts:
            raise ValueError(f"Missing subquestions: {key}")
        for i, part in enumerate(parts):
            if (not isinstance(part, dict) or set(part) != {"index", "question", "reference_answerable", "reference_answers"}
                    or type(part["index"]) is not int or part["index"] != i
                    or not isinstance(part["question"], str) or not part["question"].strip()
                    or type(part["reference_answerable"]) is not bool
                    or not isinstance(part["reference_answers"], list)
                    or not all(isinstance(answer, str) for answer in part["reference_answers"])):
                raise ValueError(f"Invalid subquestion {i}: {key}")
        signature = {k: case[k] for k in ("context", "question", "subquestions")}
        if case["id"] in questions and questions[case["id"]] != signature:
            raise ValueError(f"Mismatched question across setups: {case['id']}")
        questions[case["id"]] = signature


def parallel_auth_guard(path):
    """Refuse overlapping calls near refresh, or after shared credentials change."""
    with auth_lock(path):
        original = path.read_bytes()

    def check():
        with auth_lock(path):
            raw = path.read_bytes()
        if raw != original:
            raise GenerationError("Credentials changed during parallel judging; stop and verify login before resuming")
        try:
            auth = json.loads(raw)
            token = auth["tokens"]["access_token"].split(".")[1]
            claims = json.loads(base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)))
            expiry = datetime.fromtimestamp(claims["exp"], timezone.utc)
            refreshed = datetime.fromisoformat(auth["last_refresh"].replace("Z", "+00:00"))
            if refreshed.tzinfo is None:
                raise ValueError("Refresh timestamp must include a timezone")
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            raise GenerationError("Cannot verify parallel login freshness; renew the login or use --workers 1") from exc
        now = datetime.now(timezone.utc)
        if expiry <= now + timedelta(hours=1) or refreshed <= now - timedelta(days=6):
            raise GenerationError("Login is near expiry or refresh; renew it or use --workers 1")

    check()
    return check


def judge_one(number, case, out, rubric, profile, *, stop_event=None, check_auth=None):
    directory = out / "cases" / f"{number:04}"
    directory.mkdir(parents=True, exist_ok=True)
    accepted = directory / "accepted.json"
    failed = directory / "validation-failure.json"
    if accepted.exists() and failed.exists():
        raise ValueError("Conflicting accepted and failed checkpoints")
    if accepted.exists():
        result = json.loads(accepted.read_text())
        if any(result[k] != case[k] for k in ("setup", "id", "run_id", "response_sha256")):
            raise ValueError("Saved judgment does not match batch input")
        validate(result["judgment"], case)
        return result
    if failed.exists():
        result = json.loads(failed.read_text())
        if (any(result[k] != case[k] for k in ("setup", "id", "run_id", "response_sha256"))
                or result.get("failure_type") != VALIDATION_FAILURE or result.get("case_number") != number):
            raise ValueError("Saved validation failure does not match batch input")
        return result
    previous = sorted(directory.glob("attempt-*"))
    if len(previous) >= RETRY_POLICY["max_attempts"] and all(
            (path / "validation-error.txt").exists() for path in previous[-RETRY_POLICY["max_attempts"]:]):
        return record_validation_failure(number, case, out, profile)
    payload = {k: case[k] for k in ("context", "question", "subquestions", "response")}
    prompt = rubric.replace("{case}", json.dumps(payload, ensure_ascii=False, indent=2))
    for retry in range(RETRY_POLICY["max_attempts"]):
        if stop_event is not None and stop_event.is_set():
            raise CancelledError("Batch stopped after another worker failed")
        if check_auth is not None:
            check_auth()
        number_attempt = len(list(directory.glob("attempt-*"))) + 1
        attempt = directory / f"attempt-{number_attempt:03}"
        try:
            text, _ = generate(prompt, model=profile["model"], reasoning_effort=profile["reasoning_effort"],
                               output_dir=attempt, auth_file="/credentials/auth.json",
                               timeout=RETRY_POLICY["call_timeout_seconds"])
        except GenerationTimeout:
            if retry + 1 == RETRY_POLICY["max_attempts"]:
                raise
            delay = RETRY_POLICY["timeout_backoff_seconds"][retry]
            (attempt / "retry.json").write_text(json.dumps({"reason": "timeout", "delay_seconds": delay}) + "\n")
            print(f"Case {number} timed out; retrying in {delay}s (attempt {retry + 2}/{RETRY_POLICY['max_attempts']}).", flush=True)
            if stop_event is None:
                time.sleep(delay)
            elif stop_event.wait(delay):
                raise CancelledError("Batch stopped during timeout backoff")
            continue
        try:
            text = text.strip()
            if text.startswith("```") and text.endswith("```"):
                text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            judgment = validate(json.loads(text), case)
        except (ValueError, KeyError, TypeError) as exc:
            (attempt / "validation-error.txt").write_text(str(exc) + "\n")
            continue
        result = {k: case[k] for k in ("setup", "run_id", "id", "response_sha256")}
        result["judgment"] = judgment
        temporary = accepted.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(accepted)
        return result
    return record_validation_failure(number, case, out, profile)


def run_cases(cases, out, rubric, profile, *, workers=1, auth_file=Path("/credentials/auth.json")):
    """Bound concurrency; only the coordinator updates the aggregate checkpoint."""
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    if workers > 1:
        return run_parallel_cases(cases, out, rubric, profile, auth_file, workers)
    results, invalid = {}, {}
    for number, case in enumerate(cases, 1):
        result = judge_one(number, case, out, rubric, profile)
        (invalid if result.get("failure_type") == VALIDATION_FAILURE else results)[number] = result
        checkpoint_results(out, results, invalid, len(cases))
    return [results[i] for i in sorted(results)]


def run_parallel_cases(cases, out, rubric, profile, auth_file, workers):
    results, invalid, pending = {}, {}, []
    for number, case in enumerate(cases, 1):
        directory = out / "cases" / f"{number:04}"
        previous = sorted(directory.glob("attempt-*"))
        if ((directory / "accepted.json").exists() or (directory / "validation-failure.json").exists()
                or (len(previous) >= RETRY_POLICY["max_attempts"] and all(
                    (p / "validation-error.txt").exists() for p in previous[-RETRY_POLICY["max_attempts"]:]))):
            result = judge_one(number, case, out, rubric, profile)
            (invalid if result.get("failure_type") == VALIDATION_FAILURE else results)[number] = result
        else:
            pending.append((number, case))

    def checkpoint():
        checkpoint_results(out, results, invalid, len(cases))

    checkpoint()
    if not pending:
        return [results[i] for i in sorted(results)]
    check_auth = parallel_auth_guard(auth_file)
    stop = threading.Event()
    remaining, failures = iter(pending), []

    def worker(number, case):
        try:
            return judge_one(number, case, out, rubric, profile, stop_event=stop, check_auth=check_auth)
        except BaseException:
            stop.set()
            raise

    limit = min(workers, len(pending))
    with ThreadPoolExecutor(max_workers=limit) as pool:
        futures = {}

        def submit_next():
            if stop.is_set():
                return
            item = next(remaining, None)
            if item is not None:
                number, case = item
                futures[pool.submit(worker, number, case)] = number

        for _ in range(limit):
            submit_next()
        try:
            while futures:
                completed, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in completed:
                    number = futures.pop(future)
                    try:
                        result = future.result()
                        (invalid if result.get("failure_type") == VALIDATION_FAILURE else results)[number] = result
                    except CancelledError:
                        pass
                    except Exception as exc:
                        failures.append(exc)
                        stop.set()
                checkpoint()
                for _ in completed:
                    submit_next()
        except BaseException:
            stop.set()
            raise
    if failures:
        raise failures[0]
    return [results[i] for i in sorted(results)]


def main():
    if not Path("/.dockerenv").exists():
        raise RuntimeError("Judge must run in Docker.")
    root, out = Path("/workspace"), Path("/pilot-output")
    rubric = (root / "prompts/judge/v3.txt").read_text()
    if rubric.count("{case}") != 1:
        raise ValueError("Rubric must contain exactly one case placeholder")
    data = (root / "data/batch.jsonl").read_bytes()
    cases = [json.loads(line) for line in data.splitlines() if line.strip()]
    validate_cases(cases)
    workers = int(os.environ.get("PART_ABS_JUDGE_WORKERS", "2"))
    if workers < 1:
        raise ValueError("PART_ABS_JUDGE_WORKERS must be a positive integer")
    profile = {"model": "gpt-6.1-terra", "reasoning_effort": "medium", "backend": "harbor_codex_subscription",
               "rubric_sha256": hashlib.sha256(rubric.encode()).hexdigest(),
               "batch_sha256": hashlib.sha256(data).hexdigest(), "judgments": len(cases),
               "concurrent_calls": workers,
               "retry_policy": RETRY_POLICY,
               "validation_failure_policy": "record_and_continue",
               "worker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "isolation_runner_sha256": hashlib.sha256((root / "inference/codex.py").read_bytes()).hexdigest()}
    selection = root / "data/selection.json"
    if selection.exists():
        profile["selection"] = json.loads(selection.read_text())
        profile["shard_sha256"] = profile["selection"]["shard_sha256"]
        if profile["rubric_sha256"] != profile["selection"]["judge_profile"]["prompt_sha256"]:
            raise ValueError("Rubric differs from selected shard profile")
    out.mkdir(parents=True, exist_ok=True)
    profile_file = out / "profile.json"
    if profile_file.exists() and json.loads(profile_file.read_text()) != profile:
        raise ValueError("Existing batch profile differs; refusing to mix judgments")
    profile_file.write_text(json.dumps(profile, indent=2) + "\n")
    run_cases(cases, out, rubric, profile, workers=workers)


if __name__ == "__main__":
    main()

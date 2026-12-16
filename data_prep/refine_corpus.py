"""Shard and resumably refine the entire corpus through isolated Codex calls."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import time

from inference.codex import GenerationError, generate
from .common import EFFORT, TEMPLATE, completed_attempt, file_hash, format_checks, refinement_prompt
from .refine import INTERNAL_RECORD_FIELDS, MODEL
from .pacing import RequestPacer


CONTINUE = 75
USAGE_KEYS = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens")


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    temporary.replace(path)


def load_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def validate_source(row):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", row["id"]):
        raise ValueError("Unsafe record ID")
    if row["split"] not in ("train", "val", "test") or row.get("refined"):
        raise ValueError("Expected unrefined train/val/test records")
    parts = row["subquestions"]
    mask = [part["answerable"] for part in parts]
    if len(parts) != 3 or mask != row["answerability_mask"]:
        raise ValueError("Invalid subquestions or answerability mask")
    if sum(mask) != row["num_answerable"] or 3 - sum(mask) != row["num_unanswerable"]:
        raise ValueError("Invalid answerability counts")
    if hashlib.sha256(row["context"].encode()).hexdigest() != row["context_id"]:
        raise ValueError("Invalid context hash")
    for part in parts:
        answers = part["answers"]
        if bool(answers["text"]) != part["answerable"]:
            raise ValueError("Invalid answerability label")
        if len(answers["text"]) != len(answers["answer_start"]):
            raise ValueError("Unaligned gold spans")
        for text, start in zip(answers["text"], answers["answer_start"]):
            if start < 0 or not text or row["context"][start:start + len(text)] != text:
                raise ValueError("Invalid gold span")


def clean_record(original, question):
    if not all(format_checks(question).values()):
        raise ValueError("Refinement failed format checks; raw response retained")
    record = {key: value for key, value in original.items() if key not in INTERNAL_RECORD_FIELDS}
    record["question"] = question.strip()
    return record


def validate_output(record, original):
    if record != clean_record(original, record["question"]):
        raise ValueError("Saved output changed source annotations or contains internal fields")


def prepare_shards(source_dir, count=7):
    """Preserve every original line and its order; retain the original train file."""
    if count < 1:
        raise ValueError("Shard count must be positive")
    original = source_dir / "train.jsonl"
    lines = original.read_bytes().splitlines(keepends=True)
    if not lines or any(not line.strip() for line in lines) or not lines[-1].endswith(b"\n"):
        raise ValueError("Training JSONL must contain nonempty, newline-terminated records")
    if count > len(lines):
        raise ValueError("Cannot create empty training shards")
    size, remainder = divmod(len(lines), count)
    offset, shards = 0, []
    for index in range(1, count + 1):
        length = size + (index <= remainder)
        content = b"".join(lines[offset:offset + length])
        offset += length
        path = source_dir / f"train-shard{index}.jsonl"
        if path.exists():
            if path.read_bytes() != content:
                raise ValueError(f"Existing shard differs from source: {path}")
        else:
            temporary = path.with_suffix(".jsonl.tmp")
            temporary.write_bytes(content)
            temporary.replace(path)
        shards.append({"filename": path.name, "examples": length, "sha256": file_hash(path)})
    manifest = {"source": original.name, "source_sha256": file_hash(original),
                "examples": len(lines), "policy": "Contiguous near-equal shards in original order",
                "shards": shards}
    atomic_json(source_dir / "train-shards.manifest.json", manifest)
    return [source_dir / shard["filename"] for shard in shards]


def reuse_index(directories):
    """Index only compatible, audited, completed Terra-medium generations."""
    index = {}
    for directory in directories:
        if not directory.is_dir():
            raise ValueError(f"Missing reuse directory: {directory}")
        for path in sorted(directory.rglob("metadata.json")):
            metadata = json.loads(path.read_text())
            if (metadata.get("status") == "completed" and metadata.get("model_requested") == MODEL
                    and metadata.get("reasoning_effort_requested") == EFFORT
                    and metadata.get("memory_use") is False
                    and metadata.get("memory_generation") is False
                    and metadata.get("tool_use_detected") is False):
                question = (path.parent / "output.txt").read_text(encoding="utf-8")
                if all(format_checks(question).values()):
                    index.setdefault(metadata["prompt_sha256"], (question, metadata, path.parent))
    return index


def quota_resume_at(directory, now=None, fallback_reset=None):
    """Recognize quota failures; prefer server reset timestamps, else wait 5h."""
    now = time.time() if now is None else now
    chunks, resets = [], []

    def inspect(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in ("resets_at", "reset_at", "resetsAt"):
                    try:
                        stamp = float(child)
                    except (TypeError, ValueError):
                        try:
                            stamp = datetime.fromisoformat(str(child).replace("Z", "+00:00")).timestamp()
                        except ValueError:
                            stamp = 0
                    if stamp > now:
                        resets.append(stamp)
                inspect(child)
        elif isinstance(value, list):
            for child in value:
                inspect(child)

    for name in ("events.jsonl", "stderr.txt"):
        path = directory / name
        if path.exists():
            content = path.read_text(encoding="utf-8")
            chunks.append(content.lower())
            for line in content.splitlines():
                try:
                    inspect(json.loads(line))
                except ValueError:
                    pass
    text = "\n".join(chunks)
    markers = ("usage_limit_reached", "usage limit", "rate_limit_exceeded", "rate limit", "too many requests")
    if not any(marker in text for marker in markers):
        return None
    fallback = now + 5 * 3600
    if fallback_reset is not None and fallback_reset > now:
        fallback = min(fallback, fallback_reset)
    return int(max(resets) + 120 if resets else fallback + 120)


def transient_failure(directory, error):
    """Classify server/transport failures without retrying auth or audit errors."""
    messages = []
    events = directory / "events.jsonl"
    if events.exists():
        for line in events.read_text(encoding="utf-8").splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("type") not in ("error", "turn.failed"):
                continue
            messages.append(str(event.get("message", "")))
            detail = event.get("error")
            if isinstance(detail, dict):
                messages.append(str(detail.get("message", "")))
                messages.append(str(detail.get("code", "")))
    text = "\n".join(messages).lower()
    if any(marker in text for marker in ("model is at capacity", "model at capacity", "overloaded", "server_overloaded")):
        return "capacity", "Terra is temporarily at capacity."
    transport = ("connection reset", "connection refused", "connection closed", "connection error",
                 "network disconnected", "network error", "error sending request", "stream disconnected",
                 "stream closed", "websocket error", "temporarily unavailable", "service unavailable",
                 "internal server error", "server_error", "bad gateway", "gateway timeout")
    if any(marker in text for marker in transport) or "Codex exited with status 124" in str(error):
        return "service", "A temporary server or network error interrupted the request."
    return None


def saved_prefix(path, originals, repair=False):
    """Recover a JSONL prefix; only an interrupted final line may be truncated."""
    if not path.exists():
        return 0
    count, valid_bytes = 0, 0
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                if not repair:
                    raise ValueError(f"Incomplete final line in {path}")
                break
            if count >= len(originals):
                raise ValueError(f"Too many saved records: {path}")
            validate_output(json.loads(line), originals[count])
            count += 1
            valid_bytes += len(line)
    if repair and path.stat().st_size != valid_bytes:
        with path.open("r+b") as stream:
            stream.truncate(valid_bytes)
    return count


def request_ledger(path):
    """Recover durable per-request accounting independently of progress snapshots."""
    entries, valid_bytes = {}, 0
    if path.exists():
        with path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                item = json.loads(line)
                entries[item["directory"]] = item
                valid_bytes += len(line)
        if path.stat().st_size != valid_bytes:
            with path.open("r+b") as stream:
                stream.truncate(valid_bytes)
    return entries


def run(args):
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another corpus refiner is already running in this output directory") from exc
        return run_locked(args, output)


def run_locked(args, output):
    started = time.monotonic()
    source_dir = args.source_dir.resolve()
    paths = prepare_shards(source_dir, args.shards)
    paths += [source_dir / "val.jsonl", source_dir / "test.jsonl"]
    template = TEMPLATE.read_text(encoding="utf-8")
    configuration = {"model": MODEL, "reasoning_effort": EFFORT,
                     "template_sha256": hashlib.sha256(template.encode()).hexdigest(),
                     "sources": [{"path": str(path), "sha256": file_hash(path)} for path in paths],
                     "reuse_dirs": [str(path.resolve()) for path in args.reuse_dir]}
    manifest_path = output / "run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["configuration"] != configuration:
            raise ValueError("Corpus configuration changed; choose another output directory")
    else:
        manifest = {"configuration": configuration, "created_at_utc": datetime.now(timezone.utc).isoformat(),
                    "new_generations": 0, "reused_generations": 0, "usage_new_generations": dict.fromkeys(USAGE_KEYS, 0)}

    corpus = [(path, load_rows(path)) for path in paths]
    evaluation_after = getattr(args, "evaluation_after_train_shard", None)
    work_order = corpus
    if evaluation_after is not None:
        if not 0 <= evaluation_after <= args.shards:
            raise ValueError("Evaluation priority must be between zero and the number of training shards")
        # Source ordering stays immutable; operational priority may change on resume.
        names = ([f"train-shard{i}.jsonl" for i in range(1, evaluation_after + 1)]
                 + ["val.jsonl", "test.jsonl"]
                 + [f"train-shard{i}.jsonl" for i in range(evaluation_after + 1, args.shards + 1)])
        priority = {name: index for index, name in enumerate(names)}
        work_order = sorted(corpus, key=lambda item: priority[item[0].name])
    stop_after = getattr(args, "stop_after_file", None)
    if stop_after:
        names = [path.name for path, _ in work_order]
        if stop_after not in names:
            raise ValueError("Stop file must be one of the source shard/split filenames")
        work_order = work_order[:names.index(stop_after) + 1]
    manifest["stop_after_file"] = stop_after
    manifest["processing_order"] = [path.name for path, _ in work_order]
    seen, split_contexts, split_questions = set(), {}, {}
    for path, rows in corpus:
        for row in rows:
            validate_source(row)
            if row["id"] in seen:
                raise ValueError("Record appears in multiple files")
            seen.add(row["id"])
            split = row["split"]
            expected_split = "train" if path.stem.startswith("train-shard") else path.stem
            if split != expected_split:
                raise ValueError("Source split differs from filename")
            for key, mapping in [(row["context_id"], split_contexts)] + [
                    (part["source_id"], split_questions) for part in row["subquestions"]]:
                if mapping.setdefault(key, split) != split:
                    raise ValueError("Context or source question crosses train/val/test splits")
    manifest.update({"total": len(seen), "status": "prepared" if args.prepare_only else "running",
                     "semantic_review": "pending_human_review", "memory_use": False,
                     "memory_generation": False, "tool_use_detected": False})
    manifest["files"] = {}
    for path, rows in corpus:
        final = output / path.name
        partial = output / (path.name + ".partial")
        if final.exists() and partial.exists():
            raise ValueError("Both completed and partial output files exist")
        completed = saved_prefix(final if final.exists() else partial, rows, repair=not final.exists())
        if final.exists() and completed != len(rows):
            raise ValueError("Completed file has missing records")
        manifest["files"][path.name] = {"total": len(rows), "completed": completed,
                                        "categories": dict(Counter(row["category"] for row in rows))}
    manifest["completed"] = sum(state["completed"] for state in manifest["files"].values())
    stop_at_total = getattr(args, "stop_at_total", None)
    if stop_at_total is not None and not 0 < stop_at_total <= manifest["total"]:
        raise ValueError("Stopping total must be positive and no larger than the full corpus")
    manifest["stop_at_total"] = stop_at_total
    ledger_path = output / "request_usage.jsonl"
    requests = request_ledger(ledger_path)
    manifest["new_generations"] = len(requests)
    manifest["usage_new_generations"] = {
        key: sum(entry["usage"].get(key, 0) for entry in requests.values()) for key in USAGE_KEYS}
    pacer = RequestPacer(output)
    manifest["pacing"] = pacer.status()
    atomic_json(manifest_path, manifest)
    if args.prepare_only:
        print(f"Prepared {len(paths)} files, {len(seen)} examples; no model requests", flush=True)
        return 0
    index = reuse_index(args.reuse_dir)

    def account_request(metadata, directory):
        key = str(directory.resolve())
        if key in requests:
            return
        entry = {"directory": key, "usage": metadata.get("usage") or {}}
        with ledger_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        requests[key] = entry
        manifest["new_generations"] = len(requests)
        for name in USAGE_KEYS:
            manifest["usage_new_generations"][name] += entry["usage"].get(name, 0)

    def checkpoint(status, error=None, resume_at=None):
        manifest.update({"status": status, "updated_at_utc": datetime.now(timezone.utc).isoformat()})
        manifest["pacing"] = pacer.status()
        manifest.pop("resume_at", None)
        manifest.pop("error", None)
        if error:
            manifest["error"] = error
        if resume_at is not None:
            manifest["resume_at"] = resume_at
        atomic_json(manifest_path, manifest)
        if getattr(args, "notify_errors", False) and (status == "failed" or status.startswith("waiting_for_")):
            try:
                from utils.refinement_progress import notify_error
                notify_error(manifest)
            except Exception as exc:
                print(f"Error notification failed ({type(exc).__name__}); checkpoint remains saved", flush=True)

    def reached_total_limit():
        if stop_at_total is None or manifest["completed"] < stop_at_total:
            return False
        checkpoint("stopped_at_total")
        print(f"Stopped at requested total: {manifest['completed']} saved examples", flush=True)
        return True

    try:
        for path, rows in work_order:
            if reached_total_limit():
                return 0
            state = manifest["files"][path.name]
            partial = output / (path.name + ".partial")
            final = output / path.name
            if final.exists():
                continue
            with partial.open("a", encoding="utf-8") as stream:
                for original in rows[state["completed"]:]:
                    if reached_total_limit():
                        return 0
                    if time.monotonic() - started >= args.max_seconds:
                        checkpoint("checkpointed", resume_at=int(time.time()) + 30)
                        return CONTINUE
                    prompt = refinement_prompt(original, template)
                    prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
                    base = output / "runs" / original["id"]
                    existing = completed_attempt(base, prompt_hash, MODEL)
                    if existing and not all(format_checks(existing[0]).values()):
                        account_request(existing[1], existing[2])
                        existing = None
                    existing = existing or index.get(prompt_hash)
                    if existing:
                        question, metadata, directory = existing
                        if directory.is_relative_to(output / "runs"):
                            account_request(metadata, directory)
                        else:
                            manifest["reused_generations"] += 1
                    else:
                        base.mkdir(parents=True, exist_ok=True)
                        for _ in range(3):
                            deadline = time.time() + args.max_seconds - (time.monotonic() - started)
                            if not pacer.acquire(deadline):
                                checkpoint("checkpointed", resume_at=int(max(time.time() + 30, pacer.due_at())))
                                return CONTINUE
                            directory = base / f"attempt-{len(list(base.glob('attempt-*'))) + 1:04d}"
                            try:
                                question, metadata = generate(prompt, model=MODEL, reasoning_effort=EFFORT,
                                                              output_dir=directory, timeout=args.timeout)
                            except GenerationError as exc:
                                reset = quota_resume_at(directory, fallback_reset=pacer.next_reset_at())
                                transient = None if reset else transient_failure(directory, exc)
                                if reset or transient:
                                    kind, reason = ("quota", "The subscription usage limit was reached.") if reset else transient
                                    previous = manifest.get("last_failure", {})
                                    consecutive = (previous.get("consecutive", 0) + 1
                                                   if previous.get("record_id") == original["id"]
                                                   and previous.get("kind") == kind else 1)
                                    if reset is None:
                                        reset = int(time.time()) + min(1800, 300 * 2 ** min(consecutive - 1, 3))
                                    manifest["last_failure"] = {
                                        "kind": kind, "reason": reason, "record_id": original["id"],
                                        "attempt_dir": str(directory), "consecutive": consecutive}
                                    checkpoint(f"waiting_for_{kind}", reason, reset)
                                else:
                                    manifest["last_failure"] = {
                                        "kind": "permanent", "reason": str(exc),
                                        "record_id": original["id"], "attempt_dir": str(directory)}
                                    checkpoint("failed", str(exc))
                                print(f"Stopped at {original['id']}: {manifest['status']}", flush=True)
                                return CONTINUE if reset else 1
                            account_request(metadata, directory)
                            if all(format_checks(question).values()):
                                break
                    record = clean_record(original, question)
                    validate_output(record, original)
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                    state["completed"] += 1
                    manifest["completed"] += 1
                    manifest.pop("last_failure", None)
                    if manifest["completed"] % 20 == 0:
                        checkpoint("running")
                        print(f"Completed {manifest['completed']}/{manifest['total']} ({path.name})", flush=True)
            partial.replace(final)
            state["sha256"] = file_hash(final)
            checkpoint("running")
            print(f"Finished {path.name}: {state['completed']} examples", flush=True)
        if reached_total_limit():
            return 0
        checkpoint("stopped_after_file" if stop_after else "completed")
        if stop_after:
            print(f"Finished {stop_after}; stopped as requested with {manifest['completed']} saved examples", flush=True)
        else:
            print(f"Completed entire corpus: {manifest['total']} examples in {output}", flush=True)
        return 0
    except (OSError, ValueError, GenerationError) as exc:
        checkpoint("failed", str(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reuse-dir", type=Path, action="append", default=[])
    parser.add_argument("--shards", type=int, default=7)
    parser.add_argument("--evaluation-after-train-shard", type=int,
                        help="Process val and test after this training shard, then finish remaining training shards")
    parser.add_argument("--stop-after-file", help="Finish this shard/split filename, then exit without processing later files")
    parser.add_argument("--stop-at-total", type=int,
                        help="Stop when the total saved records across all splits reaches this count")
    parser.add_argument("--prepare-only", action="store_true", help="Shard and validate without generating")
    parser.add_argument("--notify-errors", action="store_true", help="Send immediate Slack alerts on errors")
    parser.add_argument("--max-seconds", type=float, default=13500, help="Checkpoint after this elapsed time")
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args()
    if args.max_seconds <= 0 or args.timeout <= 0:
        parser.error("Time budgets must be positive")
    try:
        return run(args)
    except (OSError, ValueError, GenerationError) as exc:
        print(f"Corpus refinement stopped: {exc}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

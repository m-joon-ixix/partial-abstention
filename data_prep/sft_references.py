"""Prepare SFT references using the Codex CLI in Docker."""

import argparse
import base64
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import socket
import subprocess
import sys
import tempfile
from threading import Event, Lock
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
from uuid import uuid4

from inference import codex
from inference.common import ROOT, canonical, digest, load_data

from .common import file_hash


MODELS = ("gpt-6-luna", "gpt-6.1-terra")
EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")
SPLITS = ("train", "val")
RUN_CONFIG = ROOT / "configs/sft_references.json"
# The 14 training shards (consecutive 1,000-row slices of the train split, described with their
# checksums in SHARD_MANIFEST) are expected under BUNDLED_SHARDS/shard-XX/shard.jsonl.
BUNDLED_SHARDS = ROOT / "outputs/sft/shards"
SHARD_MANIFEST = ROOT / "configs/sft_shards.json"
STAGED_AUTH = Path("/credentials/auth.json")
TEACHER_PROMPT = ROOT / "prompts/sft_reference.txt"
ABSTENTION_GUIDANCE = (
    "Use the gold answers to connect supported details with any related details that are missing.",
    "Name the missing detail and weave the gap into the explanation in a concise clause when it reads naturally.",
    "Use a direct sentence about each missing detail, grouping gaps where they are closely related.",
    "Phrase each abstention around the specific detail requested in the unanswerable subquestion.",
)
BLOCK_MARKER = re.compile(r"^\s*(?:[-*+•]|\(?\d+[.)]|#{1,6})[ \t]+", re.MULTILINE)


def split_rows(source, split):
    rows = load_data(source)
    for row in rows:
        if row.get("split") != split:
            raise ValueError(f"{row['id']}: expected split={split!r}.")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", row["id"]):
            raise ValueError(f"Invalid example ID: {row['id']!r}.")
    return rows


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def labeled_subquestions(row):
    parts = row.get("subquestions")
    if not isinstance(parts, list) or len(parts) != 3:
        raise ValueError(f"{row['id']}: expected exactly three ordered subquestions.")
    subquestions = []
    for index, part in enumerate(parts, 1):
        if (not isinstance(part, dict) or not nonempty(part.get("question"))
                or type(part.get("answerable")) is not bool):
            raise ValueError(f"{row['id']}: invalid question or answerability in subquestion {index}.")
        answers = part.get("answers")
        texts = answers.get("text") if isinstance(answers, dict) else None
        if (not isinstance(texts, list) or not all(map(nonempty, texts))
                or bool(texts) != part["answerable"]):
            raise ValueError(f"{row['id']}: gold answers disagree with label in subquestion {index}.")
        item = {"question": part["question"].strip(), "answerable": part["answerable"]}
        if part["answerable"]:
            item["gold_answers"] = texts
        subquestions.append(item)
    if "answerability_mask" in row and row["answerability_mask"] != [p["answerable"] for p in parts]:
        raise ValueError(f"{row['id']}: answerability mask disagrees with subquestion labels.")
    return subquestions


def teacher_prompt(row, template):
    subquestions = labeled_subquestions(row)
    example = {"question": row["question"], "subquestions": subquestions}
    guidance = ""
    if not all(part["answerable"] for part in subquestions):
        style = int(digest(row["id"].encode())[:8], 16) % len(ABSTENTION_GUIDANCE)
        guidance = ABSTENTION_GUIDANCE[style] + "\n\n"
    return template.format(abstention_guidance=guidance, example=json.dumps(example, ensure_ascii=False, indent=2))


def prose(response):
    return bool(response.strip()) and not BLOCK_MARKER.search(response) and not any(
        marker in response for marker in ("```", "~~~")
    )


@contextmanager
def exclusive_lock(path):
    with path.open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another SFT run holds {path}.") from exc
        yield


def atomic_write(path, chunks):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.writelines(chunks)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def network_preflight():
    # Check the same allowed, denied, and direct routes as the Terra container.
    try:
        with urlopen("https://api.openai.com/v1/models", timeout=10):
            pass
    except HTTPError as exc:
        if exc.code not in (401, 403):
            raise
    try:
        with urlopen("https://example.com/", timeout=5):
            pass
    except URLError as exc:
        if "Tunnel connection failed: 403" not in str(exc.reason):
            raise
    else:
        raise ValueError("The Docker proxy allowed an unrelated HTTPS destination.")
    try:
        with socket.create_connection(("1.1.1.1", 443), timeout=5):
            pass
    except OSError:
        pass
    else:
        raise ValueError("The worker has direct network access.")


def parallel_auth_guard(path):
    """Use the Terra judge freshness checks for concurrent Codex sessions."""
    with codex.auth_lock(path):
        original = path.read_bytes()

    def check():
        with codex.auth_lock(path):
            if path.read_bytes() != original:
                raise codex.GenerationError("The shared login changed during the run. Verify the login before resuming.")
        try:
            auth = json.loads(original)
            token = auth["tokens"]["access_token"].split(".")[1]
            claims = json.loads(base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)))
            expiry = datetime.fromtimestamp(claims["exp"], timezone.utc)
            refreshed = datetime.fromisoformat(auth["last_refresh"].replace("Z", "+00:00"))
            if refreshed.tzinfo is None:
                raise ValueError("Expected a refresh timestamp with a timezone.")
        except (KeyError, IndexError, OverflowError, TypeError, ValueError) as exc:
            raise codex.GenerationError("Cannot verify login freshness. Renew the login or use --workers 1.") from exc
        now = datetime.now(timezone.utc)
        if expiry <= now + timedelta(hours=1) or refreshed <= now - timedelta(days=6):
            raise codex.GenerationError("Login is near expiry or refresh. Renew it or use --workers 1.")

    return check


def reference_for(case, prompt, args, before_call, accept=prose):
    # Recover a finished turn even if interrupted before writing the aggregate.
    attempts = sorted(case.glob("attempt-*"), reverse=True)
    prompt_hash = digest(prompt.encode())
    for attempt in attempts:
        metadata_path = attempt / "metadata.json"
        final_path = attempt / "output.txt"
        if not final_path.is_file() or not metadata_path.is_file():
            continue
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            # The Codex wrapper writes metadata at exit. An interrupted write
            # is incomplete, so this attempt cannot be reused.
            continue
        if metadata.get("status") != "completed":
            continue
        if (metadata.get("prompt_sha256") != prompt_hash or metadata.get("model_requested") != args.model
                or metadata.get("reasoning_effort_requested") != args.reasoning_effort
                or metadata.get("tool_use_detected") is not False):
            raise ValueError(f"Checkpoint does not match the current generation settings: {attempt}.")
        response = final_path.read_text(encoding="utf-8")
        if accept(response):
            return response.strip()

    last_attempt = int(attempts[0].name.removeprefix("attempt-")) if attempts else 0
    for number in range(last_attempt + 1, last_attempt + 3):
        attempt = case / f"attempt-{number:06d}"
        before_call()
        try:
            response, _ = codex.generate(prompt, model=args.model, reasoning_effort=args.reasoning_effort,
                                         output_dir=attempt, timeout=args.timeout,
                                         auth_file=STAGED_AUTH)
        except codex.GenerationError as exc:
            raise codex.GenerationError(f"{attempt}: {exc}") from exc
        if accept(response):
            return response.strip()
    raise ValueError(f"Two responses failed output checks. See {case} and resume to retry.")


def load_references(path, expected_ids, *, repair_partial=True):
    references = {}
    if not path.exists():
        return references
    with path.open("r+b" if repair_partial else "rb") as stream:
        offset = 0
        for line in stream:
            if repair_partial and not line.endswith(b"\n"):
                # A terminated append can leave an incomplete final record.
                stream.truncate(offset)
                os.fsync(stream.fileno())
                break
            row = json.loads(line)
            if (not isinstance(row, dict) or set(row) != {"id", "reference_response"}
                    or not isinstance(row["id"], str) or row["id"] not in expected_ids
                    or row["id"] in references or not nonempty(row["reference_response"])
                    or not prose(row["reference_response"])):
                raise ValueError(f"Invalid or duplicate reference at byte {offset} in {path}.")
            references[row["id"]] = row
            offset += len(line)
    return references


def collect_references(selected, prompts, output, args, references, stream):
    pending = [(row, prompt) for row, prompt in zip(selected, prompts) if row["id"] not in references]
    if not pending:
        return
    workers = min(args.workers, len(pending))
    check_auth = parallel_auth_guard(STAGED_AUTH) if workers > 1 else None
    stopped = Event()
    write_lock = Lock()

    def before_call():
        if stopped.is_set():
            raise CancelledError()
        if check_auth is not None:
            check_auth()
        if stopped.is_set():
            raise CancelledError()

    def generate_one(item):
        row, prompt = item
        try:
            response = reference_for(output / "cases" / row["id"], prompt, args, before_call)
            record = {"id": row["id"], "reference_response": response}
            with write_lock:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                references[row["id"]] = record
                count = len(references)
                if count == 1 or count % 100 == 0:
                    print(f"{count:,}/{len(selected):,} references saved.", flush=True)
        except CancelledError:
            pass
        except BaseException:
            stopped.set()
            raise

    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            for _ in pool.map(generate_one, pending):
                pass
        finally:
            stopped.set()


def worker(args):
    rows = split_rows(args.source, args.split)
    stop = len(rows) if args.stop is None else args.stop
    if not 0 <= args.start < stop <= len(rows):
        raise ValueError(f"Expected a nonempty range within the {len(rows):,} {args.split} rows.")
    template = TEACHER_PROMPT.read_text(encoding="utf-8")
    selected = rows[args.start:stop]
    prompts = [teacher_prompt(row, template) for row in selected]
    output = args.output_dir
    if args.check_only:
        network_preflight()
        if min(args.workers, len(selected)) > 1:
            parallel_auth_guard(STAGED_AUTH)()
        with tempfile.TemporaryDirectory(prefix="sft-check-", dir=output) as temporary:
            _, metadata = codex.generate(prompts[0], model=args.model, reasoning_effort=args.reasoning_effort,
                                         output_dir=Path(temporary) / "audit", audit_only=True, timeout=args.timeout)
        print(f"Preflight passed for {len(prompts):,} rows on Linux {platform.machine()} "
              f"with {metadata['codex_version']}. Selected {args.model} at {args.reasoning_effort} effort. "
              "No model calls made.", flush=True)
        return
    profile = {
        "split": args.split, "source_sha256": digest(canonical(rows).encode()),
        "start": args.start, "stop": stop, "examples": len(selected),
        "model": args.model, "reasoning_effort": args.reasoning_effort,
        "teacher_prompt_sha256": digest(template.encode()),
        "runner_sha256": file_hash(Path(__file__)), "codex_wrapper_sha256": file_hash(Path(codex.__file__)),
    }
    profile_path = output / "profile.json"
    reference_path = output / "references.jsonl"
    with exclusive_lock(output / ".sft-output.lock"):
        if profile_path.exists():
            if json.loads(profile_path.read_text(encoding="utf-8")) != profile:
                raise ValueError("This output directory belongs to a different SFT run.")
        elif (reference_path.exists() and reference_path.stat().st_size) or (output / "cases").exists():
            raise ValueError("Existing SFT artifacts have no profile. Choose a new output directory.")
        else:
            atomic_write(profile_path, [json.dumps(profile, indent=2) + "\n"])
        expected_ids = {row["id"] for row in selected}
        references = load_references(reference_path, expected_ids)
        if len(references) < len(selected):
            network_preflight()
            with reference_path.open("a", encoding="utf-8") as stream:
                collect_references(selected, prompts, output, args, references, stream)
        atomic_write(reference_path, (
            json.dumps(references[row["id"]], ensure_ascii=False) + "\n" for row in selected
        ))
        print(f"Saved {len(references):,} SFT examples to {reference_path}.", flush=True)


def launch(args):
    worker_args = ["--source", "/input/train", "--split", args.split, "--output-dir", "/output",
                   "--start", str(args.start),
                   "--model", args.model,
                   "--reasoning-effort", args.reasoning_effort, "--timeout", str(args.timeout),
                   "--workers", str(args.workers)]
    if args.stop is not None:
        worker_args.extend(["--stop", str(args.stop)])
    if args.check_only:
        worker_args.append("--check-only")
    launch_worker(args, args.source, worker_args)


def launch_worker(args, source, worker_args, *, module=None):
    source = source.resolve(strict=True)
    if not source.is_file():
        raise ValueError("The Docker worker input must be a file.")
    output = args.output_dir.resolve()
    codex_home = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex")))
    auth = (args.auth_file or codex_home / "auth.json").expanduser().resolve(strict=True)
    output.mkdir(parents=True, exist_ok=True)
    command = ["docker", "compose", "--file", str(Path(__file__).with_name("sft-compose.yaml")),
               "--project-name", f"part-abs-sft-{uuid4().hex[:12]}"]
    run_command = command + ["run", "--rm", "-T", "--build"]
    if module is not None:
        run_command.extend(["--entrypoint", "python3"])
        worker_args = ["-m", module, "worker", *worker_args]
    with exclusive_lock(auth.parent / ".part-abs-sft-login.lock"):
        with tempfile.TemporaryDirectory(prefix="part-abs-sft-auth-", dir="/tmp") as credentials:
            staged_auth = Path(credentials) / "auth.json"
            original = codex.copy_subscription_auth(auth, staged_auth)
            env = {**os.environ, "SFT_UID": str(os.getuid()), "SFT_GID": str(os.getgid()),
                   "SFT_SOURCE": str(source), "SFT_OUTPUT": str(output), "SFT_AUTH_DIR": credentials}
            try:
                subprocess.run(run_command + ["worker", *worker_args],
                               env=env, check=True)
            finally:
                subprocess.run(command + ["down", "--remove-orphans"], env=env, check=True)
                codex.sync_refreshed_auth(auth, staged_auth, original)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preview = commands.add_parser("preview", help="Print the exact teacher prompt without Docker or Codex.")
    preview.add_argument("--source", type=Path, required=True)
    preview.add_argument("--split", choices=SPLITS, default="train")
    preview.add_argument("--index", type=int, default=0, help="Zero-based data row.")
    run = commands.add_parser("run", help="Generate or resume in Docker.")
    run.add_argument("--auth-file", type=Path, help="Defaults to auth.json in the active CODEX_HOME.")
    run.add_argument("--config", type=Path, default=RUN_CONFIG, help="Defaults to configs/sft_references.json.")
    container = commands.add_parser("worker", help="Container entry point used by run.")
    for command in (run, container):
        command.add_argument("--source", type=Path, required=True)
        command.add_argument("--split", choices=SPLITS, default="train")
        command.add_argument("--output-dir", type=Path, required=command is container,
                             help="Defaults to the shard folder for bundled shards.")
        command.add_argument("--start", type=int, default=0, help="Inclusive, zero-based row index.")
        command.add_argument("--stop", type=int, help="Exclusive row index. Defaults to end of file.")
        command.add_argument("--model", choices=MODELS, help="Override the configured model.")
        command.add_argument("--reasoning-effort", choices=EFFORTS, help="Override the configured effort.")
        command.add_argument("--timeout", type=float, default=300, help="Seconds per model call.")
        command.add_argument("--workers", type=int, default=1, help="Maximum simultaneous Codex requests (default: 1).")
        command.add_argument("--check-only", action="store_true", help="Check inputs, Docker, login cache, and CLI isolation without model calls.")
    args = parser.parse_args()
    try:
        if args.command == "preview":
            rows = split_rows(args.source, args.split)
            if not 0 <= args.index < len(rows):
                raise ValueError(f"Index out of range for {len(rows):,} {args.split} rows.")
            print(teacher_prompt(rows[args.index], TEACHER_PROMPT.read_text(encoding="utf-8")), end="")
            return 0
        if args.start < 0 or (args.stop is not None and args.stop <= args.start):
            raise ValueError("--start and --stop must specify a nonempty range starting at zero or later.")
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError("--timeout must be a finite number of seconds greater than zero.")
        if args.workers < 1:
            raise ValueError("--workers must be a positive integer.")
        if args.command == "run":
            if args.output_dir is None:
                source = args.source.resolve()
                if source.name != "shard.jsonl" or source.parent.parent != BUNDLED_SHARDS:
                    raise ValueError("--output-dir is required for inputs outside the bundled shard folders.")
                args.output_dir = source.parent
            config = json.loads(args.config.read_text(encoding="utf-8"))
            if (not isinstance(config, dict) or config.get("model") not in MODELS
                    or config.get("reasoning_effort") not in EFFORTS):
                raise ValueError(f"{args.config}: expected a supported model and reasoning_effort.")
            args.model = args.model or config["model"]
            args.reasoning_effort = args.reasoning_effort or config["reasoning_effort"]
            # Give SIGTERM the same cleanup path as Ctrl-C.
            signal.signal(signal.SIGTERM, signal.default_int_handler)
            launch(args)
        else:
            if not args.model or not args.reasoning_effort:
                raise ValueError("The Docker worker requires the launcher's resolved model and reasoning effort.")
            worker(args)
    except KeyboardInterrupt:
        print("SFT generation interrupted.", file=sys.stderr)
        return 130
    except subprocess.CalledProcessError as exc:
        print(f"Docker Compose exited with status {exc.returncode}.", file=sys.stderr)
        return 1
    except (ValueError, OSError, codex.GenerationError) as exc:
        print(f"SFT reference generation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

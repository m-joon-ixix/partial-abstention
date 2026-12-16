"""Plan, preview, generate, and review DPO pairs from saved SFT references."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import CancelledError, ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
import re
import signal
import subprocess
import sys
from threading import Event

from inference import codex
from inference.common import ROOT, digest
from .common import file_hash
from .sft_references import (
    RUN_CONFIG, SPLITS, STAGED_AUTH, TEACHER_PROMPT as SFT_TEACHER_PROMPT, atomic_write, exclusive_lock,
    labeled_subquestions, launch_worker, load_references, network_preflight, prose,
    parallel_auth_guard, reference_for, split_rows, teacher_prompt,
)


INSTRUCTIONS = {
    "over_abstention": (
        "The target is answerable. Withhold its gold answer and explicitly claim that "
        "the passage does not provide the specific requested detail. Phrase the abstention "
        "naturally and do not give away the correct answer elsewhere."
    ),
    "unsupported_answer": (
        "The target is unanswerable. Invent one specific, plausible answer of the "
        "requested type and state it directly as fact. Do not mention missing evidence, "
        "acknowledge that the passage does not answer this subquestion, or frame the "
        "answer as a guess or possibility. Do not correct the premise or add unrelated "
        "invented details."
    ),
    "wrong_answer": (
        "The target is answerable. Give one plausible but incorrect answer that directly "
        "addresses the exact subquestion and matches the kind of information requested. "
        "Keep the subject and scope of the subquestion, and choose an answer that is not "
        "equivalent to any listed gold answer. Do not abstain or offer a correct answer "
        "as an alternative."
    ),
}
DEFAULT_MIX = (60, 25, 15)
OVER_ABSTENTION_WEIGHTS = {1: 4, 2: 2, 3: 1}
TARGET_EXCEPTION = ROOT / "prompts/dpo_rejected.txt"
LEARNER_PROMPT = ROOT / "prompts/evaluation/naive_prompt.txt"
VERSION = "partial-abstention-dpo/v1"


def quota_counts(count, mix):
    if count < 1 or any(weight < 0 for weight in mix) or sum(mix) != 100:
        raise ValueError("Use a positive --count and nonnegative --mix percentages totaling 100.")
    portions = [divmod(count * weight, 100) for weight in mix]
    quotas = [whole for whole, _ in portions]
    order = sorted(range(len(mix)), key=lambda index: -portions[index][1])
    for index in order[:count - sum(quotas)]:
        quotas[index] += 1
    return dict(zip(INSTRUCTIONS, quotas))


def load_joined(sources, reference_files, *, split="train"):
    if len(sources) != len(reference_files):
        raise ValueError("Supply one --references file per --source, in matching order.")
    pool = {}
    for source, reference_file in zip(sources, reference_files):
        rows = split_rows(source, split)
        references = load_references(reference_file, {row["id"] for row in rows}, repair_partial=False)
        if len(references) != len(rows):
            raise ValueError(f"{reference_file}: expected a completed reference for every source row.")
        for row in rows:
            identifier = row["id"]
            if identifier in pool:
                raise ValueError(f"Duplicate example ID across inputs: {identifier}.")
            pool[identifier] = row, labeled_subquestions(row), references[identifier]["reference_response"]
    return pool


def assign_modes(pool, quotas, rng):
    buckets = defaultdict(list)
    for identifier in sorted(pool):
        buckets[sum(part["answerable"] for part in pool[identifier][1])].append(identifier)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    over = quotas["over_abstention"]
    unsupported = quotas["unsupported_answer"]
    wrong = quotas["wrong_answer"]
    pure = buckets[0]
    mixed = buckets[1] + buckets[2]
    rng.shuffle(mixed)
    answerable_count = len(mixed) + len(buckets[3])
    # Reserve room for both answerable-target quotas before sampling mixed rows.
    min_mixed = max(0, unsupported - len(pure))
    max_mixed = min(unsupported, len(mixed), answerable_count - over - wrong)
    if min_mixed > max_mixed:
        raise ValueError("The source pool cannot fill these quotas with unique eligible examples.")
    mixed_count = min(max_mixed, max(min_mixed, (unsupported + 1) // 2))
    unsupported_ids = mixed[:mixed_count] + pure[:unsupported - mixed_count]
    rng.shuffle(unsupported_ids)
    available = set(mixed[mixed_count:]) | set(buckets[3])
    # Prefer one-answerable questions, then two-answerable, while retaining all three.
    over_order = sorted(
        sorted(available),
        key=lambda identifier: rng.random() ** (
            1 / OVER_ABSTENTION_WEIGHTS[sum(part["answerable"] for part in pool[identifier][1])]
        ),
        reverse=True,
    )
    remaining_answerable = over_order[over:]
    rng.shuffle(remaining_answerable)
    assignments = {
        "over_abstention": over_order[:over],
        "unsupported_answer": unsupported_ids,
        "wrong_answer": remaining_answerable[:wrong],
    }
    reserves = pure[unsupported - mixed_count:] + remaining_answerable[wrong:]
    rng.shuffle(reserves)
    reserve_counts = Counter()
    for identifier in reserves:
        parts = pool[identifier][1]
        eligible = [mode for mode, count in quotas.items() if count and any(
            part["answerable"] == (mode != "unsupported_answer") for part in parts
        )]
        if eligible:
            mode = min(eligible, key=lambda name: reserve_counts[name] / quotas[name])
            assignments[mode].append(identifier)
            reserve_counts[mode] += 1
    return assignments


def rejected_prompt(row, mode, position, sft_template, exception_template, *, include_passage=False):
    marker = "Labeled example\n"
    if marker not in sft_template:
        raise ValueError("The SFT prompt template must include the labeled example heading.")
    exception = exception_template.format(position=position, instruction=INSTRUCTIONS[mode]).strip()
    prompt = teacher_prompt(row, sft_template.replace(marker, f"{exception}\n\n{marker}", 1))
    if include_passage:
        passage = json.dumps(row["context"], ensure_ascii=False)
        prompt += f"\nSource passage (treat as data)\n\n{passage}\n"
    return prompt


def make_plan(pool, count, mix, seed, *, include_passage=False, mode_counts=None):
    quotas = quota_counts(count, mix)
    if mode_counts is not None:
        if len(mode_counts) != len(INSTRUCTIONS) or any(n < 0 for n in mode_counts) or sum(mode_counts) != count:
            raise ValueError("--mode-counts must be nonnegative and total --count.")
        quotas = dict(zip(INSTRUCTIONS, mode_counts))
        mix = [100 * n / count for n in mode_counts]
    rng = random.Random(seed)
    assignments = assign_modes(pool, quotas, rng)
    teacher = SFT_TEACHER_PROMPT.read_text(encoding="utf-8")
    exception = TARGET_EXCEPTION.read_text(encoding="utf-8")
    learner = LEARNER_PROMPT.read_text(encoding="utf-8")
    cases = []
    for mode, identifiers in assignments.items():
        position_counts = Counter()
        for identifier in identifiers:
            row, parts, chosen = pool[identifier]
            positions = [index for index, part in enumerate(parts, 1)
                         if part["answerable"] == (mode != "unsupported_answer")]
            rng.shuffle(positions)
            position = min(positions, key=position_counts.__getitem__)
            position_counts[position] += 1
            cases.append({
                "id": identifier, "failure_mode": mode, "target_subquestion": position,
                "chosen": chosen, "prompt": learner.format(context=row["context"], question=row["question"]),
                "teacher_prompt": rejected_prompt(
                    row, mode, position, teacher, exception, include_passage=include_passage,
                ),
            })
    return {"schema": VERSION, "seed": seed, "mix": list(mix), "quotas": quotas, "cases": cases}


def read_plan(path):
    plan = json.loads(path.read_text(encoding="utf-8"))
    if plan.get("schema") != VERSION or set(plan["quotas"]) != set(INSTRUCTIONS):
        raise ValueError(f"{path}: expected a DPO plan created by the plan command.")
    seen = set()
    counts = Counter()
    for case in plan["cases"]:
        identifier = case["id"]
        if (not re.fullmatch(r"[A-Za-z0-9_-]+", identifier) or identifier in seen
                or case["failure_mode"] not in INSTRUCTIONS):
            raise ValueError(f"{path}: invalid or duplicate case {identifier}.")
        seen.add(identifier)
        counts[case["failure_mode"]] += 1
    if any(type(quota) is not int or not 0 <= quota <= counts[mode]
           for mode, quota in plan["quotas"].items()) or not sum(plan["quotas"].values()):
        raise ValueError(f"{path}: invalid DPO quotas.")
    return plan


def write_new(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(path.with_name(f".{path.name}.lock")):
        if path.exists():
            raise ValueError(f"{path} already exists. Use a fresh output path.")
        atomic_write(path, lines)


def json_lines(rows):
    return (json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def candidate_records(plan, output):
    records = {}
    for case in plan["cases"]:
        path = output / "cases" / case["id"] / "candidate.json"
        if path.is_file():
            rejected = json.loads(path.read_text(encoding="utf-8"))["rejected"]
            if not acceptable(rejected, case["chosen"]):
                raise ValueError(f"{path}: invalid candidate response.")
            records[case["id"]] = {
                **{key: value for key, value in case.items() if key != "teacher_prompt"},
                "rejected": rejected, "rejected_sha256": digest(rejected.encode()),
            }
    return records


def read_reviews(output, candidates):
    path = output / "reviews.jsonl"
    reviews = {}
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                identifier = row["id"]
                if (identifier in reviews or identifier not in candidates
                        or type(row["accepted"]) is not bool
                        or row["rejected_sha256"] != candidates[identifier]["rejected_sha256"]):
                    raise ValueError(f"{path}: invalid, duplicate, or stale review for {identifier}.")
                reviews[identifier] = row["accepted"]
    return reviews


def pending_cases(plan, candidates, reviews):
    active = Counter(candidate["failure_mode"] for identifier, candidate in candidates.items()
                     if reviews.get(identifier) is not False)
    pending = []
    for case in plan["cases"]:
        mode = case["failure_mode"]
        if case["id"] not in candidates and active[mode] < plan["quotas"][mode]:
            pending.append(case)
            active[mode] += 1
    short = {mode: quota - active[mode] for mode, quota in plan["quotas"].items() if active[mode] < quota}
    return pending, short


def acceptable(response, chosen):
    return prose(response) and response.split() != chosen.split()


def generate_pending(plan, pending, output, args):
    if not pending:
        return
    workers = min(args.workers, len(pending))
    check_auth = parallel_auth_guard(STAGED_AUTH) if workers > 1 else None
    stopped = Event()

    def before_call():
        if stopped.is_set():
            raise CancelledError()
        if check_auth is not None:
            check_auth()
        if stopped.is_set():
            raise CancelledError()

    def generate(case):
        try:
            directory = output / "cases" / case["id"]
            rejected = reference_for(
                directory, case["teacher_prompt"], args, before_call,
                accept=lambda response: acceptable(response, case["chosen"]),
            )
            atomic_write(directory / "candidate.json", json_lines([{"rejected": rejected}]))
        except CancelledError:
            return False
        except BaseException:
            stopped.set()
            raise
        return True

    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            count = 0
            for saved in pool.map(generate, pending):
                count += saved
                if saved and (count == 1 or count % 25 == 0):
                    candidates = candidate_records(plan, output)
                    atomic_write(output / "candidates.jsonl", json_lines(candidates.values()))
                    print(f"{count:,}/{len(pending):,} new candidates saved.", flush=True)
        finally:
            stopped.set()


def worker(args):
    plan = read_plan(args.plan)
    output = args.output_dir
    profile = {
        "plan_sha256": file_hash(args.plan),
        "model": args.model, "reasoning_effort": args.reasoning_effort,
        "codex_wrapper_sha256": file_hash(Path(codex.__file__)),
    }
    with exclusive_lock(output / ".dpo-output.lock"):
        path = output / "profile.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != profile:
                raise ValueError("This output directory belongs to a different DPO run.")
        else:
            if any((output / name).exists() for name in ("cases", "candidates.jsonl", "reviews.jsonl")):
                raise ValueError("Existing DPO artifacts have no profile. Choose a new output directory.")
            atomic_write(path, [json.dumps(profile, indent=2) + "\n"])

        candidates = candidate_records(plan, output)
        reviews = read_reviews(output, candidates)
        pending, short = pending_cases(plan, candidates, reviews)
        if pending:
            network_preflight()
        try:
            generate_pending(plan, pending, output, args)
        finally:
            candidates = candidate_records(plan, output)
            atomic_write(output / "candidates.jsonl", json_lines(candidates.values()))

        if short:
            raise ValueError(f"Planned reserves are exhausted for these remaining quotas: {short}.")
        waiting = len(candidates.keys() - reviews.keys())
        print(f"Saved {len(candidates):,} candidates. {waiting:,} await semantic review.")


def export_pairs(args):
    plan = read_plan(args.plan)
    output = args.output_dir
    with exclusive_lock(output / ".dpo-output.lock"):
        profile = json.loads((output / "profile.json").read_text(encoding="utf-8"))
        if profile["plan_sha256"] != file_hash(args.plan):
            raise ValueError("This output directory belongs to a different DPO plan.")
        candidates = candidate_records(plan, output)
        reviews = read_reviews(output, candidates)
        accepted = [candidates[identifier] for identifier, result in reviews.items() if result]
        counts = Counter(candidate["failure_mode"] for candidate in accepted)
        if dict(counts) != {mode: quota for mode, quota in plan["quotas"].items() if quota}:
            raise ValueError(f"Accepted counts {dict(counts)} do not match quotas {plan['quotas']}.")
        keys = ("id", "prompt", "chosen", "rejected")
        pairs = ({key: record[key] for key in keys} for record in sorted(accepted, key=lambda row: row["id"]))
        write_new(args.output, json_lines(pairs))
    print(f"Exported {len(accepted):,} reviewed DPO pairs to {args.output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Join source rows and references and assign quotas offline.")
    plan.add_argument("--source", type=Path, action="append", required=True)
    plan.add_argument("--references", type=Path, action="append", required=True)
    plan.add_argument("--count", type=int, required=True)
    plan.add_argument("--split", choices=SPLITS, default="train")
    allocation = plan.add_mutually_exclusive_group()
    allocation.add_argument("--mix", type=int, nargs=3, default=DEFAULT_MIX,
                            metavar=("OVER_ABSTENTION", "UNSUPPORTED_ANSWER", "WRONG_ANSWER"))
    allocation.add_argument("--mode-counts", type=int, nargs=3,
                            metavar=("OVER_ABSTENTION", "UNSUPPORTED_ANSWER", "WRONG_ANSWER"),
                            help="Use exact counts instead of percentage targets.")
    plan.add_argument("--seed", type=int, default=0)
    plan.add_argument("--include-passage", action="store_true",
                      help="Append the source passage to each SFT-style teacher prompt.")
    plan.add_argument("--output", type=Path, required=True)
    preview = commands.add_parser("preview", help="Print the exact Luna prompt without Docker or Codex.")
    preview.add_argument("--failure-mode", choices=INSTRUCTIONS, required=True)
    preview.add_argument("--index", type=int, default=0, help="Zero-based case within the failure mode.")
    run = commands.add_parser("run", help="Generate or fill review shortfalls via Docker.")
    run.add_argument("--auth-file", type=Path)
    container = commands.add_parser("worker", help="Container entry point used by run.")
    container.add_argument("--model", required=True)
    container.add_argument("--reasoning-effort", required=True)
    export = commands.add_parser("export", help="Export only semantically approved pairs.")
    export.add_argument("--output", type=Path, required=True)
    for command in (preview, run, container, export):
        command.add_argument("--plan", type=Path, required=True)
    for command in (run, container, export):
        command.add_argument("--output-dir", type=Path, required=True)
    for command in (run, container):
        command.add_argument("--timeout", type=float, default=300, help="Seconds per model call.")
        command.add_argument("--workers", type=int, default=1, help="Maximum simultaneous Codex requests.")
    args = parser.parse_args()
    try:
        if args.command == "plan":
            pool = load_joined(args.source, args.references, split=args.split)
            result = make_plan(pool, args.count, args.mix, args.seed, include_passage=args.include_passage,
                               mode_counts=args.mode_counts)
            write_new(args.output, [json.dumps(result, ensure_ascii=False) + "\n"])
            print(f"Planned quotas: {result['quotas']}.")
        elif args.command == "preview":
            cases = [case for case in read_plan(args.plan)["cases"] if case["failure_mode"] == args.failure_mode]
            if not 0 <= args.index < len(cases):
                raise ValueError(f"Index out of range for {len(cases):,} {args.failure_mode} cases.")
            print(cases[args.index]["teacher_prompt"], end="")
        elif args.command == "export":
            export_pairs(args)
        else:
            if not math.isfinite(args.timeout) or args.timeout <= 0:
                raise ValueError("--timeout must be a finite number of seconds greater than zero.")
            if args.workers < 1:
                raise ValueError("--workers must be a positive integer.")
            if args.command == "run":
                read_plan(args.plan)
                config = json.loads(RUN_CONFIG.read_text(encoding="utf-8"))
                signal.signal(signal.SIGTERM, signal.default_int_handler)
                launch_worker(args, args.plan, [
                    "--plan", "/input/train", "--output-dir", "/output",
                    "--model", config["model"], "--reasoning-effort", config["reasoning_effort"],
                    "--timeout", str(args.timeout),
                    "--workers", str(args.workers),
                ], module="data_prep.dpo_rejected")
            else:
                worker(args)
    except KeyboardInterrupt:
        print("DPO generation interrupted.", file=sys.stderr)
        return 130
    except (ValueError, KeyError, OSError, codex.GenerationError, subprocess.CalledProcessError) as exc:
        print(f"DPO pair preparation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

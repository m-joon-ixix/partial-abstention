"""Draw K on-policy samples per prompt from the SFT adapter, as raw material for DPO pairs.

Prompts are rendered exactly as in SFT training (training/sft_lora.py): the naive prompt as one
user turn through the base tokenizer's chat template, thinking off. Each prompt gets one
generate() call with num_return_sequences=K, seeded from (seed, example id), so a resumed or
re-sharded run reproduces the same prompts' samples on the same hardware and software.

    # Check inputs and print the run identity; no torch needed.
    python -m training.dpo_sample run --config configs/dpo_sample_qwen3_8b.json \
        --output-dir OUT --split train --pilot --dry-run

    # Inside a Slurm GPU allocation (see jobs/nexus/dpo/sample.sbatch).
    python -m training.dpo_sample run --config configs/dpo_sample_qwen3_8b.json \
        --output-dir OUT --num-shards 4 --shard-index 0

    # Diversity and memorization summary of finished shards; no judge calls.
    python -m training.dpo_sample summarize OUT

Later DPO iterations sample from the current policy instead of the SFT adapter: the config's SFT
adapter and each --merge-adapter are merged in order, then --adapter (the newest DPO adapter) is
applied on top, the same stack inference.run uses. --only-ids restricts the split to fresh questions.

    python -m training.dpo_sample run --config configs/dpo_sample_qwen3_8b.json --output-dir OUT \
        --only-ids ITER2.ids --adapter RUNS/iter1/final_adapter --num-shards 3 --shard-index 0

Rows are written one per prompt (all K samples together) to OUT/shard-II-of-NN.jsonl, with a
matching .manifest.json. Judging the samples and forming pairs are separate later steps.
Val samples are a diagnostic (does over-abstention show up more on unseen prompts?); DPO
training pairs come from train only.
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inference.common import (adapter_stack_identity, canonical, completed_rows, digest, load_data,  # noqa: E402
                              load_prompt, parse_response, render_messages, sample_seed)
from training.adapters import load_adapter, model_class  # noqa: E402


def resolve(path):
    """Expand $VARS; relative paths are relative to the repository root."""
    expanded = Path(os.path.expandvars(str(path)))
    if "$" in str(expanded):
        raise ValueError(f"Unset environment variable in path {path}")
    return expanded if expanded.is_absolute() else ROOT / expanded


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def id_rank(example_id):
    """Order-independent, stable pseudo-random rank for an example."""
    return digest(canonical(["dpo-pilot", example_id]).encode())


def select_pilot(rows, counts):
    """Pick counts[category] rows from each category, by a stable hash of the id.

    The result keeps the dataset's original order, so it does not depend on how rows were
    read. Every category in the data must have a count; a count too large raises.
    """
    by_category = defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row)
    counts = {k: v for k, v in counts.items() if not k.startswith("_")}
    if set(counts) != set(by_category):
        raise ValueError(f"Pilot counts cover {sorted(counts)}; data has {sorted(by_category)}")
    chosen = set()
    for category, wanted in counts.items():
        if type(wanted) is not int or wanted < 0:
            raise ValueError(f"Pilot count for {category} must be a nonnegative integer")
        members = sorted(by_category[category], key=lambda r: id_rank(r["id"]))
        if len(members) < wanted:
            raise ValueError(f"Category {category} has only {len(members)} rows; need {wanted}")
        chosen.update(r["id"] for r in members[:wanted])
    return [row for row in rows if row["id"] in chosen]


def shard(rows, num_shards, index):
    """Strided shards: every shard gets a similar category mix."""
    if not 0 <= index < num_shards:
        raise ValueError(f"Shard index {index} outside 0..{num_shards - 1}")
    return rows[index::num_shards]


def trim_at_eos(tokens, eos_ids):
    """Cut a returned sequence after its first EOS; later tokens are batch padding."""
    for position, token in enumerate(tokens):
        if token in eos_ids:
            return tokens[:position + 1], True
    return list(tokens), False


def finish_reason(tokens, stopped, end_of_turn_id):
    """"stop" only when the sample ends with the end-of-turn token (when the config names one), since
    DPO trains on answers ending in it; another EOS token (Gemma 4 also stops on <eos> and one more
    id) gives "other_eos", and such samples are never used in pairs."""
    if not stopped:
        return "length"
    return "stop" if end_of_turn_id is None or tokens[-1] == end_of_turn_id else "other_eos"


def excluded_ids(folders):
    """Ids already sampled in earlier runs (their shard-*.jsonl outputs), to skip.

    Seeds depend only on (seed, id), so resampling a question would repeat its samples exactly.
    """
    ids = set()
    for folder in folders or []:
        files = sorted(Path(folder).glob("shard-*-of-*.jsonl"))
        if not files:
            raise ValueError(f"No shard outputs to exclude in {folder}")
        for path in files:
            ids.update(json.loads(line)["id"] for line in path.open(encoding="utf-8") if line.strip())
    return ids


def shard_path(output_dir, num_shards, index):
    return Path(output_dir) / f"shard-{index:02d}-of-{num_shards:02d}.jsonl"


def match_sft_references(rows, prompt, sft_rows):
    """Map id -> SFT target y, proving each rendered prompt equals an SFT input x exactly.

    The post-train files hold only x/y, so rows are matched by prompt text, not position.
    """
    by_x = {}
    for sft in sft_rows:
        if sft["x"] in by_x:
            raise ValueError("SFT file has duplicate inputs; cannot match rows by prompt text")
        by_x[sft["x"]] = sft["y"]
    if len(by_x) != len(rows):
        raise ValueError(f"SFT file has {len(by_x)} rows; the split has {len(rows)}")
    references = {}
    for row in rows:
        x = render_messages(prompt, row)[0]["content"]
        if x not in by_x:
            raise ValueError(f"Rendered prompt for {row['id']} matches no SFT input")
        references[row["id"]] = by_x[x]
    return references


def load_inputs(config, split, pilot):
    """Rows, prompt text and SFT reference targets (or None), all validated."""
    spec = config["data"]["splits"][split]
    data_path = resolve(spec["path"])
    actual = file_sha256(data_path)
    if actual != spec["sha256"]:
        raise ValueError(f"{data_path} sha256 {actual} does not match the pinned {spec['sha256']}")
    rows = load_data(data_path)
    if len(rows) != spec["rows"]:
        raise ValueError(f"Expected {spec['rows']} {split} rows, found {len(rows)}")
    prompt = load_prompt(resolve(config["prompt"]))
    references = None
    try:
        sft_file = resolve(spec["sft_reference"]) if spec.get("sft_reference") else None
    except ValueError:
        sft_file = None
    if sft_file is not None and sft_file.is_file():
        sft_rows = [json.loads(line) for line in sft_file.open(encoding="utf-8") if line.strip()]
        references = match_sft_references(rows, prompt, sft_rows)
    else:
        sft_file = None
    if pilot:
        rows = select_pilot(rows, config["pilot"][split])
    return rows, prompt, references, data_path, sft_file


def run(args):
    config = json.loads(args.config.read_text())
    spec, sampling = config["model"], config["sampling"]
    rows, prompt, references, data_path, sft_file = load_inputs(config, args.split, args.pilot)
    excluded = excluded_ids(args.exclude_from)
    rows = [row for row in rows if row["id"] not in excluded]
    only = None
    if args.only_ids:
        only = set(args.only_ids.read_text().split())
        missing = only - {row["id"] for row in rows}
        if missing:
            raise ValueError(f"{len(missing)} --only-ids are not in the {args.split} split (or are excluded)")
        rows = [row for row in rows if row["id"] in only]
    selected = shard(rows, args.num_shards, args.shard_index)
    adapter_dir = resolve(config["adapter"]["dir"])
    if args.merge_adapter and args.adapter is None:
        raise ValueError("--merge-adapter needs --adapter")
    # Policy stack, merged in order, then the top adapter (unmerged). Without --adapter: the SFT adapter alone.
    merges = [adapter_dir] + [resolve(str(p)) for p in args.merge_adapter] if args.adapter is not None else []
    top = resolve(str(args.adapter)) if args.adapter is not None else adapter_dir
    identity = {
        "config": config, "split": args.split, "pilot": args.pilot,
        "excluded_ids_sha256": digest(canonical(sorted(excluded)).encode()) if excluded else None,
        "num_shards": args.num_shards, "shard_index": args.shard_index,
        "data_sha256": config["data"]["splits"][args.split]["sha256"],
        "prompt_sha256": digest(prompt.encode()),
        "sampler_sha256": file_sha256(Path(__file__)),
        "common_sha256": file_sha256(ROOT / "inference/common.py"),
    }
    if only is not None:
        identity["only_ids_sha256"] = digest(canonical(sorted(only)).encode())
    if args.dry_run:
        print(json.dumps({
            "split": args.split, "pilot": args.pilot, "excluded": len(excluded),
            "rows_in_shard": len(selected),
            "categories": dict(sorted(Counter(r["category"] for r in selected).items())),
            "sft_prompt_check": "passed" if references is not None else "skipped (no SFT file)",
            "adapter_present": (adapter_dir / "adapter_model.safetensors").is_file(),
            "output": str(shard_path(args.output_dir, args.num_shards, args.shard_index)),
            "run_id_before_runtime": digest(canonical(identity).encode()),
        }, indent=2))
        return
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run sampling inside a Slurm allocation, not on a login node.")

    import importlib.metadata
    import torch
    import transformers
    from transformers import AutoTokenizer, GenerationConfig, set_seed

    transformers.utils.logging.disable_progress_bar()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("This sampler requires exactly one visible CUDA GPU.")
    adapter_config = json.loads((adapter_dir / "adapter_config.json").read_text())
    if adapter_config.get("base_model_name_or_path") != spec["model_id"]:
        raise ValueError(f"Adapter base {adapter_config.get('base_model_name_or_path')} != {spec['model_id']}")
    identity["adapter"] = {
        "adapter_sha256": file_sha256(adapter_dir / "adapter_model.safetensors"),
        "adapter_config_sha256": file_sha256(adapter_dir / "adapter_config.json"),
    }
    if args.adapter is not None:  # checks that each DPO adapter was trained on the stack below it
        identity["policy_stack"] = adapter_stack_identity(spec["model_id"], top, merges)
    identity["packages"] = {p: importlib.metadata.version(p) for p in
                            ("torch", "transformers", "peft", "accelerate", "huggingface-hub")}
    identity["gpu"] = torch.cuda.get_device_name(0)
    run_id = digest(canonical(identity).encode())

    output = shard_path(args.output_dir, args.num_shards, args.shard_index)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = completed_rows(output, run_id)
        if not done.issubset({r["id"] for r in selected}):
            raise ValueError("Output contains IDs outside this shard.")
        todo = [r for r in selected if r["id"] not in done]
        if not todo:
            print(f"Already complete: {output}")
            return

        tokenizer = AutoTokenizer.from_pretrained(spec["model_id"], revision=spec["revision"],
                                                  local_files_only=True)
        eot_id = None
        if spec.get("end_of_turn"):
            eot = tokenizer(spec["end_of_turn"], add_special_tokens=False).input_ids
            if len(eot) != 1:
                raise ValueError(f"End-of-turn token {spec['end_of_turn']!r} is not a single token")
            eot_id = eot[0]
        prepared = []
        for row in todo:  # Tokenize everything before loading weights; never truncate.
            messages = render_messages(prompt, row)
            chat = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                 **spec["chat_template_kwargs"])
            ids = tokenizer(chat, add_special_tokens=False, return_tensors="pt")
            if ids["input_ids"].shape[-1] > config["max_prompt_tokens"]:
                raise ValueError(f"{row['id']}: prompt exceeds {config['max_prompt_tokens']} tokens")
            prepared.append((row, chat, ids))

        base = model_class(spec).from_pretrained(
            spec["model_id"], revision=spec["revision"], local_files_only=True,
            dtype=torch.bfloat16, device_map={"": 0}, attn_implementation=spec["attn_implementation"])
        eos = base.generation_config.eos_token_id
        eos_ids = eos if isinstance(eos, list) else [eos]
        if eot_id is not None and eot_id not in eos_ids:
            raise ValueError(f"End-of-turn token {spec['end_of_turn']!r} ({eot_id}) is not a generation EOS {eos_ids}")
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0]
        knobs = {k: v for k, v in sampling.items() if k not in ("seed", "num_samples")}
        # Keep the base model's suppressed ids (Gemma 4: two multimodal placeholder tokens).
        suppress = getattr(base.generation_config, "suppress_tokens", None)
        generation = GenerationConfig(**knobs, num_return_sequences=sampling["num_samples"],
                                      use_cache=True, eos_token_id=eos_ids, pad_token_id=pad_id,
                                      bos_token_id=base.generation_config.bos_token_id,
                                      **({"suppress_tokens": suppress} if suppress else {}))
        # Installed as the model's own config so generate() cannot back-fill the model's shipped
        # defaults (Qwen: temperature 0.6, top_k 20) over values that equal global defaults.
        base.generation_config = generation
        model = base
        for path in merges:
            model = load_adapter(model, path, merge=True)
        model = load_adapter(model, top).eval()
        manifest = {
            "run_id": run_id, **identity, "output": str(output), "data_path": str(data_path),
            "sft_reference_path": str(sft_file) if references is not None else None,
            "adapter_path": str(top), "merged_adapter_paths": [str(p) for p in merges], "effective_generation": generation.to_dict(),
            "python": platform.python_version(), "cuda": torch.version.cuda,
            "slurm_job_id": os.environ["SLURM_JOB_ID"], "hostname": platform.node(),
            "git": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                  text=True).stdout.strip(),
            "started_at": datetime.now(timezone.utc).isoformat(),
            "rows_in_shard": len(selected), "rows_already_done": len(done),
        }
        manifest_path = output.with_suffix(".manifest.json")
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        with output.open("a") as stream, torch.inference_mode():
            for count, (row, chat, cpu_ids) in enumerate(prepared, 1):
                effective_seed = sample_seed(sampling["seed"], row["id"])
                set_seed(effective_seed)
                inputs = cpu_ids.to("cuda")
                tic = time.monotonic()
                out = model.generate(**inputs)
                elapsed = time.monotonic() - tic
                prompt_len = inputs["input_ids"].shape[-1]
                reference = references.get(row["id"]) if references is not None else None
                samples = []
                for index, sequence in enumerate(out[:, prompt_len:].tolist()):
                    tokens, stopped = trim_at_eos(sequence, eos_ids)
                    text = tokenizer.decode([t for t in tokens if t not in eos_ids], skip_special_tokens=False)
                    answer, thought, unfinished = parse_response(text, spec["alias"], False)
                    samples.append({
                        "sample_index": index, "response": answer, "raw_response": text,
                        "reasoning": thought, "unfinished_reasoning": unfinished,
                        "token_ids": tokens, "output_tokens": len(tokens),
                        "finish_reason": finish_reason(tokens, stopped, eot_id),
                        "matches_sft_reference": None if reference is None else answer == reference.strip(),
                    })
                record = {
                    "run_id": run_id, "id": row["id"], "split": args.split, "category": row["category"],
                    "answerability_mask": row["answerability_mask"], "effective_seed": effective_seed,
                    "rendered_chat": chat, "input_tokens": prompt_len,
                    "num_samples": len(samples),
                    "distinct_responses": len({s["response"] for s in samples}),
                    "samples": samples, "elapsed_seconds": elapsed,
                }
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                if count % 25 == 0 or count == len(prepared):
                    rate = (time.monotonic() - started) / count
                    print(f"{count}/{len(prepared)} prompts, {rate:.2f}s/prompt, "
                          f"~{rate * (len(prepared) - count) / 60:.0f} min left", flush=True)
        manifest.update({
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": time.monotonic() - started,
            "peak_gpu_memory_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        })
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


def summarize(args):
    records = []
    for path in sorted(Path(args.output_dir).glob("shard-*-of-*.jsonl")):
        records += [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    if not records:
        raise SystemExit(f"No shard outputs in {args.output_dir}")
    samples = [s for r in records for s in r["samples"]]
    matches = [s["matches_sft_reference"] for s in samples if s["matches_sft_reference"] is not None]
    by_category = defaultdict(list)
    for r in records:
        by_category[r["category"]].append(r)
    report = {
        "prompts": len(records), "samples": len(samples),
        "samples_per_prompt": dict(Counter(r["num_samples"] for r in records)),
        "finish_length_rate": sum(s["finish_reason"] == "length" for s in samples) / len(samples),
        "finish_other_eos_rate": sum(s["finish_reason"] == "other_eos" for s in samples) / len(samples),
        "unfinished_reasoning": sum(s["unfinished_reasoning"] for s in samples),
        "output_tokens": {"mean": statistics.mean(s["output_tokens"] for s in samples),
                          "median": statistics.median(s["output_tokens"] for s in samples),
                          "max": max(s["output_tokens"] for s in samples)},
        "distinct_responses_per_prompt": dict(sorted(Counter(r["distinct_responses"] for r in records).items())),
        "all_samples_identical_rate": sum(r["distinct_responses"] == 1 for r in records) / len(records),
        "sample_equals_sft_reference_rate": (sum(matches) / len(matches)) if matches else None,
        "by_category": {
            category: {
                "prompts": len(group),
                "mean_distinct": statistics.mean(r["distinct_responses"] for r in group),
                "sample_equals_sft_reference_rate": (
                    statistics.mean(s["matches_sft_reference"] for r in group for s in r["samples"])
                    if matches else None),
            } for category, group in sorted(by_category.items())
        },
    }
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="Sample K responses per prompt")
    run_parser.add_argument("--config", type=Path, required=True)
    run_parser.add_argument("--output-dir", type=Path, required=True)
    run_parser.add_argument("--split", choices=["train", "val"], default="train",
                            help="val is for diagnostics only; never build training pairs from it")
    run_parser.add_argument("--pilot", action="store_true",
                            help="Sample only the config's per-category pilot subset of this split")
    run_parser.add_argument("--exclude-from", type=Path, nargs="+",
                            help="Earlier sampler output folders whose questions to skip (e.g. the pilot)")
    run_parser.add_argument("--only-ids", type=Path, help="Sample only these question ids (one per line)")
    run_parser.add_argument("--adapter", type=Path,
                            help="Newest DPO adapter, applied on top of the merged SFT adapter and --merge-adapter list")
    run_parser.add_argument("--merge-adapter", type=Path, action="append", default=[],
                            help="Earlier DPO adapter merged after the SFT adapter; repeat in order")
    run_parser.add_argument("--num-shards", type=int, default=1)
    run_parser.add_argument("--shard-index", type=int,
                            default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    run_parser.add_argument("--dry-run", action="store_true")
    summary_parser = commands.add_parser("summarize", help="Summarize finished shards")
    summary_parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    (run if args.command == "run" else summarize)(args)


if __name__ == "__main__":
    main()

"""Single-GPU, batch-size-one generation with independently seeded examples."""

import argparse
from datetime import datetime, timezone
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import time

from .common import (ROOT, adapter_stack_identity, canonical, completed_rows, digest, load_config, load_data,
                     load_prompt,
                     parse_response, recommended_config_path, render_messages, render_prompt,
                     sample_seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        help="Explicit shared/custom config; default is this model's recommended config")
    parser.add_argument("--prompt", type=Path, default=ROOT / "prompts/evaluation/naive_prompt.txt")
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int, help="Smoke tests only; included in run identity")
    parser.add_argument("--adapter", type=Path,
                        help="PEFT LoRA adapter folder applied to the base model (e.g. a post-trained model)")
    parser.add_argument("--merge-adapter", type=Path, action="append",
                        help="LoRA adapter merged into the base weights (bf16 merge_and_unload) before --adapter "
                             "is applied, e.g. the SFT adapter under a DPO adapter from training/dpo_lora.py. "
                             "Repeat to merge several in order (SFT, then earlier DPO iterations)")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs without torch or model loading")
    args = parser.parse_args()
    config = load_config(args.config or recommended_config_path(args.model))
    spec = config["models"][args.model]
    if args.seed not in config["seeds"]:
        parser.error("Seed is not in the shared config.")
    rows = load_data(args.data)
    prompt = load_prompt(args.prompt)
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        rows = rows[:args.limit]
    for row in rows:
        render_prompt(prompt, row)
    # Only the chosen model and shared settings affect this job's identity.
    identity = {
        "model_alias": args.model, "model": spec, "generation": config["generation"],
        "max_sequence_tokens": config["max_sequence_tokens"], "seed": args.seed,
        "data_sha256": digest(args.data.read_bytes()), "prompt_sha256": digest(prompt.encode()),
        "runner_sha256": digest(Path(__file__).read_bytes()),
        "common_sha256": digest((ROOT / "inference/common.py").read_bytes()), "limit": args.limit,
    }
    if args.merge_adapter is not None and spec["quantization"] != "none":
        parser.error("--merge-adapter needs unquantized base weights")
    try:
        identity.update(adapter_stack_identity(spec["model_id"], args.adapter, args.merge_adapter))
    except ValueError as exc:
        parser.error(str(exc))
    run_id = digest(canonical(identity).encode())
    if args.dry_run:
        print(json.dumps({"run_id": run_id, "examples": len(rows), **identity}, indent=2))
        return
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inference inside a Slurm allocation, not on a login node.")
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GenerationConfig, set_seed

    transformers.utils.logging.disable_progress_bar()

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("This runner requires exactly one visible CUDA GPU.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This config requires a GPU with BF16 support (e.g. RTX A5000 or A6000).")
    versions = {p: importlib.metadata.version(p) for p in
                ("torch", "transformers", "accelerate", "bitsandbytes", "huggingface-hub")
                + (("peft",) if args.adapter is not None else ())}
    # Runtime differences must not silently append to an earlier run.
    identity["packages"] = versions
    identity["gpu"] = torch.cuda.get_device_name(0)
    run_id = digest(canonical(identity).encode())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(args.output.suffix + ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = completed_rows(args.output, run_id)
        if not done.issubset({row["id"] for row in rows}):
            raise ValueError("Output contains IDs outside this dataset.")
        if len(done) == len(rows):
            print(f"Already complete: {args.output}")
            return
        tokenizer = AutoTokenizer.from_pretrained(
            spec["model_id"], revision=spec["revision"], local_files_only=True, trust_remote_code=False)
        template_hash = digest(canonical(tokenizer.chat_template).encode())
        # Preflight every prompt on CPU before loading GPU weights; never truncate evidence.
        prepared = []
        for row in rows:
            if row["id"] in done:
                continue
            text = render_prompt(prompt, row)
            chat = tokenizer.apply_chat_template(
                render_messages(prompt, row), tokenize=False,
                add_generation_prompt=True, **spec["chat_template_kwargs"])
            inputs = tokenizer(chat, add_special_tokens=False, return_tensors="pt")
            if inputs["input_ids"].shape[-1] + config["generation"]["max_new_tokens"] > config["max_sequence_tokens"]:
                raise ValueError(f"Example {row['id']} exceeds token budget; context was NOT truncated.")
            prepared.append((row, text, chat, inputs))
        torch.cuda.reset_peak_memory_stats()
        kwargs = dict(revision=spec["revision"], local_files_only=True, trust_remote_code=False,
                      dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
        if spec["quantization"] == "bnb-nf4":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16)
        loader = AutoModelForCausalLM if spec["loader"] == "causal" else transformers.AutoModelForMultimodalLM
        model = loader.from_pretrained(spec["model_id"], **kwargs).eval()
        if args.merge_adapter or args.adapter is not None:
            from training.adapters import load_adapter  # refuses adapters that do not fully load
        for merge_adapter in args.merge_adapter or []:
            model = load_adapter(model, merge_adapter, merge=True).eval()
        if args.adapter is not None:
            model = load_adapter(model, args.adapter).eval()
        generation = GenerationConfig(
            **config["generation"], use_cache=True,
            eos_token_id=model.generation_config.eos_token_id,
            bos_token_id=model.generation_config.bos_token_id,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
        metadata = {
            "run_id": run_id, **identity, "chat_template_sha256": template_hash,
            "adapter_path": str(args.adapter.resolve()) if args.adapter is not None else None,
            "merged_adapter_path": (str(args.merge_adapter[0].resolve()) if len(args.merge_adapter) == 1 else
                                    [str(m.resolve()) for m in args.merge_adapter]) if args.merge_adapter else None,
            "effective_generation": generation.to_dict(), "python": platform.python_version(),
            "cuda": torch.version.cuda, "slurm_job_id": os.environ["SLURM_JOB_ID"],
            "gpu_total_memory_gib": torch.cuda.get_device_properties(0).total_memory / 1024**3,
            "hostname": platform.node(), "started_at": datetime.now(timezone.utc).isoformat(),
            "settings_status": config["settings_status"],
            "driver": subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip(),
        }
        args.output.with_suffix(".manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
        with args.output.open("a") as stream, torch.inference_mode():
            for row, text, chat, cpu_inputs in prepared:
                effective_seed = sample_seed(args.seed, row["id"])
                set_seed(effective_seed)
                inputs = cpu_inputs.to("cuda")
                torch.cuda.synchronize()
                start = time.monotonic()
                outputs = model.generate(**inputs, generation_config=generation)
                torch.cuda.synchronize()
                elapsed = time.monotonic() - start
                tokens = outputs[0, inputs["input_ids"].shape[-1]:].tolist()
                eos = generation.eos_token_id
                eos_ids = eos if isinstance(eos, list) else [eos]
                stopped = bool(tokens and tokens[-1] in eos_ids)
                raw = tokenizer.decode(tokens, skip_special_tokens=False)
                # Remove only actual EOS/PAD IDs; keep reasoning/channel delimiters.
                clean = tokenizer.decode([t for t in tokens if t not in eos_ids and t != generation.pad_token_id],
                                         skip_special_tokens=False)
                answer, thought, unfinished = parse_response(
                    clean, args.model, spec["chat_template_kwargs"].get("enable_thinking", False))
                result = {
                    "run_id": run_id, "id": row["id"], "model_alias": args.model,
                    "seed": args.seed, "effective_seed": effective_seed, "input": row,
                    "prompt": text, "messages": render_messages(prompt, row),
                    "rendered_chat": chat, "raw_response": raw,
                    "response": answer, "reasoning": thought, "unfinished_reasoning": unfinished,
                    "generated_token_ids": tokens, "input_tokens": inputs["input_ids"].shape[-1],
                    "output_tokens": len(tokens), "finish_reason": "stop" if stopped else "length",
                    "elapsed_seconds": elapsed,
                    "peak_gpu_memory_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
                    "peak_gpu_memory_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
                }
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                print(f"{row['id']}: {len(tokens)} tokens in {elapsed:.1f}s ({result['finish_reason']})", flush=True)
        metadata["peak_gpu_memory_allocated_gib"] = torch.cuda.max_memory_allocated() / 1024**3
        metadata["peak_gpu_memory_reserved_gib"] = torch.cuda.max_memory_reserved() / 1024**3
        args.output.with_suffix(".manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()

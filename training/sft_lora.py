"""LoRA supervised fine-tuning on the partial-abstention SFT data (single GPU).

Each example is rendered exactly as inference renders the naive prompt: one user turn
through the model's chat template with add_generation_prompt=True (for Gemma 4 this ends
in an empty thought block). The target is the reference response followed by the
end-of-turn token. Loss is computed on the target tokens only.

    # Show how examples are tokenized and masked; no GPU needed.
    python -m training.sft_lora --config configs/sft_lora_qwen3_8b.json --show-examples 2

    # Train (on a GPU node; Slurm job script: jobs/nexus/sft/train.sbatch).
    python -m training.sft_lora --config configs/sft_lora_qwen3_8b.json --output-dir OUT

Model-specific settings live in the config's "model" block: "loader" ("multimodal" for Gemma 4,
"causal" for text-only models such as Qwen3), "end_of_turn" (the token that ends a model turn),
"lora_scope" (a substring every LoRA module name must contain, e.g. "language_model" to keep the
Gemma vision/audio towers frozen; null to skip) and optional "expected_lora_modules" (the run
stops if LoRA wraps a different number of modules). Data paths may use environment variables
such as $SFT_DATA.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).open(encoding="utf-8") if line.strip()]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve(path):
    path = Path(os.path.expandvars(path))
    if "$" in str(path):
        raise ValueError(f"Unset environment variable in path {path}")
    return path if path.is_absolute() else ROOT / path


def load_tokenizer(spec):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(spec["model_id"], revision=spec["revision"])


def end_of_turn(tokenizer, spec):
    """The token that closes a model turn; generation stops on it."""
    token = spec.get("end_of_turn") or {"gemma4-12b": "<turn|>"}.get(spec["alias"])
    if token is None:
        raise ValueError(f"No end-of-turn token configured for {spec['alias']}")
    ids = tokenizer(token, add_special_tokens=False).input_ids
    if len(ids) != 1:
        raise ValueError(f"End-of-turn token {token!r} is not a single token")
    return ids


def encode(row, tokenizer, spec, eot_ids, max_length):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": row["x"]}], tokenize=False, add_generation_prompt=True,
        **spec.get("chat_template_kwargs", {}))
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    target_ids = tokenizer(row["y"], add_special_tokens=False).input_ids + eot_ids
    input_ids = prompt_ids + target_ids
    if len(input_ids) > max_length:
        raise ValueError(f"Example {row.get('id')} has {len(input_ids)} tokens > max_length {max_length}")
    labels = [-100] * len(prompt_ids) + target_ids
    return {"input_ids": input_ids, "labels": labels, "prompt": prompt}


def show_examples(rows, tokenizer, spec, eot_ids, max_length, count):
    for row in rows[:count]:
        enc = encode(row, tokenizer, spec, eot_ids, max_length)
        ids, labels = enc["input_ids"], enc["labels"]
        n_prompt = sum(l == -100 for l in labels)
        print("=" * 100)
        print(f"id={row.get('id')}  category={row.get('category')}  "
              f"tokens: total={len(ids)} prompt(masked)={n_prompt} target(trained)={len(ids) - n_prompt}")
        print("-" * 40, "full text fed to the model (special tokens visible)")
        print(tokenizer.decode(ids, skip_special_tokens=False))
        print("-" * 40, "tokens that receive loss")
        print(repr(tokenizer.decode([t for t, l in zip(ids, labels) if l != -100], skip_special_tokens=False)))
        print("-" * 40, "last 12 prompt tokens | first 8 target tokens")
        print([tokenizer.convert_ids_to_tokens(t) for t in ids[n_prompt - 12:n_prompt]], "|",
              [tokenizer.convert_ids_to_tokens(t) for t in ids[n_prompt:n_prompt + 8]])


class Collator:
    """Left-pads so every target ends at the last position.

    Targets are short (<= ~100 tokens) while prompts can exceed 1,000, so the model only
    needs vocabulary logits for the last `logits_to_keep` positions. Position IDs are
    passed explicitly so left padding does not shift rotary positions.
    """

    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        import torch
        width = max(len(b["input_ids"]) for b in batch)
        def pad(seq, value):
            return [value] * (width - len(seq)) + seq
        def first_target(labels):
            return next(i for i, l in enumerate(labels) if l != -100)
        keep = max(len(b["labels"]) - first_target(b["labels"]) for b in batch) + 1
        return {
            "input_ids": torch.tensor([pad(b["input_ids"], self.pad_id) for b in batch]),
            "attention_mask": torch.tensor([pad([1] * len(b["input_ids"]), 0) for b in batch]),
            "position_ids": torch.tensor([pad(list(range(len(b["input_ids"]))), 0) for b in batch]),
            "labels": torch.tensor([pad(b["labels"], -100) for b in batch]),
            "logits_to_keep": keep,
        }


def make_trainer_class():
    import torch
    from transformers import Trainer

    class TargetOnlyLossTrainer(Trainer):
        """Causal-LM loss computed from the last `logits_to_keep` positions only.

        Equivalent to the full-sequence loss because every earlier label is -100. Summed
        token loss is divided by `num_items_in_batch` (target tokens across the gradient-
        accumulation window), matching the Trainer's default token-level averaging.
        """

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            keep = inputs.pop("logits_to_keep")
            outputs = model(**inputs, logits_to_keep=keep, use_cache=False)
            logits = outputs.logits[:, :-1, :].float()
            targets = labels[:, -keep + 1:].to(logits.device)
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100, reduction="sum")
            denominator = num_items_in_batch if num_items_in_batch is not None else (targets != -100).sum()
            loss = loss / denominator
            return (loss, outputs) if return_outputs else loss

    return TargetOnlyLossTrainer


def git_state():
    def run(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--show-examples", type=int, metavar="N", help="Print N rendered training examples and exit")
    parser.add_argument("--limit-train", type=int, help="Use only the first N training rows (smoke tests)")
    parser.add_argument("--limit-val", type=int, help="Use only the first N validation rows (smoke tests)")
    parser.add_argument("--max-steps", type=int, default=-1, help="Stop after N optimizer steps (smoke tests)")
    parser.add_argument("--resume", action="store_true", help="Resume from the latest checkpoint in --output-dir")
    parser.add_argument("--run-name", help="W&B run name (default: tracking.run_name plus the output folder's timestamp)")
    parser.add_argument("--track-smoke", action="store_true", help="Also log --max-steps smoke tests to W&B")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    spec, data, lora, train_cfg = config["model"], config["data"], config["lora"], config["training"]
    train_path, val_path = resolve(data["train"]), resolve(data["val"])
    train_rows, val_rows = load_jsonl(train_path), load_jsonl(val_path)
    if args.limit_train:
        train_rows = train_rows[:args.limit_train]
    if args.limit_val:
        val_rows = val_rows[:args.limit_val]
    for name, rows in (("train", train_rows), ("val", val_rows)):
        for i, row in enumerate(rows):
            row.setdefault("id", f"{name}-{i:05}")
    overlap = {r["x"] for r in train_rows} & {r["x"] for r in val_rows}
    if overlap:
        raise ValueError(f"{len(overlap)} prompts appear in both train and val")

    tokenizer = load_tokenizer(spec)
    eot_ids = end_of_turn(tokenizer, spec)
    if args.show_examples:
        show_examples(val_rows, tokenizer, spec, eot_ids, data["max_length"], args.show_examples)
        return
    if args.output_dir is None:
        parser.error("--output-dir is required for training")

    import torch
    import transformers
    import peft
    from transformers import TrainingArguments, set_seed

    set_seed(train_cfg["seed"])
    started = time.time()
    train_enc = [{k: v for k, v in encode(r, tokenizer, spec, eot_ids, data["max_length"]).items() if k != "prompt"}
                 for r in train_rows]
    val_enc = [{k: v for k, v in encode(r, tokenizer, spec, eot_ids, data["max_length"]).items() if k != "prompt"}
               for r in val_rows]

    model_config = transformers.AutoConfig.from_pretrained(spec["model_id"], revision=spec["revision"])
    if spec.get("loader", "multimodal") == "multimodal":
        model_class = transformers.AutoModelForMultimodalLM._model_mapping[type(model_config)]
    elif spec["loader"] == "causal":
        model_class = transformers.AutoModelForCausalLM._model_mapping[type(model_config)]
    else:
        raise ValueError(f"Unknown loader {spec['loader']!r}")
    gpu = torch.cuda.is_available()  # CPU only for local smoke tests with a tiny model
    model = model_class.from_pretrained(
        spec["model_id"], revision=spec["revision"], dtype=getattr(torch, spec["dtype"]),
        attn_implementation=spec["attn_implementation"], device_map={"": 0} if gpu else None)
    model.config.use_cache = False
    if train_cfg["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    lora_config = peft.LoraConfig(task_type="CAUSAL_LM", **lora)
    model = peft.get_peft_model(model, lora_config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    adapted = sorted({n.split(".lora_A")[0] for n, _ in model.named_parameters() if ".lora_A" in n})
    scope = spec.get("lora_scope", "language_model")
    if not adapted or (scope and any(scope not in n for n in adapted)):
        raise RuntimeError(f"LoRA targets must be inside {scope!r} only")
    expected = spec.get("expected_lora_modules")
    if expected is not None and len(adapted) != expected:
        raise RuntimeError(f"LoRA wrapped {len(adapted)} modules, expected {expected}")
    print(f"LoRA: {len(adapted)} modules, {trainable / 1e6:.1f}M trainable of {total / 1e9:.2f}B parameters", flush=True)

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "config": config, "config_path": str(args.config), "argv": sys.argv,
        "data": {"train": str(train_path), "train_sha256": sha256(train_path), "train_rows": len(train_rows),
                 "val": str(val_path), "val_sha256": sha256(val_path), "val_rows": len(val_rows),
                 "train_tokens": sum(len(e["input_ids"]) for e in train_enc),
                 "train_target_tokens": sum(sum(l != -100 for l in e["labels"]) for e in train_enc)},
        "lora_modules": len(adapted), "trainable_parameters": trainable, "total_parameters": total,
        "git": git_state(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "host": platform.node(),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "peft": peft.__version__,
                     "cuda": torch.version.cuda},
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    tracking = config.get("tracking", {"report_to": "none"})
    report_to = tracking["report_to"]
    if report_to == "wandb" and (args.max_steps < 0 or args.track_smoke):
        import wandb
        id_file = output / "wandb_run_id.txt"
        run_id = id_file.read_text().strip() if id_file.exists() else uuid.uuid4().hex[:8]
        id_file.write_text(run_id + "\n")
        run = wandb.init(
            entity=tracking["entity"], project=tracking["project"], id=run_id, resume="allow",
            name=args.run_name or f"{tracking['run_name']}-{output.name[:16]}", group=tracking.get("group"),
            tags=tracking.get("tags", []), dir=str(output),
            config={k: manifest[k] for k in ("config", "data", "lora_modules", "trainable_parameters",
                                              "total_parameters", "git", "slurm_job_id", "host", "versions", "gpu")}
                   | {"output_dir": str(output)})
        manifest["wandb"] = {"entity": run.entity, "project": run.project, "id": run.id, "url": run.url}
        (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"W&B run: {run.url}", flush=True)
    else:
        report_to = "none"

    t = train_cfg
    training_args = TrainingArguments(
        output_dir=str(output), seed=t["seed"], data_seed=t["seed"], num_train_epochs=t["num_train_epochs"],
        max_steps=args.max_steps, per_device_train_batch_size=t["per_device_train_batch_size"],
        per_device_eval_batch_size=t["per_device_eval_batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation_steps"], learning_rate=t["learning_rate"],
        lr_scheduler_type=t["lr_scheduler_type"], warmup_steps=t["warmup_ratio"],
        weight_decay=t["weight_decay"], max_grad_norm=t["max_grad_norm"], optim=t["optim"], bf16=gpu,
        logging_steps=t["logging_steps"], logging_first_step=True,
        eval_strategy="steps", eval_steps=t["eval_steps"], save_strategy="steps", save_steps=t["save_steps"],
        save_total_limit=t["save_total_limit"], load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, train_sampling_strategy="group_by_length", remove_unused_columns=False, prediction_loss_only=True,
        dataloader_num_workers=2, report_to=report_to, gradient_checkpointing=False)
    trainer = make_trainer_class()(model=model, args=training_args, train_dataset=train_enc, eval_dataset=val_enc,
                      data_collator=Collator(tokenizer.pad_token_id))
    trainer.model_accepts_loss_kwargs = True  # compute_loss already divides by num_items_in_batch
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=True if args.resume else None)
    final_eval = trainer.evaluate(metric_key_prefix="best_eval")

    final = output / "final_adapter"
    trainer.model.save_pretrained(final)
    tokenizer.save_pretrained(final)
    manifest.update({
        "final_eval": final_eval, "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_eval_loss": trainer.state.best_metric, "global_steps": trainer.state.global_step,
        "peak_gpu_memory_allocated_gib": torch.cuda.max_memory_allocated() / 2**30 if gpu else None,
        "peak_gpu_memory_reserved_gib": torch.cuda.max_memory_reserved() / 2**30 if gpu else None,
        "elapsed_seconds": time.time() - started, "log_history": trainer.state.log_history,
    })
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("final_eval", "best_checkpoint", "global_steps",
                                               "peak_gpu_memory_allocated_gib", "elapsed_seconds")}, indent=2))
    if report_to == "wandb":
        import wandb
        wandb.run.summary.update({"best_eval_loss": trainer.state.best_metric,
                                  "best_checkpoint": trainer.state.best_model_checkpoint,
                                  "peak_gpu_memory_allocated_gib": manifest["peak_gpu_memory_allocated_gib"],
                                  "elapsed_hours": manifest["elapsed_seconds"] / 3600})
        wandb.finish()


if __name__ == "__main__":
    main()

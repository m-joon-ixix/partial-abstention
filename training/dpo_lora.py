"""DPO with a fresh LoRA on top of the merged SFT model (single GPU).

Setup: base model + SFT LoRA, merged into the weights. That merged model is both the starting
policy and the frozen DPO reference. A new LoRA is trained on top of it, so at step 0 the policy
equals the reference exactly (the new LoRA's B matrices start at zero).

Pairs come from training.dpo_pairs build: both answers are samples of the SFT model for the same
prompt. Training uses the sampled token ids as they are (prompt = the stored rendered chat; answer
= the generated tokens, ending in the config's end-of-turn token, e.g. <|im_end|> for Qwen3 or
<turn|> for Gemma 4), so nothing is re-tokenized. The base model class follows the config's
"loader" ("multimodal" for Gemma 4, as in SFT training; default "causal").

Loss (sigmoid DPO, Rafailov et al. 2023), with summed answer log-probabilities:
    z    = beta * ((log pi(chosen) - log ref(chosen)) - (log pi(rejected) - log ref(rejected)))
    loss = -log sigmoid(z)  [+ nll_weight * mean per-token NLL of the chosen answer]
Reference log-probabilities are computed once, before the new LoRA is added, and cached in
OUT/reference_logps.json; no second model is kept in memory.

A share of questions (data.eval_fraction, picked by a hash of the question id) is held out for
eval loss and reward accuracy; all pairs of a question fall on the same side. These are training
diagnostics only. Checkpoints are compared with Terra v3 on val, like every other model.

    # Count pairs, show the split and one tokenized pair; no GPU needed.
    python -m training.dpo_lora --config configs/dpo_lora_qwen3_8b.json --pairs PAIRS.jsonl --show-examples 1
    # Train (see jobs/nexus/dpo/train.sbatch).
    python -m training.dpo_lora --config configs/dpo_lora_qwen3_8b.json --pairs PAIRS.jsonl --output-dir OUT

Later DPO iterations start from the previous policy: pass each earlier DPO adapter, in order, as
--merge-adapter; they are merged after the SFT adapter, and the result is the start and reference.

Output: OUT/checkpoint-*/ and OUT/final_adapter/ hold only the new (DPO) LoRA. To use it, load the
base model, merge the SFT adapter and then any merged_adapters named in OUT/run_manifest.json, then
load this adapter (inference.run: --merge-adapter SFT [--merge-adapter DPO-1 ...] --adapter OUT/final_adapter).
"""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.sft_lora import git_state, resolve, sha256  # noqa: E402

PAIR_FIELDS = ("id", "pair_type", "rendered_chat", "chosen_token_ids", "rejected_token_ids")


def load_pairs(path):
    pairs = [json.loads(line) for line in Path(path).open(encoding="utf-8") if line.strip()]
    if not pairs:
        raise ValueError(f"No pairs in {path}")
    keys = set()
    for i, pair in enumerate(pairs):
        missing = [f for f in PAIR_FIELDS if f not in pair]
        if missing:
            raise ValueError(f"Pair {i} lacks {missing}")
        if pair["chosen_token_ids"] == pair["rejected_token_ids"]:
            raise ValueError(f"Pair {i} ({pair['id']}): chosen and rejected are identical")
        key = (pair["id"], tuple(pair["chosen_token_ids"]), tuple(pair["rejected_token_ids"]))
        if key in keys:
            raise ValueError(f"Pair {i} ({pair['id']}) is repeated")
        keys.add(key)
        pair["pair_index"] = i
    return pairs


def is_eval_question(question_id, fraction, seed):
    digest = hashlib.sha256(f"{seed}:{question_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < fraction


def split_pairs(pairs, fraction, seed):
    train = [p for p in pairs if not is_eval_question(p["id"], fraction, seed)]
    held = [p for p in pairs if is_eval_question(p["id"], fraction, seed)]
    if fraction > 0 and not held:
        raise ValueError("eval_fraction > 0 but no question was held out; use more pairs or a larger fraction")
    return train, held


def encode_pair(pair, tokenizer, eot_id, max_length):
    """Prompt ids from the stored rendered chat; answer ids exactly as sampled."""
    prompt = tokenizer(pair["rendered_chat"], add_special_tokens=False).input_ids
    encoded = {"pair_index": pair["pair_index"], "prompt_ids": prompt}
    for side in ("chosen", "rejected"):
        answer = list(pair[f"{side}_token_ids"])
        if not answer or answer[-1] != eot_id:
            raise ValueError(f"{pair['id']} {side}: answer does not end with the end-of-turn token "
                             "(truncated samples cannot be pairs)")
        if len(prompt) + len(answer) > max_length:
            raise ValueError(f"{pair['id']} {side}: {len(prompt) + len(answer)} tokens > max_length {max_length}")
        encoded[f"{side}_ids"] = answer
    return encoded


class PairCollator:
    """One batch of B pairs -> 2B left-padded sequences: chosen rows first, then rejected rows.

    Left padding makes every answer end at the last position, so only the last `logits_to_keep`
    positions need vocabulary logits. Position ids are explicit so padding does not shift RoPE.
    """

    def __init__(self, pad_id, reference=None):
        self.pad_id = pad_id
        self.reference = reference  # {pair_index: (chosen_logp, rejected_logp)} or None

    def __call__(self, batch):
        import torch
        rows = [(b["prompt_ids"], b["chosen_ids"]) for b in batch] + [(b["prompt_ids"], b["rejected_ids"]) for b in batch]
        width = max(len(p) + len(a) for p, a in rows)
        keep = max(len(a) for _, a in rows) + 1
        input_ids, attention, positions, labels = [], [], [], []
        for prompt, answer in rows:
            seq = prompt + answer
            pad = width - len(seq)
            input_ids.append([self.pad_id] * pad + seq)
            attention.append([0] * pad + [1] * len(seq))
            positions.append([0] * pad + list(range(len(seq))))
            labels.append([-100] * (pad + len(prompt)) + answer)
        out = {
            "input_ids": torch.tensor(input_ids), "attention_mask": torch.tensor(attention),
            "position_ids": torch.tensor(positions), "labels": torch.tensor(labels),
            "logits_to_keep": keep, "pair_index": torch.tensor([b["pair_index"] for b in batch]),
        }
        if self.reference is not None:
            out["reference_logps"] = torch.tensor(
                [self.reference[b["pair_index"]][0] for b in batch] + [self.reference[b["pair_index"]][1] for b in batch],
                dtype=torch.float32)
        return out


def answer_logps(model, batch):
    """Summed log-probability of each row's answer tokens, and its token count."""
    import torch
    keep = batch["logits_to_keep"]
    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                position_ids=batch["position_ids"], logits_to_keep=keep, use_cache=False)
    logits = out.logits[:, :-1, :].float()
    targets = batch["labels"][:, -keep + 1:].to(logits.device)
    mask = targets != -100
    token_logps = torch.gather(logits.log_softmax(-1), 2, targets.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (token_logps * mask).sum(-1), mask.sum(-1)


def to_device(batch, device):
    return {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}


def reference_logps(model, encoded, pad_id, batch_size, device):
    """{pair_index: (chosen, rejected)} under `model` in eval mode."""
    import torch
    collate = PairCollator(pad_id)
    result = {}
    model.eval()
    ordered = sorted(encoded, key=lambda e: len(e["prompt_ids"]))
    with torch.inference_mode():
        for start in range(0, len(ordered), batch_size):
            chunk = ordered[start:start + batch_size]
            logps, _ = answer_logps(model, to_device(collate(chunk), device))
            n = len(chunk)
            for i, e in enumerate(chunk):
                result[e["pair_index"]] = (logps[i].item(), logps[n + i].item())
    return result


def dpo_terms(policy, reference, lengths, beta, nll_weight):
    """policy/reference/lengths: (2B,) with chosen rows first. Returns loss and per-pair stats."""
    import torch
    n = policy.shape[0] // 2
    chosen_reward = beta * (policy[:n] - reference[:n])
    rejected_reward = beta * (policy[n:] - reference[n:])
    margin = chosen_reward - rejected_reward
    loss = -torch.nn.functional.logsigmoid(margin)
    if nll_weight:
        loss = loss + nll_weight * (-policy[:n] / lengths[:n])
    stats = {"rewards/chosen": chosen_reward, "rewards/rejected": rejected_reward, "rewards/margin": margin,
             "rewards/accuracy": (margin > 0).float(), "logps/chosen": policy[:n], "logps/rejected": policy[n:],
             "logps/chosen_minus_ref": policy[:n] - reference[:n],
             "logps/rejected_minus_ref": policy[n:] - reference[n:]}
    return loss.mean(), stats


def make_trainer_class(beta, nll_weight, pair_types):
    import torch
    from transformers import Trainer

    class DpoTrainer(Trainer):
        """Sigmoid DPO against cached reference log-probabilities.

        Per-pair statistics are averaged over each logging window (train) or the whole eval set,
        overall and by pair type (over_abstention / fabrication).
        """

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._stats = {"train": defaultdict(list), "eval": defaultdict(list)}

        def _record(self, split, stats, pair_index):
            kinds = [pair_types[i] for i in pair_index.tolist()]
            for name, values in stats.items():
                values = values.detach().float().cpu().tolist()
                self._stats[split][name] += values
                for kind, value in zip(kinds, values):
                    self._stats[split][f"{name}/{kind}"].append(value)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            reference = inputs["reference_logps"]
            policy, lengths = answer_logps(model, inputs)
            loss, stats = dpo_terms(policy, reference.to(policy.device), lengths, beta, nll_weight)
            self._record("train" if model.training else "eval", stats, inputs["pair_index"])
            return (loss, None) if return_outputs else loss

        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
            inputs = self._prepare_inputs(inputs)
            with torch.no_grad():
                loss = self.compute_loss(model, inputs)
            return loss.detach(), None, None

        def log(self, logs, start_time=None):
            split = "eval" if any(k.startswith("eval_") for k in logs) else "train"
            prefix = "eval_" if split == "eval" else ""
            for name, values in self._stats[split].items():
                if values:
                    logs[prefix + name] = sum(values) / len(values)
            self._stats[split].clear()
            super().log(logs, start_time)

    return DpoTrainer


def load_merged_sft(spec, adapter_spec, device_map, compare_on=None, pad_id=None, batch_size=4, extra=()):
    """Base + SFT LoRA (+ `extra` earlier DPO LoRAs, in order) merged into the weights. Optionally
    reports how much merging the last adapter into bf16 weights moves answer log-probabilities, on
    the `compare_on` encoded pairs (the policy that was sampled had that adapter unmerged)."""
    from inference.common import adapter_chain
    from training.adapters import load_adapter, model_class
    import torch
    adapter_dir = resolve(adapter_spec["dir"])
    adapter_config = json.loads((adapter_dir / "adapter_config.json").read_text())
    if adapter_config.get("base_model_name_or_path") != spec["model_id"]:
        raise ValueError(f"SFT adapter base {adapter_config.get('base_model_name_or_path')} != {spec['model_id']}")
    base = model_class(spec).from_pretrained(
        spec["model_id"], revision=spec["revision"], dtype=getattr(torch, spec["dtype"]),
        attn_implementation=spec["attn_implementation"], device_map=device_map)
    sft_sha = sha256(adapter_dir / "adapter_model.safetensors")
    merged_info = []
    for path in extra:
        path = resolve(str(path))
        chain = adapter_chain(path)
        expected = [sft_sha] + [m["adapter_sha256"] for m in merged_info]
        if chain != expected:
            raise ValueError(f"{path} was not trained on the SFT adapter plus the --merge-adapter list before it "
                             f"(its run_manifest.json chain: {chain})")
        merged_info.append({"dir": str(path), "adapter_sha256": sha256(path / "adapter_model.safetensors"),
                            "adapter_config_sha256": sha256(path / "adapter_config.json")})
    stack = [adapter_dir] + [Path(m["dir"]) for m in merged_info]
    model = base
    for path in stack[:-1]:
        model = load_adapter(model, path, merge=True)
    model = load_adapter(model, stack[-1])
    device = next(model.parameters()).device
    check = None
    if compare_on:
        unmerged = reference_logps(model, compare_on, pad_id, batch_size, device)
    model = model.merge_and_unload()
    if compare_on:
        merged = reference_logps(model, compare_on, pad_id, batch_size, device)
        diffs = [abs(a - b) for i in unmerged for a, b in zip(unmerged[i], merged[i])]
        check = {"pairs": len(compare_on), "mean_abs_logp_diff": sum(diffs) / len(diffs), "max_abs_logp_diff": max(diffs)}
    info = {"dir": str(adapter_dir), "revision": adapter_spec.get("revision"), "repo": adapter_spec.get("repo"),
            "adapter_sha256": sha256(adapter_dir / "adapter_model.safetensors"),
            "adapter_config_sha256": sha256(adapter_dir / "adapter_config.json"),
            "merged_dtype": spec["dtype"], "merge_check": check}
    return model, info, merged_info


def show_examples(train, held, encoded, tokenizer, count):
    kinds = defaultdict(lambda: [0, 0])
    for p in train:
        kinds[p["pair_type"]][0] += 1
    for p in held:
        kinds[p["pair_type"]][1] += 1
    print(f"pairs: {len(train)} train / {len(held)} held out "
          f"({len({p['id'] for p in train})} / {len({p['id'] for p in held})} questions)")
    for kind, (t, h) in sorted(kinds.items()):
        print(f"  {kind}: {t} train, {h} held out")
    for e in encoded[:count]:
        print("=" * 100)
        print(tokenizer.decode(e["prompt_ids"][-40:], skip_special_tokens=False).replace("\n", "\\n"))
        for side in ("chosen", "rejected"):
            print(f"--- {side} ({len(e[side + '_ids'])} tokens, trained):",
                  repr(tokenizer.decode(e[side + "_ids"], skip_special_tokens=False)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True, help="Output of training.dpo_pairs build")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--show-examples", type=int, metavar="N", help="Print the split and N encoded pairs, then exit")
    parser.add_argument("--max-steps", type=int, default=-1, help="Stop after N optimizer steps (smoke tests)")
    parser.add_argument("--resume", action="store_true", help="Resume from the latest checkpoint in --output-dir")
    parser.add_argument("--run-name", help="W&B run name (default: tracking.run_name plus the output folder name)")
    parser.add_argument("--track-smoke", action="store_true", help="Also log --max-steps smoke tests to W&B")
    parser.add_argument("--merge-adapter", type=Path, action="append", default=[],
                        help="Earlier DPO adapter (final_adapter) merged after the SFT adapter; repeat in order. "
                             "The merged model is this run's start and reference (later DPO iterations)")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    spec, data, lora, dpo, t = config["model"], config["data"], config["lora"], config["dpo"], config["training"]
    pairs = load_pairs(args.pairs)
    train_pairs, held_pairs = split_pairs(pairs, data["eval_fraction"], t["seed"])

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(spec["model_id"], revision=spec["revision"])
    eot = tokenizer(spec["end_of_turn"], add_special_tokens=False).input_ids
    if len(eot) != 1:
        raise ValueError(f"End-of-turn token {spec['end_of_turn']!r} is not a single token")
    encoded = {p["pair_index"]: encode_pair(p, tokenizer, eot[0], data["max_length"]) for p in pairs}
    if args.show_examples:
        show_examples(train_pairs, held_pairs, [encoded[p["pair_index"]] for p in train_pairs], tokenizer,
                      args.show_examples)
        return
    if args.output_dir is None:
        parser.error("--output-dir is required for training")

    import torch
    import transformers
    import peft
    from transformers import TrainingArguments, set_seed

    set_seed(t["seed"])
    started = time.time()
    gpu = torch.cuda.is_available()
    pad_id = tokenizer.pad_token_id
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    pairs_sha = sha256(args.pairs)

    sample = random.Random(t["seed"]).sample(list(encoded.values()), min(dpo["merge_check_pairs"], len(encoded)))
    model, sft_info, merged_info = load_merged_sft(spec, config["sft_adapter"], {"": 0} if gpu else None,
                                                   compare_on=sample, pad_id=pad_id,
                                                   batch_size=t["per_device_eval_batch_size"], extra=args.merge_adapter)
    merged_shas = [m["adapter_sha256"] for m in merged_info]
    device = next(model.parameters()).device
    if sft_info["merge_check"]:
        print(f"Merge check: {json.dumps(sft_info['merge_check'])}", flush=True)

    cache = output / "reference_logps.json"
    cached = json.loads(cache.read_text()) if cache.exists() else None
    if (cached and cached["pairs_sha256"] == pairs_sha and cached["sft_adapter_sha256"] == sft_info["adapter_sha256"]
            and cached.get("merged_adapters_sha256", []) == merged_shas):
        reference = {int(k): tuple(v) for k, v in cached["logps"].items()}
        print(f"Reference log-probs from {cache}", flush=True)
    else:
        tic = time.time()
        reference = reference_logps(model, list(encoded.values()), pad_id, t["per_device_eval_batch_size"], device)
        cache.write_text(json.dumps({"pairs_sha256": pairs_sha, "sft_adapter_sha256": sft_info["adapter_sha256"],
                                     "merged_adapters_sha256": merged_shas, "logps": {str(k): v for k, v in sorted(reference.items())}}) + "\n")
        print(f"Reference log-probs for {len(reference)} pairs in {time.time() - tic:.0f}s", flush=True)

    model.config.use_cache = False
    if t["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = peft.get_peft_model(model, peft.LoraConfig(task_type="CAUSAL_LM", **lora))
    adapted = sorted({n.split(".lora_A")[0] for n, _ in model.named_parameters() if ".lora_A" in n})
    scope = spec.get("lora_scope")
    if not adapted or (scope and any(scope not in n for n in adapted)):
        raise RuntimeError(f"DPO LoRA targets must be inside {scope!r} only")
    expected = spec.get("expected_lora_modules")
    if expected is not None and len(adapted) != expected:
        raise RuntimeError(f"LoRA wrapped {len(adapted)} modules, expected {expected}")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"DPO LoRA: {len(adapted)} modules, {trainable / 1e6:.1f}M trainable", flush=True)

    def kinds(ps):
        counts = defaultdict(int)
        for p in ps:
            counts[p["pair_type"]] += 1
        return dict(counts)
    manifest = {
        "config": config, "config_path": str(args.config), "argv": sys.argv,
        "pairs": {"path": str(args.pairs.resolve()), "sha256": pairs_sha, "total": len(pairs),
                  "train": len(train_pairs), "held_out": len(held_pairs),
                  "train_by_type": kinds(train_pairs), "held_out_by_type": kinds(held_pairs),
                  "train_questions": len({p["id"] for p in train_pairs}),
                  "held_out_questions": len({p["id"] for p in held_pairs}),
                  "sample_run_ids": sorted({p.get("sample_run_id") for p in pairs if p.get("sample_run_id")})},
        "base_model": {"model_id": spec["model_id"], "revision": spec["revision"]}, "sft_adapter": sft_info,
        "merged_adapters": merged_info,
        "dpo_lora_modules": len(adapted), "trainable_parameters": trainable,
        "git": git_state(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "host": platform.node(),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "peft": peft.__version__, "cuda": torch.version.cuda},
        "gpu": torch.cuda.get_device_name(0) if gpu else None,
        "how_to_load": "base_model -> merge sft_adapter, then each of merged_adapters in order (merge_and_unload, "
                       "bf16) -> load final_adapter",
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    tracking = config.get("tracking", {"report_to": "none"})
    report_to = tracking["report_to"]
    if report_to == "wandb" and (args.max_steps < 0 or args.track_smoke):
        import wandb
        id_file = output / "wandb_run_id.txt"
        run_id = id_file.read_text().strip() if id_file.exists() else uuid.uuid4().hex[:8]
        id_file.write_text(run_id + "\n")
        run = wandb.init(entity=tracking["entity"], project=tracking["project"], id=run_id, resume="allow",
                         name=args.run_name or f"{tracking['run_name']}-{output.name[:16]}",
                         group=tracking.get("group"), tags=tracking.get("tags", []), dir=str(output),
                         config={k: v for k, v in manifest.items() if k != "argv"} | {"output_dir": str(output)})
        manifest["wandb"] = {"entity": run.entity, "project": run.project, "id": run.id, "url": run.url}
        (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"W&B run: {run.url}", flush=True)
    else:
        report_to = "none"

    has_eval = bool(held_pairs)
    training_args = TrainingArguments(
        output_dir=str(output), seed=t["seed"], data_seed=t["seed"], num_train_epochs=t["num_train_epochs"],
        max_steps=args.max_steps, per_device_train_batch_size=t["per_device_train_batch_size"],
        per_device_eval_batch_size=t["per_device_eval_batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation_steps"], learning_rate=t["learning_rate"],
        lr_scheduler_type=t["lr_scheduler_type"], warmup_steps=t["warmup_ratio"], weight_decay=t["weight_decay"],
        max_grad_norm=t["max_grad_norm"], optim=t["optim"], bf16=gpu, logging_steps=t["logging_steps"],
        logging_first_step=True, eval_strategy="steps" if has_eval else "no", eval_steps=t["eval_steps"],
        eval_on_start=has_eval, save_strategy="steps", save_steps=t["save_steps"],
        save_total_limit=t["save_total_limit"], remove_unused_columns=False, prediction_loss_only=True,
        dataloader_num_workers=2, report_to=report_to, gradient_checkpointing=False)
    trainer = make_trainer_class(dpo["beta"], dpo["nll_weight"], {p["pair_index"]: p["pair_type"] for p in pairs})(
        model=model, args=training_args, train_dataset=[encoded[p["pair_index"]] for p in train_pairs],
        eval_dataset=[encoded[p["pair_index"]] for p in held_pairs] if has_eval else None,
        data_collator=PairCollator(pad_id, reference))
    trainer.model_accepts_loss_kwargs = False  # Trainer divides the mean pair loss by the accumulation steps
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=True if args.resume else None)
    final_eval = trainer.evaluate() if has_eval else None

    final = output / "final_adapter"
    trainer.model.save_pretrained(final)
    tokenizer.save_pretrained(final)
    manifest.update({
        "final_eval": final_eval, "global_steps": trainer.state.global_step,
        "peak_gpu_memory_allocated_gib": torch.cuda.max_memory_allocated() / 2**30 if gpu else None,
        "elapsed_seconds": time.time() - started, "log_history": trainer.state.log_history,
    })
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("final_eval", "global_steps", "peak_gpu_memory_allocated_gib",
                                               "elapsed_seconds")}, indent=2))
    if report_to == "wandb":
        import wandb
        wandb.finish()


if __name__ == "__main__":
    main()

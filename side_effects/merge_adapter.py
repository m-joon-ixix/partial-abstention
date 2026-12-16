"""Merge an SFT LoRA adapter into its base model and save the result as a plain checkpoint.

The DPO adapters (training/dpo_lora.py) were trained on base + SFT LoRA merged in bfloat16, so
lm-eval/vLLM needs that merged model as `pretrained`, with the DPO adapter as `lora_local_path`
(vLLM applies one LoRA, not a stack). This does the same merge as training and inference.run:
bfloat16 weights, training.adapters.load_adapter (refuses adapters that do not fully load), then
merge_and_unload. Only the weights come from save_pretrained: every other file (config, tokenizer,
chat template, Gemma's processor config) is the base snapshot's own, byte for byte, so the merged
folder differs from the base model in weight values only.

Run from a checkout of the repo (for training.adapters), offline, with the base weights cached:
    python merge_adapter.py --model-id Qwen/Qwen3-8B --revision SHA --loader causal \
        --adapter ADAPTER_DIR --out OUT_DIR
Refuses an existing OUT_DIR. Writes OUT_DIR/merge_manifest.json.
"""

import argparse
import hashlib
import json
import platform
import shutil
import time
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--loader", choices=["causal", "multimodal"], required=True)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} exists; refusing to overwrite")
    config = json.loads((args.adapter / "adapter_config.json").read_text())
    if config.get("base_model_name_or_path") != args.model_id:
        parser.error(f"{args.adapter} was trained on {config.get('base_model_name_or_path')}, not {args.model_id}")

    import peft
    import torch
    import transformers
    from training.adapters import load_adapter, model_class

    start = time.time()
    spec = {"model_id": args.model_id, "revision": args.revision, "loader": args.loader}
    device = "cuda" if torch.cuda.is_available() else "cpu"  # GPU, as in DPO training's merge
    model = model_class(spec).from_pretrained(args.model_id, revision=args.revision, dtype=torch.bfloat16,
                                              device_map=device)
    model = load_adapter(model, args.adapter, merge=True).eval()
    tmp = args.out.with_name(args.out.name + ".partial")
    model.save_pretrained(tmp, max_shard_size="5GB")
    # Every non-weight file comes from the pinned base snapshot, byte for byte, replacing what
    # save_pretrained wrote: a newer transformers re-serializes config.json and tokenizer.json in its
    # own format (moved fields, a rewritten pre_tokenizer), which other readers such as vLLM may
    # interpret differently. The merge changes weight values only, not the architecture or tokenizer.
    from huggingface_hub import snapshot_download
    snapshot = Path(snapshot_download(args.model_id, revision=args.revision, local_files_only=True))
    weights = lambda name: name.endswith(".safetensors") or name == "model.safetensors.index.json"
    for f in list(tmp.iterdir()):
        if not weights(f.name):
            f.unlink()
    copied = []
    for f in sorted(snapshot.iterdir()):
        if f.is_file() and not weights(f.name) and not f.name.startswith("."):
            shutil.copyfile(f, tmp / f.name)
            copied.append(f.name)
    manifest = {
        "base_model": {"model_id": args.model_id, "revision": args.revision, "loader": args.loader},
        "merged_adapter": {"dir": str(args.adapter.resolve()),
                           "adapter_sha256": sha256(args.adapter / "adapter_model.safetensors"),
                           "adapter_config_sha256": sha256(args.adapter / "adapter_config.json")},
        "non_weight_files": {"source": "base snapshot, byte for byte", "files": copied},
        "merged_dtype": "bfloat16", "merge_device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "peft": peft.__version__},
        "elapsed_seconds": round(time.time() - start),
    }
    (tmp / "merge_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.rename(args.out)
    print(f"Merged {args.adapter} into {args.model_id}@{args.revision[:8]} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
# Download the pinned train/val splits, the SFT adapter and the base model (CPU job).
# Uses the SFT environment in $SFT_ROOT (built by jobs/nexus/sft/setup.sbatch). The gated SFT
# reference files are optional extras for checks.
#   sbatch --output="$SFT_ROOT/logs/dpo-prepare-%j.log" jobs/nexus/dpo/prepare.sbatch [CONFIG]
#SBATCH --job-name=dpo-prepare
#SBATCH --account=nexus
#SBATCH --partition=tron
#SBATCH --qos=default
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:30:00
set -euo pipefail
source "$SFT_ROOT/source/jobs/nexus/sft/env.sh"
cd "${SFT_SOURCE:-$SFT_ROOT/source}"  # SFT_SOURCE: a second checkout, e.g. for the Gemma 4 12B DPO run
config="${1:-configs/dpo_sample_qwen3_8b.json}"
"$SFT_PY" - "$config" <<'PY'
import hashlib, json, os, shutil, sys
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download
config = json.load(open(sys.argv[1]))
data, adapter, model = config["data"], config["adapter"], config["model"]
for split, spec in data["splits"].items():
    target = Path(os.path.expandvars(spec["path"]))
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(hf_hub_download(data["dataset"], spec["file"], repo_type="dataset",
                                    revision=data["revision"]), target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if digest != spec["sha256"]:
        sys.exit(f"{target}: sha256 {digest} != pinned {spec['sha256']}")
    print(f"{split}: {sum(1 for l in target.open() if l.strip())} rows, sha256 ok, at {target}")
    sft = Path(os.path.expandvars(spec["sft_reference"]))
    print(f"  SFT reference {sft}: {'present' if sft.is_file() else 'MISSING (prompt check and memorization stats skipped)'}")
adapter_dir = Path(os.path.expandvars(adapter["dir"]))
snapshot_download(adapter["repo"], revision=adapter["revision"], local_dir=adapter_dir,
                  ignore_patterns=["checkpoint-*/*"])
print(f"adapter {adapter['repo']}@{adapter['revision'][:7]} at {adapter_dir}")
# Downloads the base model if missing (~16 GiB; a no-op when already cached).
path = snapshot_download(model["model_id"], revision=model["revision"], max_workers=4,
                         allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"])
size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs)
print(f"base {model['model_id']}@{model['revision'][:7]}: {size / 2**30:.1f} GiB at {path}")
# Sampling renders prompts with the base tokenizer's chat template; SFT training did too, so a
# template saved with the adapter must be the same one.
saved = adapter_dir / "chat_template.jinja"
if saved.is_file():
    from transformers import AutoTokenizer
    base_template = AutoTokenizer.from_pretrained(model["model_id"], revision=model["revision"]).chat_template
    if saved.read_text() != base_template:
        sys.exit(f"{saved} differs from the base tokenizer's chat template")
    print("adapter chat template = base chat template")
PY

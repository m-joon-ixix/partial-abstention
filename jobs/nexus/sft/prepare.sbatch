#!/usr/bin/env bash
# Download the pinned SFT data and the pinned base model in a CPU job (needs `hf auth login`
# with access to the gated dataset; run it once after setup.sbatch).
#   sbatch --output="$SFT_ROOT/logs/prepare-%j.log" jobs/nexus/sft/prepare.sbatch [CONFIG]
#SBATCH --job-name=sft-prepare
#SBATCH --account=cbcb
#SBATCH --partition=cbcb
#SBATCH --qos=default
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
set -euo pipefail
source "$SFT_ROOT/source/jobs/nexus/sft/env.sh"
cd "$SFT_ROOT/source"
config="${1:-configs/sft_lora_qwen3_8b.json}"
mkdir -p "$SFT_DATA"
"$SFT_PY" - "$config" <<'PY'
import hashlib, json, os, shutil, sys
from huggingface_hub import hf_hub_download, snapshot_download
config = json.load(open(sys.argv[1]))
data, model = config["data"], config["model"]
out = os.environ["SFT_DATA"]
for name in ("sft", "sft_val"):
    path = hf_hub_download(data["dataset"], f"data/{name}.jsonl", repo_type="dataset", revision=data["revision"])
    shutil.copyfile(path, f"{out}/{name}.jsonl")
    rows = sum(1 for line in open(f"{out}/{name}.jsonl") if line.strip())
    digest = hashlib.sha256(open(f"{out}/{name}.jsonl", "rb").read()).hexdigest()
    print(f"{name}: {rows} rows, sha256 {digest}")
path = snapshot_download(model["model_id"], revision=model["revision"], max_workers=4,
                         allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"])
size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs)
print(f"model {model['model_id']}@{model['revision'][:7]}: {size / 2**30:.1f} GiB at {path}")
PY
echo "Prepared: data in $SFT_DATA, model in $HF_HUB_CACHE"

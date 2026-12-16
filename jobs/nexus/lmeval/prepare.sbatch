#!/usr/bin/env bash
# Fetch the final-push weights (STAGE fetch, CPU only) and build the merged SFT models that the DPO
# adapters sit on (STAGE merge, one A6000: the default QoS caps CPU jobs at 32G RAM, too little for
# Gemma, and DPO training also merged on the GPU).
#   f=$(sbatch --parsable --output="$SFT_ROOT/logs/lmeval-fetch-%j.log" jobs/nexus/lmeval/prepare.sbatch fetch)
#   sbatch --dependency=afterok:$f --gres=gpu:rtxa6000:1 --output="$SFT_ROOT/logs/lmeval-merge-%j.log" \
#     jobs/nexus/lmeval/prepare.sbatch merge
# 1. Gemma 4 12B base at the pinned revision into the HF cache ($SFT_ROOT/hf).
# 2. Adapters at pinned revisions into $SFT_ROOT/adapters/<name> (Gemma SFT without its
#    checkpoint-876/ training state).
# 3. Merged base + SFT (bfloat16, as in DPO training) into $SFT_ROOT/merged/{qwen3-8b-sft,gemma4-12b-sft},
#    with merge_adapter.py run from the main-branch checkout $SFT_ROOT/source-main (training.adapters).
# Steps already done are skipped, so rerunning resumes.
#SBATCH --job-name=lmeval-prepare
#SBATCH --account=nexus
#SBATCH --partition=tron
#SBATCH --qos=default
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
set -euo pipefail
source "$SFT_ROOT/source/jobs/nexus/sft/env.sh"
export USE_HUB_KERNELS=NO
py="$SFT_ROOT/lmeval-venv/bin/python"
stage="${1:?STAGE (fetch|merge)}"
echo "job $SLURM_JOB_ID on $(hostname) | stage $stage | $(nproc) cpus"

GEMMA=google/gemma-4-12B-it; GEMMA_REV=707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7
QWEN=Qwen/Qwen3-8B; QWEN_REV=b968826d9c46dd6066d109eabc6255188de91218

if [[ "$stage" == fetch ]]; then
"$py" - "$SFT_ROOT/adapters" <<'EOF'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download
root = Path(sys.argv[1])
snapshot_download("google/gemma-4-12B-it", revision="707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7")
org = "llm-partial-abstention-723"
for name, rev in [("gemma-4-12b-it-lora-sft", "a9d2cd142e2ce6aa5cea1b07b4ff5b3dc46cdaee"),
                  ("gemma-4-12b-it-dpo-iter1-lora", "85b87f48b370d10866230e031d215fe387ee9be7"),
                  ("qwen3-8b-partial-abstention-dpo-iter1t-lora", "f1b173ec7a04c4ac9642f46cdfa1b4f647401242")]:
    snapshot_download(f"{org}/{name}", revision=rev, local_dir=root / name, ignore_patterns=["checkpoint-*/*"])
    print("fetched", name, rev[:8], flush=True)
EOF
sha256sum "$SFT_ROOT"/adapters/*/adapter_model.safetensors
echo done; exit 0
fi
[[ "$stage" == merge ]] || { echo "STAGE must be fetch or merge" >&2; exit 2; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$SFT_ROOT/merged"
cd "$SFT_ROOT/source-main"; export PYTHONPATH="$SFT_ROOT/source-main"  # for training.adapters
merge() {  # OUT MODEL REV LOADER ADAPTER
  if [[ -d "$SFT_ROOT/merged/$1" ]]; then echo "skip $1 (exists)"; return; fi
  rm -rf "$SFT_ROOT/merged/$1.partial"
  "$SFT_ROOT/venv/bin/python" -u "$SFT_ROOT/lmeval/merge_adapter.py" --model-id "$2" --revision "$3" \
    --loader "$4" --adapter "$5" --out "$SFT_ROOT/merged/$1"
}
merge qwen3-8b-sft "$QWEN" "$QWEN_REV" causal "$SFT_ROOT/adapters/qwen3-8b-partial-abstention-lora"
merge gemma4-12b-sft "$GEMMA" "$GEMMA_REV" multimodal "$SFT_ROOT/adapters/gemma-4-12b-it-lora-sft"
du -sh "$SFT_ROOT"/merged/*
echo done

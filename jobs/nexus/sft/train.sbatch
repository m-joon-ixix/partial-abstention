#!/usr/bin/env bash
# LoRA SFT on one GPU. Defaults: Tron A5000 (24 GB) under the nexus account, so CBCB's own
# GPUs stay free for lab research. Override on the command line, e.g. --gres=gpu:rtxa6000:1.
#
#   # ~20-step smoke test (no W&B, 64 val rows):
#   sbatch --time=00:45:00 --output="$SFT_ROOT/logs/train-%j.log" jobs/nexus/sft/train.sbatch \
#     configs/sft_lora_qwen3_8b.json "$SFT_ROOT/runs/smoke" --max-steps 20 --limit-val 64
#   # Full run:
#   sbatch --output="$SFT_ROOT/logs/train-%j.log" jobs/nexus/sft/train.sbatch \
#     configs/sft_lora_qwen3_8b.json "$SFT_ROOT/runs/$(date +%Y%m%d-%H%M%S)"   # W&B name: qwen3-8b-lora-r16-seed0-<that timestamp>
#   # Continue an interrupted run: same command with its existing folder plus --resume.
#SBATCH --job-name=sft-train
#SBATCH --account=nexus
#SBATCH --partition=tron
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
set -euo pipefail
source "$SFT_ROOT/source/jobs/nexus/sft/env.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1  # model and data were downloaded by prepare.sbatch
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # less fragmentation; same results
cd "$SFT_ROOT/source"
config="${1:?Usage: train.sbatch CONFIG OUTPUT_DIR [extra training.sft_lora args]}"
output="${2:?Usage: train.sbatch CONFIG OUTPUT_DIR [extra training.sft_lora args]}"
shift 2
echo "job $SLURM_JOB_ID on $(hostname) | git $(git rev-parse --short HEAD) $(git rev-parse --abbrev-ref HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
exec "$SFT_PY" -u -m training.sft_lora --config "$config" --output-dir "$output" "$@"

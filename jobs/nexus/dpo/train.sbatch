#!/usr/bin/env bash
# DPO with a fresh LoRA on the merged SFT model, one A5000 (training/dpo_lora.py).
# Needs: base model and SFT adapter from jobs/nexus/dpo/prepare.sbatch; a pairs file from
# training.dpo_pairs build, copied to $SFT_ROOT/dpo/pairs/.
#
#   # Smoke test on the pilot pairs: 10 steps, no W&B.
#   sbatch --time=01:00:00 --output="$SFT_ROOT/logs/dpo-train-%j.log" jobs/nexus/dpo/train.sbatch \
#     configs/dpo_lora_qwen3_8b.json "$SFT_ROOT/dpo/pairs/qwen3-8b-pilot-train.jsonl" \
#     "$SFT_ROOT/dpo/runs/smoke" --max-steps 10
#   # Full run:
#   sbatch --output="$SFT_ROOT/logs/dpo-train-%j.log" jobs/nexus/dpo/train.sbatch \
#     configs/dpo_lora_qwen3_8b.json "$SFT_ROOT/dpo/pairs/PAIRS.jsonl" "$SFT_ROOT/dpo/runs/$(date +%Y%m%d-%H%M%S)"
#   # Continue an interrupted run: same command with its existing folder plus --resume.
#SBATCH --job-name=dpo-train
#SBATCH --account=nexus
#SBATCH --partition=tron
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
set -euo pipefail
source "$SFT_ROOT/source/jobs/nexus/sft/env.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "${SFT_SOURCE:-$SFT_ROOT/source}"  # SFT_SOURCE: a second checkout, e.g. for the Gemma 4 12B DPO run
usage="Usage: train.sbatch CONFIG PAIRS OUTPUT_DIR [extra training.dpo_lora args]"
config="${1:?$usage}"
pairs="${2:?$usage}"
output="${3:?$usage}"
shift 3
echo "job $SLURM_JOB_ID on $(hostname) | git $(git rev-parse --short HEAD) $(git rev-parse --abbrev-ref HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
exec "$SFT_PY" -u -m training.dpo_lora --config "$config" --pairs "$pairs" --output-dir "$output" "$@"

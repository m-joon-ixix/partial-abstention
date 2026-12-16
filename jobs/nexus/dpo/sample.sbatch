#!/usr/bin/env bash
# Sample K responses per prompt from the SFT adapter; one array task per shard.
#   # Pilot (two GPUs at once): 500 weighted train prompts, plus 250 val prompts for comparison.
#   sbatch --array=0 --output="$SFT_ROOT/logs/dpo-sample-%A_%a.log" jobs/nexus/dpo/sample.sbatch \
#     configs/dpo_sample_qwen3_8b.json "$SFT_ROOT/dpo/samples/qwen3-8b-pilot-train" --split train --pilot
#   sbatch --array=0 --output="$SFT_ROOT/logs/dpo-sample-%A_%a.log" jobs/nexus/dpo/sample.sbatch \
#     configs/dpo_sample_qwen3_8b.json "$SFT_ROOT/dpo/samples/qwen3-8b-pilot-val" --split val --pilot
#   # Full train split on four GPUs (the Nexus per-user limit). Val is never sampled in full:
#   sbatch --array=0-3%4 --output="$SFT_ROOT/logs/dpo-sample-%A_%a.log" jobs/nexus/dpo/sample.sbatch \
#     configs/dpo_sample_qwen3_8b.json "$SFT_ROOT/dpo/samples/qwen3-8b-full" --split train --num-shards 4
# Resubmitting the same command resumes each shard where it stopped.
#SBATCH --job-name=dpo-sample
#SBATCH --account=nexus
#SBATCH --partition=tron
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
set -euo pipefail
source "$SFT_ROOT/source/jobs/nexus/sft/env.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "${SFT_SOURCE:-$SFT_ROOT/source}"  # SFT_SOURCE: a second checkout, e.g. for the Gemma 4 12B DPO run
config="${1:?Usage: sample.sbatch CONFIG OUTPUT_DIR [training.dpo_sample run args]}"
output="${2:?Usage: sample.sbatch CONFIG OUTPUT_DIR [training.dpo_sample run args]}"
shift 2
echo "job $SLURM_JOB_ID task ${SLURM_ARRAY_TASK_ID:-0} on $(hostname) | git $(git rev-parse --short HEAD) $(git rev-parse --abbrev-ref HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
exec "$SFT_PY" -u -m training.dpo_sample run --config "$config" --output-dir "$output" \
  --shard-index "${SLURM_ARRAY_TASK_ID:-0}" "$@"

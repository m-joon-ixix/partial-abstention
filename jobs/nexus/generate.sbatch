#!/usr/bin/env bash
#SBATCH --job-name=pa-generate
#SBATCH --account=nexus
#SBATCH --partition=tron
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
set -euo pipefail
source "$PARTIAL_ABSTENTION_ROOT/source/jobs/nexus/env.sh"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
cd "$PARTIAL_ABSTENTION_ROOT/source"
index="${SLURM_ARRAY_TASK_ID:-0}"
task_file="${1:?Usage: generate.sbatch TASKS.json}"
exec "$PARTIAL_ABSTENTION_ROOT/runtime/inference/bin/python" -u -m inference.submit --execute "$task_file" --index "$index"

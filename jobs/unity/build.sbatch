#!/bin/bash
#SBATCH --job-name=part-abs-build
#SBATCH --partition=cpu
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00

set -euo pipefail
: "${PART_ABS_ROOT:?Set PART_ABS_ROOT to the project directory under /work}"
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the repository root}"
export HF_HOME="$PART_ABS_ROOT/cache/huggingface"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export ARROW_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
"$PART_ABS_ROOT/envs/part-abs/bin/python" -m data_prep.build \
    --source-dir "$PART_ABS_ROOT/data/squad_v2" \
    --output-dir "$PART_ABS_ROOT/data/partial_abstention_v0" \
    --seed 42

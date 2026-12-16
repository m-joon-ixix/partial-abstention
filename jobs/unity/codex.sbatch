#!/bin/bash
#SBATCH --job-name=part-abs-codex
#SBATCH --partition=cpu
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00

set -euo pipefail
: "${PART_ABS_ROOT:?Set PART_ABS_ROOT to the project directory under /work}"
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the repository root}"
"$PART_ABS_ROOT/envs/part-abs/bin/python" -m inference.codex "$@"

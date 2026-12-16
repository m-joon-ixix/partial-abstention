#!/bin/bash
#SBATCH --job-name=part-abs-slack-progress
#SBATCH --partition=workflow
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=256M
#SBATCH --time=00:02:00
#SBATCH --requeue

set -euo pipefail
: "${PART_ABS_ROOT:?Set PART_ABS_ROOT to the project directory under /work}"
: "${PART_ABS_REPORT_SLOT:?Submit through utils.refinement_progress --schedule-only}"
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
"$PART_ABS_ROOT/envs/part-abs/bin/python" -m utils.refinement_progress \
    --output-dir "$PART_ABS_ROOT/data/partial_abstention_terra_full" \
    --slot "$PART_ABS_REPORT_SLOT"

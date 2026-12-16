#!/bin/bash
#SBATCH --job-name=part-abs-terra-100
#SBATCH --partition=cpu
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:30:00

set -euo pipefail
: "${PART_ABS_ROOT:?Set PART_ABS_ROOT to the project directory under /work}"
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the repository root}"
"$PART_ABS_ROOT/envs/part-abs/bin/python" -m data_prep.refine \
    --source "$PART_ABS_ROOT/data/partial_abstention_v0/train.jsonl" \
    --exclude-pilot "$PART_ABS_ROOT/data/refinement_pilot_10/sample.json" \
    --output-dir "$PART_ABS_ROOT/data/partial_abstention_terra_100" \
    --count 100 --seed 20261028 --timeout 180 "$@"

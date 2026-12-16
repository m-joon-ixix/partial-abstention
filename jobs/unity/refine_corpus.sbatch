#!/bin/bash
#SBATCH --job-name=part-abs-terra-corpus
#SBATCH --partition=cpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=04:00:00
#SBATCH --requeue

set -euo pipefail
: "${PART_ABS_ROOT:?Set PART_ABS_ROOT to the project directory under /work}"
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
PART_ABS_PYTHON="$PART_ABS_ROOT/envs/part-abs/bin/python"
PART_ABS_OUTPUT="$PART_ABS_ROOT/data/partial_abstention_terra_full"

# The Python lock and serial continuation avoid concurrent OAuth refreshes.
set +e
"$PART_ABS_PYTHON" -m data_prep.refine_corpus \
    --source-dir "$PART_ABS_ROOT/data/partial_abstention_v0" \
    --output-dir "$PART_ABS_OUTPUT" \
    --reuse-dir "$PART_ABS_ROOT/data/partial_abstention_terra_100" \
    --reuse-dir "$PART_ABS_ROOT/data/partial_abstention_terra_20_usage_20261029" \
    --reuse-dir "$PART_ABS_ROOT/data/refinement_pilot_10" \
    --max-seconds 13500 --timeout 180 --notify-errors --evaluation-after-train-shard 3 "$@"
PART_ABS_STATUS=$?
set -e

if [[ "$PART_ABS_STATUS" -eq 75 ]]; then
    PART_ABS_RESUME_DELAY=$("$PART_ABS_PYTHON" - "$PART_ABS_OUTPUT/run_manifest.json" <<'PY'
import json, math, sys, time
stamp = json.load(open(sys.argv[1]))["resume_at"]
print(max(1, math.ceil(stamp - time.time())))
PY
)
    # Release the allocation while waiting, then resume the same journal.
    sbatch --parsable --dependency="afterany:${SLURM_JOB_ID:?}" \
        --begin="now+${PART_ABS_RESUME_DELAY}seconds" \
        --output="$PART_ABS_ROOT/logs/refine-corpus-%j.out" \
        jobs/unity/refine_corpus.sbatch "$@"
    echo "Checkpoint saved; continuation submitted with a ${PART_ABS_RESUME_DELAY}s delay"
    exit 0
fi
exit "$PART_ABS_STATUS"

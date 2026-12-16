#!/usr/bin/env bash
# Run the iterative DPO driver (training/dpo_iterate.py) on Nexus. CPU only: it submits the GPU jobs
# (sampling, Gemma judging, training, val generation) and waits for them, so a dropped ssh
# connection on the Mac never stalls them. Terra steps are handed to the Mac helper
# (`python -m training.dpo_iterate --terra-helper --remote-root $SFT_ROOT`, run on the Mac).
#   cd $SFT_ROOT/source && sbatch --output=outputs/dpo/iterative/driver.log --open-mode=append \
#     jobs/nexus/dpo/iterate.sbatch --sft-val-terra outputs/dpo/eval/qwen3-8b-sft-val1000 \
#     --iter1-job JOB --iter1-run RUN --iter1-pairs outputs/dpo/pairs/iter1-3000.jsonl [more args]
# State is in outputs/dpo/iterative/state.json; resubmitting resumes. Stop it with scancel or by
# touching outputs/dpo/iterative/STOP.
# Gemma 4 12B SFT model, from its own checkout (iteration 1 included; no Terra):
#   cd $SFT_ROOT/source-gemma && SFT_SOURCE=$PWD sbatch --output=outputs/dpo-gemma4-12b/iterative/driver.log \
#     --open-mode=append jobs/nexus/dpo/iterate.sbatch --policy gemma4-12b --no-terra [more args]
# (Slurm does not create the log folder: mkdir -p outputs/dpo-gemma4-12b/iterative first.)
#SBATCH --job-name=dpo-iterate
#SBATCH --account=nexus
#SBATCH --partition=tron
#SBATCH --qos=default
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=3-00:00:00
set -euo pipefail
export SFT_ROOT="${SFT_ROOT:-/fs/nexus-scratch/$USER/sft}"
cd "${SFT_SOURCE:-$SFT_ROOT/source}"  # SFT_SOURCE: a second checkout, e.g. for the Gemma 4 12B DPO run
echo "dpo-iterate job ${SLURM_JOB_ID:-local} on $(hostname) at $(date '+%F %T')"
exec "$SFT_ROOT/venv/bin/python" -u -m training.dpo_iterate --on-cluster --remote-root "$SFT_ROOT" "$@"

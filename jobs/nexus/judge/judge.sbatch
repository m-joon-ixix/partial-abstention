#!/usr/bin/env bash
# Judge staged v3 batches with an open-weight model (evaluation/open_judge_v3.py, the v3 rubric).
# The proxy judge is Gemma 4 31B in bf16 on one H200 (scavenger, requeued if preempted):
#   JUDGE_HF_HUB_CACHE=/fs/clip-scratch/$USER/hf-hub sbatch --account=scavenger --partition=scavenger \
#     --qos=scavenger --gres=gpu:h200-sxm:1 --requeue --output="$SFT_ROOT/logs/open-judge-%j.log" \
#     jobs/nexus/judge/judge.sbatch INPUT_DIR --model google/gemma-4-31B-it \
#     --revision 842da3794eaa0b77d5f08bae87a17459d91ff475 --output OUT_DIR [open_judge_v3 args]
# The #SBATCH defaults below (2 RTX A6000s) suit a model that needs two GPUs; pass --tensor-parallel 2.
# Weights come from the cache filled by jobs/nexus/judge/setup.sbatch (offline here).
#SBATCH --job-name=open-judge
#SBATCH --account=nexus
#SBATCH --partition=tron
#SBATCH --qos=medium
#SBATCH --gres=gpu:rtxa6000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
set -euo pipefail
source "$SFT_ROOT/source/jobs/nexus/sft/env.sh"
# Large judges can live elsewhere (scratch quota), e.g. JUDGE_HF_HUB_CACHE=/fs/clip-scratch/$USER/hf-hub
export HF_HUB_CACHE="${JUDGE_HF_HUB_CACHE:-$HF_HUB_CACHE}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_CACHE_ROOT="$SFT_ROOT/cache/vllm/${SLURM_JOB_ID:-local}"
cd "${SFT_SOURCE:-$SFT_ROOT/source}"  # SFT_SOURCE: a second checkout, e.g. for the Gemma 4 12B DPO run
echo "job $SLURM_JOB_ID on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
exec "$SFT_ROOT/vllm-venv/bin/python" -u -m "${JUDGE_MODULE:-evaluation.open_judge_v3}" "$@"

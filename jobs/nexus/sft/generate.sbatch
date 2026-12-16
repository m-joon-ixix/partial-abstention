#!/usr/bin/env bash
# Answer questions with the team runner (inference/run.py) on one GPU, optionally with a LoRA
# adapter. Same runner, prompt, sampling settings and seed as the base-Qwen test answers.
#
#   sbatch --output="$SFT_ROOT/logs/generate-%j.log" jobs/nexus/sft/generate.sbatch \
#     DATA.jsonl OUTPUT.jsonl [--adapter RUN/final_adapter] [--prompt FILE] [--limit N]
# A DPO adapter (training/dpo_lora.py) also needs the SFT adapter it was trained on, merged first:
#     DATA.jsonl OUTPUT.jsonl --merge-adapter "$SFT_ROOT/adapters/qwen3-8b-partial-abstention-lora" \
#       --adapter "$SFT_ROOT/dpo/runs/RUN/final_adapter"
# GEN_MODEL=gemma4-12b (exported before sbatch) answers with Gemma 4 12B; it needs --gres=gpu:rtxa6000:1.
# Rerunning the same command resumes; outputs go next to OUTPUT (.jsonl + .manifest.json).
#SBATCH --job-name=sft-generate
#SBATCH --account=nexus
#SBATCH --partition=tron
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
set -euo pipefail
source "$SFT_ROOT/source/jobs/nexus/sft/env.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "${SFT_SOURCE:-$SFT_ROOT/source}"  # SFT_SOURCE: a second checkout, e.g. for the Gemma 4 12B DPO run
data="${1:?Usage: generate.sbatch DATA OUTPUT [inference.run args]}"
output="${2:?Usage: generate.sbatch DATA OUTPUT [inference.run args]}"
shift 2
echo "job $SLURM_JOB_ID on $(hostname) | git $(git rev-parse --short HEAD) $(git rev-parse --abbrev-ref HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
exec "$SFT_PY" -u -m inference.run --model "${GEN_MODEL:-qwen3-8b}" --seed 0 \
  --prompt prompts/evaluation/naive_prompt.txt --data "$data" --output "$output" "$@"

#!/usr/bin/env bash
# Checks for the merged SFT models used under the DPO adapters (side_effects/check_merged.py).
#   weights (CPU only):  sbatch --output="$SFT_ROOT/logs/lmeval-check-%j.log" jobs/nexus/lmeval/check.sbatch weights
#   engine-qwen (A5000): sbatch --gres=gpu:rtxa5000:1 ... check.sbatch engine-qwen
#   engine-gemma (A6000): sbatch --gres=gpu:rtxa6000:1 ... check.sbatch engine-gemma
# engine-* writes $SFT_ROOT/lmeval/out/check/<model>-dpo-transformers.jsonl: transformers answers to
# the first 20 IFEval prompts, for `check_merged.py compare` against the vLLM run's samples.
#SBATCH --job-name=lmeval-check
#SBATCH --account=nexus
#SBATCH --partition=tron
#SBATCH --qos=default
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
set -euo pipefail
source "$SFT_ROOT/source/jobs/nexus/sft/env.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 USE_HUB_KERNELS=NO
export PYTHONPATH="$SFT_ROOT/source-main"  # training.adapters, as in the test runs
py="$SFT_ROOT/venv/bin/python"; check="$SFT_ROOT/lmeval/check_merged.py"
A="$SFT_ROOT/adapters"; H="$SFT_ROOT/hf/hub"
QWEN=Qwen/Qwen3-8B; QWEN_REV=b968826d9c46dd6066d109eabc6255188de91218
GEMMA=google/gemma-4-12B-it; GEMMA_REV=707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7
stage="${1:?STAGE (weights|engine-qwen|engine-gemma)}"
echo "job $SLURM_JOB_ID on $(hostname) | stage $stage"
case "$stage" in
  weights)
    status=0
    "$py" -u "$check" weights "$SFT_ROOT/merged/qwen3-8b-sft" "$H/models--Qwen--Qwen3-8B/snapshots/$QWEN_REV" \
      "$A/qwen3-8b-partial-abstention-lora" || status=1
    "$py" -u "$check" weights "$SFT_ROOT/merged/gemma4-12b-sft" "$H/models--google--gemma-4-12B-it/snapshots/$GEMMA_REV" \
      "$A/gemma-4-12b-it-lora-sft" || status=1
    exit $status ;;
  engine-qwen)
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    "$py" -u "$check" engine "$SFT_ROOT/lmeval/out/check/qwen3-8b-dpo-transformers.jsonl" --model-id "$QWEN" \
      --revision "$QWEN_REV" --loader causal --merge-adapter "$A/qwen3-8b-partial-abstention-lora" \
      --adapter "$A/qwen3-8b-partial-abstention-dpo-iter1t-lora" ;;
  engine-gemma)
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    "$py" -u "$check" engine "$SFT_ROOT/lmeval/out/check/gemma4-12b-dpo-transformers.jsonl" --model-id "$GEMMA" \
      --revision "$GEMMA_REV" --loader multimodal --merge-adapter "$A/gemma-4-12b-it-lora-sft" \
      --adapter "$A/gemma-4-12b-it-dpo-iter1-lora" ;;
  *) echo "unknown stage $stage" >&2; exit 2 ;;
esac
echo done

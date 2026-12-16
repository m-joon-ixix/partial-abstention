#!/usr/bin/env bash
# One lm-eval run of a model (base, or with a LoRA adapter) on one engine, one GPU (A5000 by default).
# Chat template on, thinking off (as in our test runs), greedy decoding as set by each task.
#   sbatch --output="$SFT_ROOT/logs/lmeval-%j.log" jobs/nexus/lmeval/run.sbatch \
#     ENGINE(hf|vllm) TASKS OUTPUT_DIR [ADAPTER_DIR|none] [extra lm_eval args, e.g. --limit 200]
# MAX_GEN_TOKS (exported before sbatch, default 1024) overrides every task's answer length cap;
# use 1280 for ifeval (its own setting). Custom tasks come from $SFT_ROOT/lmeval/tasks.
# MODEL / MODEL_REV (exported before sbatch) pick the model; default Qwen3-8B at its pinned revision.
# A local merged checkpoint (merge_adapter.py) takes MODEL=<dir> MODEL_REV=none, and then the
# adapter is a DPO adapter trained on that merged model. Gemma 4 12B: MODEL=google/gemma-4-12B-it
# MODEL_REV=707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7, and sbatch --gres=gpu:rtxa6000:1.
#SBATCH --job-name=lmeval
#SBATCH --account=nexus
#SBATCH --partition=tron
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
set -euo pipefail
source "$SFT_ROOT/source/jobs/nexus/sft/env.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
# Transformers >=5.2x swaps in custom CUDA kernels downloaded from the Hub by default; keep plain PyTorch
# layers (as in our earlier runs, and no third-party code at run time).
export USE_HUB_KERNELS=NO
export NLTK_DATA="$SFT_ROOT/nltk_data"  # punkt for IFEval, fetched by setup.sbatch
export VLLM_CACHE_ROOT="$SFT_ROOT/cache/vllm/${SLURM_JOB_ID:-local}"
engine="${1:?ENGINE}"; tasks="${2:?TASKS}"; out="${3:?OUTPUT_DIR}"; adapter="${4:-none}"
shift $(( $# < 4 ? $# : 4 ))
model="${MODEL:-Qwen/Qwen3-8B}"; rev="${MODEL_REV:-b968826d9c46dd6066d109eabc6255188de91218}"
args="pretrained=$model,dtype=bfloat16,enable_thinking=False"
[[ "$rev" == none ]] || args+=",revision=$rev"
case "$engine" in
  hf)   [[ "$adapter" == none ]] || args+=",peft=$adapter"; batch=16 ;;
  vllm) [[ "$adapter" == none ]] || args+=",lora_local_path=$adapter"
        [[ "$rev" == none ]] || args+=",tokenizer_revision=$rev"  # else it asks for "main", absent offline
        args+=",max_model_len=4096,gpu_memory_utilization=0.85"; batch=auto ;;
  *) echo "ENGINE must be hf or vllm" >&2; exit 2 ;;
esac
echo "job $SLURM_JOB_ID on $(hostname) | model $model@$rev | engine $engine | tasks $tasks | adapter $adapter | extra: $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
mkdir -p "$out"
start=$(date +%s)
"$SFT_ROOT/lmeval-venv/bin/lm_eval" --model "$engine" --model_args "$args" --tasks "$tasks" \
  --batch_size "$batch" --apply_chat_template --gen_kwargs max_gen_toks="${MAX_GEN_TOKS:-1024}" --seed 1234 \
  --include_path "$SFT_ROOT/lmeval/tasks" \
  --log_samples --output_path "$out" "$@"
echo "elapsed_seconds $(( $(date +%s) - start ))"

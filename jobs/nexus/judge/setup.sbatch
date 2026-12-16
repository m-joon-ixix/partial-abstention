#!/usr/bin/env bash
# Build the vLLM environment for open-weight judges and download pinned model weights (CPU job).
#   sbatch --output="$SFT_ROOT/logs/judge-setup-%j.log" jobs/nexus/judge/setup.sbatch \
#     google/gemma-4-26B-A4B-it@REVISION [MODEL@REVISION ...]
# The environment is separate from $SFT_ROOT/venv (which pins torch 2.7.1 for training).
#SBATCH --job-name=judge-setup
#SBATCH --account=nexus
#SBATCH --partition=tron
#SBATCH --qos=default
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
set -euo pipefail
source "$SFT_ROOT/source/jobs/nexus/sft/env.sh"
# Large judges can live elsewhere (scratch quota), e.g. JUDGE_HF_HUB_CACHE=/fs/clip-scratch/$USER/hf-hub
export HF_HUB_CACHE="${JUDGE_HF_HUB_CACHE:-$HF_HUB_CACHE}"
VLLM_VENV="$SFT_ROOT/vllm-venv"
mkdir -p "$UV_CACHE_DIR" "$HF_HUB_CACHE" "$SFT_ROOT/logs"
exec 9>"$SFT_ROOT/judge-setup.lock"
flock -n 9 || { echo "Another judge setup is running." >&2; exit 1; }
uv="$SFT_ROOT/bootstrap/bin/uv"
if [[ ! -x "$VLLM_VENV/bin/python" ]]; then
  "$uv" venv --python 3.12 "$VLLM_VENV"
  "$uv" pip install --python "$VLLM_VENV/bin/python" vllm 'huggingface_hub[hf_xet]'
  "$uv" pip freeze --python "$VLLM_VENV/bin/python" > "$VLLM_VENV/requirements-resolved.txt"
fi
"$VLLM_VENV/bin/python" -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)"
for spec in "$@"; do
  model="${spec%@*}" revision="${spec#*@}"
  echo "downloading $model @ $revision"
  "$VLLM_VENV/bin/hf" download "$model" --revision "$revision" > /dev/null
  du -sh "$HF_HUB_CACHE/models--${model//\//--}"
done
echo "Judge environment ready: $VLLM_VENV"

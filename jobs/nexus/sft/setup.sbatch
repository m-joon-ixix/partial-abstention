#!/usr/bin/env bash
# Build the training environment in a CPU job (installs are too heavy for the login node).
#   sbatch --output="$SFT_ROOT/logs/setup-%j.log" jobs/nexus/sft/setup.sbatch
#SBATCH --job-name=sft-setup
#SBATCH --account=cbcb
#SBATCH --partition=cbcb
#SBATCH --qos=default
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
set -euo pipefail
source "$SFT_ROOT/source/jobs/nexus/sft/env.sh"
mkdir -p "$UV_CACHE_DIR" "$HF_HUB_CACHE" "$SFT_ROOT/logs"
exec 9>"$SFT_ROOT/setup.lock"
flock -n 9 || { echo "Another setup is running." >&2; exit 1; }
if [[ ! -x "$SFT_ROOT/bootstrap/bin/uv" ]]; then
  /usr/bin/python3 -m venv "$SFT_ROOT/bootstrap"
  "$SFT_ROOT/bootstrap/bin/pip" install -q 'uv>=0.9,<1'
fi
uv="$SFT_ROOT/bootstrap/bin/uv"
"$uv" python install 3.12
[[ -x "$SFT_PY" ]] || "$uv" venv --python 3.12 "$SFT_ROOT/venv"
# Versions match the Gemma run: torch 2.7.1+cu126, transformers 5.21.0, peft 0.22.0, datasets 5.2.0.
"$uv" pip install --python "$SFT_PY" torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
"$uv" pip install --python "$SFT_PY" -r "$SFT_ROOT/source/jobs/nexus/sft/requirements.txt"
"$uv" pip check --python "$SFT_PY"
"$SFT_PY" -c "import torch, transformers, peft, datasets, accelerate, wandb; print('ok', torch.__version__, transformers.__version__, peft.__version__, datasets.__version__, accelerate.__version__, wandb.__version__)"
"$uv" pip freeze --python "$SFT_PY" > "$SFT_ROOT/venv/requirements-resolved.txt"
echo "Environment ready: $SFT_ROOT/venv"

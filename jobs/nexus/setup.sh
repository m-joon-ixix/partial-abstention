#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
: "${SLURM_JOB_ID:?Submit setup.sbatch; do not install the runtime on a login node}"
mkdir -p "$PARTIAL_ABSTENTION_ROOT/runtime" "$UV_CACHE_DIR" "$HF_HUB_CACHE"
exec 9>"$PARTIAL_ABSTENTION_ROOT/runtime/setup.lock"
flock -n 9 || { echo 'Another setup is running.' >&2; exit 1; }
cd "$PARTIAL_ABSTENTION_ROOT/source"
if [[ ! -x "$PARTIAL_ABSTENTION_ROOT/runtime/bootstrap/bin/uv" ]]; then
    /usr/bin/python3 -m venv "$PARTIAL_ABSTENTION_ROOT/runtime/bootstrap"
    "$PARTIAL_ABSTENTION_ROOT/runtime/bootstrap/bin/pip" install 'uv>=0.9,<1'
fi
uv="$PARTIAL_ABSTENTION_ROOT/runtime/bootstrap/bin/uv"
"$uv" python install 3.12
if [[ ! -x "$PARTIAL_ABSTENTION_ROOT/runtime/inference/bin/python" ]]; then
    "$uv" venv --python 3.12 "$PARTIAL_ABSTENTION_ROOT/runtime/inference"
fi
py="$PARTIAL_ABSTENTION_ROOT/runtime/inference/bin/python"
"$uv" pip install --python "$py" torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
"$uv" pip install --python "$py" -r requirements.txt
"$uv" pip check --python "$py"
"$py" - <<'PY'
import transformers
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
for model_type in ('qwen3', 'llama', 'gemma4', 'gemma4_unified'):
    assert model_type in CONFIG_MAPPING, model_type
assert hasattr(transformers, 'AutoModelForMultimodalLM')
print('All four model architectures supported:', transformers.__version__)
PY
"$uv" pip freeze --python "$py" > "$PARTIAL_ABSTENTION_ROOT/runtime/requirements-resolved.txt"
echo "Runtime ready: $PARTIAL_ABSTENTION_ROOT/runtime/inference"

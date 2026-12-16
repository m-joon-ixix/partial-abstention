#!/usr/bin/env bash
# Build $SFT_ROOT/lmeval-venv for the side-effect benchmarks (CPU job). One environment holds both
# engines (lm-eval's `hf` = plain transformers, and `vllm`), so they share torch/transformers.
# The SFT environment ($SFT_ROOT/venv) is not touched. Also caches the benchmark datasets so the GPU
# jobs can run offline.
#   sbatch --output="$SFT_ROOT/logs/lmeval-setup-%j.log" jobs/nexus/lmeval/setup.sbatch
#SBATCH --job-name=lmeval-setup
#SBATCH --account=cbcb
#SBATCH --partition=cbcb
#SBATCH --qos=default
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
set -euo pipefail
source "$SFT_ROOT/source/jobs/nexus/sft/env.sh"
VENV="$SFT_ROOT/lmeval-venv"
uv="$SFT_ROOT/bootstrap/bin/uv"
[[ -x "$VENV/bin/python" ]] || "$uv" venv --python 3.12 "$VENV"
"$uv" pip install --python "$VENV/bin/python" 'lm-eval[hf,vllm,ifeval]==0.4.13' 'vllm==0.35.0' peft
"$uv" pip check --python "$VENV/bin/python"
"$uv" pip freeze --python "$VENV/bin/python" > "$VENV/requirements-resolved.txt"
"$VENV/bin/python" -c "import lm_eval, vllm, torch, transformers, peft; print('ok lm_eval', lm_eval.__version__, 'vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)"
# Cache every task's data (public, no token) by loading the tasks themselves, including the custom
# side-effect tasks in $SFT_ROOT/lmeval/tasks (copied from side_effects/tasks).
"$VENV/bin/python" - <<PY
from lm_eval.tasks import TaskManager, get_task_dict
tasks = ["gsm8k_cot_zeroshot", "ifeval", "sidefx_triviaqa", "sidefx_nq_open"]
for name, task in get_task_dict(tasks, TaskManager(include_path="$SFT_ROOT/lmeval/tasks")).items():
    print(name, len(list(task.eval_docs)) if hasattr(task, "eval_docs") else "group")
PY
# IFEval's checker needs NLTK's punkt sentence splitter; fetch it now (GPU jobs are offline).
"$VENV/bin/python" -c "import nltk; [nltk.download(p, download_dir='$SFT_ROOT/nltk_data', quiet=True) for p in ('punkt', 'punkt_tab')]"
echo "lm-eval environment ready: $VENV"

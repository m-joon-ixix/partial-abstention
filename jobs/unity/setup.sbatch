#!/bin/bash
#SBATCH --job-name=part-abs-setup
#SBATCH --partition=cpu
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00

set -euo pipefail

# Submit from the repository root. Set this to your own persistent /work directory.
: "${PART_ABS_ROOT:?Set PART_ABS_ROOT to the project directory under /work}"
cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch from the repository root}"
export CONDA_ENVS_PATH="$PART_ABS_ROOT/envs"
export CONDA_PKGS_DIRS="$PART_ABS_ROOT/cache/conda"
export PIP_CACHE_DIR="$PART_ABS_ROOT/cache/pip"
export HF_HOME="$PART_ABS_ROOT/cache/huggingface"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export ARROW_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
mkdir -p "$CONDA_ENVS_PATH" "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$HF_HOME"

CONDA_BIN="${CONDA_EXE:-$(command -v conda)}"
PART_ABS_ENV="$CONDA_ENVS_PATH/part-abs"
if [[ ! -x "$PART_ABS_ENV/bin/python" ]]; then
    "$CONDA_BIN" create --yes --override-channels --channel conda-forge \
        --prefix "$PART_ABS_ENV" python=3.15.2 pip
fi
"$PART_ABS_ENV/bin/python" -c \
    'import sys; assert sys.version_info[:3] == (3, 15, 2), sys.version; print(sys.version)'
# Keep large numerical packages on wheels; small packages such as PyYAML may
# need a source build shortly after a new Python release.
"$PART_ABS_ENV/bin/python" -m pip install \
    --only-binary=numpy,pandas,pyarrow --prefer-binary -r requirements-data.txt
"$PART_ABS_ENV/bin/python" -m pip check
"$PART_ABS_ENV/bin/python" -m data_prep.download \
    --output-dir "$PART_ABS_ROOT/data/squad_v2"

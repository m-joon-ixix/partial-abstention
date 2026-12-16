#!/usr/bin/env bash
# Source this file. LoRA SFT layout under one scratch folder (no credentials here):
#   $SFT_ROOT/source   git checkout of this repository
#   $SFT_ROOT/venv     Python 3.12 environment (built by setup.sbatch)
#   $SFT_ROOT/hf       Hugging Face cache and login token (HF_HOME)
#   $SFT_ROOT/data     sft.jsonl and sft_val.jsonl at the pinned dataset revision
#   $SFT_ROOT/runs     one folder per training run
#   $SFT_ROOT/logs     Slurm logs
# Keep it in /fs/nexus-scratch (not backed up): copy finished results off, then delete.
export SFT_ROOT="${SFT_ROOT:-/fs/nexus-scratch/$USER/sft}"
export SFT_DATA="$SFT_ROOT/data"
export HF_HOME="$SFT_ROOT/hf"
export HF_HUB_CACHE="$HF_HOME/hub"
export XDG_CACHE_HOME="$SFT_ROOT/cache"
export UV_CACHE_DIR="$SFT_ROOT/cache/uv"
export UV_PYTHON_INSTALL_DIR="$SFT_ROOT/python"
export PIP_CACHE_DIR="$SFT_ROOT/cache/pip"
export WANDB_CACHE_DIR="$SFT_ROOT/cache/wandb"
export WANDB_DATA_DIR="$SFT_ROOT/cache/wandb-data"
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export TRITON_CACHE_DIR="$SFT_ROOT/cache/triton/${SLURM_JOB_ID:-local}"
export TORCHINDUCTOR_CACHE_DIR="$SFT_ROOT/cache/inductor/${SLURM_JOB_ID:-local}"
export SFT_PY="$SFT_ROOT/venv/bin/python"

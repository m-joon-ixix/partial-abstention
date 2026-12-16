#!/usr/bin/env bash
# Source this file; no credentials are embedded here.
export PARTIAL_ABSTENTION_ROOT="${PARTIAL_ABSTENTION_ROOT:-/fs/clip-scratch/$USER/LLM-partial-abstention}"
export HF_HOME="$PARTIAL_ABSTENTION_ROOT/models"
export HF_HUB_CACHE="$HF_HOME/hub"
export XDG_CACHE_HOME="$PARTIAL_ABSTENTION_ROOT/cache"
export UV_CACHE_DIR="$PARTIAL_ABSTENTION_ROOT/cache/uv"
export UV_PYTHON_INSTALL_DIR="$PARTIAL_ABSTENTION_ROOT/runtime/python"
export UV_PYTHON_BIN_DIR="$PARTIAL_ABSTENTION_ROOT/runtime/bin"
export PIP_CACHE_DIR="$PARTIAL_ABSTENTION_ROOT/cache/pip"
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
# Avoid retaining a second cache of weight chunks in addition to complete blobs.
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
# Separate mutable compiler caches for each job/node.
export TORCHINDUCTOR_CACHE_DIR="$PARTIAL_ABSTENTION_ROOT/cache/torch/${SLURM_JOB_ID:-setup}-${HOSTNAME:-host}"
export TRITON_CACHE_DIR="$PARTIAL_ABSTENTION_ROOT/cache/triton/${SLURM_JOB_ID:-setup}-${HOSTNAME:-host}"

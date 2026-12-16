#!/usr/bin/env bash
#SBATCH --job-name=pa-download
#SBATCH --account=nexus
#SBATCH --partition=tron
#SBATCH --qos=default
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
set -euo pipefail
source "$PARTIAL_ABSTENTION_ROOT/source/jobs/nexus/env.sh"
cd "$PARTIAL_ABSTENTION_ROOT/source"
exec "$PARTIAL_ABSTENTION_ROOT/runtime/inference/bin/python" -u -m inference.prepare "$@"

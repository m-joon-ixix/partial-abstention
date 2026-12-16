#!/usr/bin/env bash
#SBATCH --job-name=pa-setup
#SBATCH --account=nexus
#SBATCH --partition=tron
#SBATCH --qos=default
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
set -euo pipefail
exec bash "$PARTIAL_ABSTENTION_ROOT/source/jobs/nexus/setup.sh"

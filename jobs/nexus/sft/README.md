# Nexus environment for SFT/DPO generation, DPO training and Gemma judging

Everything lives under one scratch folder, `$SFT_ROOT` (default `/fs/nexus-scratch/$USER/sft`);
see `env.sh` for the layout. Heavy steps (installs, downloads, training, generation) run as
Slurm jobs, never on the login node.

```bash
# 0. Once: code and log folder (Slurm does not create the --output folder).
export SFT_ROOT=/fs/nexus-scratch/$USER/sft
mkdir -p "$SFT_ROOT/logs"
git clone <repo> "$SFT_ROOT/source"     # then check out the DPO branch
cd "$SFT_ROOT/source"

# 1. Environment (CPU job, ~30-60 min). The vLLM environment for the Gemma judge is separate:
sbatch --output="$SFT_ROOT/logs/setup-%j.log" jobs/nexus/sft/setup.sbatch
sbatch --output="$SFT_ROOT/logs/judge-setup-%j.log" jobs/nexus/judge/setup.sbatch

# 2. Logins, typed by you on the login node (tokens are stored in $SFT_ROOT/hf and ~/.netrc).
source jobs/nexus/sft/env.sh
"$SFT_ROOT/venv/bin/hf" auth login       # needs access to the gated post-train dataset
"$SFT_ROOT/venv/bin/wandb" login

# 3. Pinned train/val splits, the SFT adapter and the base model (CPU job).
sbatch --output="$SFT_ROOT/logs/dpo-prepare-%j.log" jobs/nexus/dpo/prepare.sbatch
```

Then, with usage at the top of each script:

| Step | Script |
|---|---|
| Sample K answers per train question from the SFT (or merged DPO) policy | `jobs/nexus/dpo/sample.sbatch` |
| Label staged judge batches with Gemma 4 31B (v3 rubric) | `jobs/nexus/judge/judge.sbatch` |
| Train DPO (fresh LoRA on the merged policy) | `jobs/nexus/dpo/train.sbatch` |
| Val/test answers from the SFT or DPO model | `jobs/nexus/sft/generate.sbatch` |
| Run all DPO iterations (CPU job that submits the steps above; Terra steps go to the Mac helper `training.dpo_iterate --terra-helper`) | `jobs/nexus/dpo/iterate.sbatch` |

Check jobs with `squeue -u $USER`; logs are in `$SFT_ROOT/logs`. SFT training itself uses
`jobs/nexus/sft/prepare.sbatch` (pinned SFT data and base model) and `jobs/nexus/sft/train.sbatch`.

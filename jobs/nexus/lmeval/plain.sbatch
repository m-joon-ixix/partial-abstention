#!/usr/bin/env bash
# Plain chat prompts to Gemma 4 12B base, SFT (merged, as in its test run) and DPO (SFT merged + DPO),
# loaded the team's way, greedy and sampled (Gemma's recommended settings). One A6000.
#   sbatch --gres=gpu:rtxa6000:1 --output="$SFT_ROOT/logs/lmeval-plain-%j.log" jobs/nexus/lmeval/plain.sbatch
#SBATCH --job-name=lmeval-plain
#SBATCH --account=nexus
#SBATCH --partition=tron
#SBATCH --qos=default
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
set -euo pipefail
source "$SFT_ROOT/source/jobs/nexus/sft/env.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO
export PYTHONPATH="$SFT_ROOT/source-main"
py="$SFT_ROOT/venv/bin/python"; A="$SFT_ROOT/adapters"
out="$SFT_ROOT/lmeval/out/check/gemma-plain-prompts.jsonl"
common=(--model-id google/gemma-4-12B-it --revision 707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7 --loader multimodal
        --control "$SFT_ROOT/data/sft_val.jsonl" --sample 1.0,0.95,64)
echo "job $SLURM_JOB_ID on $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
rm -f "$out"
"$py" -u "$SFT_ROOT/lmeval/plain_prompts.py" "$out" --name gemma-base "${common[@]}"
"$py" -u "$SFT_ROOT/lmeval/plain_prompts.py" "$out" --name gemma-sft "${common[@]}" --merge-adapter "$A/gemma-4-12b-it-lora-sft"
"$py" -u "$SFT_ROOT/lmeval/plain_prompts.py" "$out" --name gemma-dpo "${common[@]}" \
  --merge-adapter "$A/gemma-4-12b-it-lora-sft" --adapter "$A/gemma-4-12b-it-dpo-iter1-lora"
echo done

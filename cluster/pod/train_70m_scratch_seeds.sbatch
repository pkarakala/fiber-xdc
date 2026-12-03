#!/bin/bash
# Pythia-70M trained from scratch (train_lm.py), seeds 1 to 5, every link case.
# Seed 0 was run on a Mac; these add the seeds the from-scratch table needs.
# One array task per seed, one V100 each. Nothing to download: the 70M config
# and tokenizer are already in the offline cache, and the weights are random.
# Submit from the repo root:  sbatch cluster/pod/train_70m_scratch_seeds.sbatch
# A task that is cut off can be resubmitted: finished link cases are skipped.
#SBATCH --job-name=xdc-70m-scratch
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --array=1-5
#SBATCH --exclude=node122,node103,node104
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
mkdir -p logs
source cluster/pod/common.sh
SEED="$SLURM_ARRAY_TASK_ID"

python experiments/train_lm.py --model EleutherAI/pythia-70m --seed "$SEED" --device cuda \
    --out "results/pod/lm_needs_70m_seed${SEED}.json"

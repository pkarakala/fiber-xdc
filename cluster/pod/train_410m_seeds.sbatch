#!/bin/bash
# More seeds for Pythia-410M, same settings as the two Kaggle seeds (0 and 1).
# One array task per seed, one V100 each, all five link designs per seed.
# About 2.3 h per link design on a Kaggle GPU, so roughly 12 h per seed.
# Submit from the repo root:  sbatch cluster/pod/train_410m_seeds.sbatch
# A task that is cut off can be resubmitted: finished link designs are skipped.
#SBATCH --job-name=xdc-410m
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --array=2-7%4
#SBATCH --exclude=node122,node103,node104
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
mkdir -p logs
source cluster/pod/common.sh
SEED="$SLURM_ARRAY_TASK_ID"

python experiments/train_hf.py --model EleutherAI/pythia-410m --rounds 30 --seed "$SEED" \
    --device cuda --state-dir "$STATE_DIR" \
    --out "results/pod/hf_results_410m_seed${SEED}.json"

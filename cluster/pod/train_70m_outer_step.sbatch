#!/bin/bash
# Control for the "fewer bits train better" result on from-scratch Pythia-70M.
# With the default outer step of 0.7, the 1-bit and 2-bit links end below the
# ideal link in every seed. The 1-bit code shrinks each update by about 0.64, so
# this reruns the ideal and K-bit links with the outer step scaled by 0.64
# (0.7 x 0.64 = 0.448), seeds 1 to 5, to compare with results/pod/lm_needs_70m_seed*.json.
# If the gain is a step-size effect, the ideal link here should match the old
# 1-bit result, and the K-bit links should no longer beat it.
# Submit from the repo root:  sbatch cluster/pod/train_70m_outer_step.sbatch
#SBATCH --job-name=xdc-70m-step
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --array=1-5
#SBATCH --exclude=node122,node103,node104
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
mkdir -p logs
source cluster/pod/common.sh
SEED="$SLURM_ARRAY_TASK_ID"

python experiments/train_lm.py --model EleutherAI/pythia-70m --seed "$SEED" --device cuda \
    --outer-lr 0.448 --only "ideal,1-bit,2-bit,4-bit" \
    --out "results/pod/lm_outer064_70m_seed${SEED}.json"

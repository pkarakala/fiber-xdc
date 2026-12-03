#!/bin/bash
# More seeds for the outer-step control on from-scratch Pythia-70M.
# Seeds 1 to 5 exist at both outer steps (lm_needs_70m_seed*.json at 0.7 and
# lm_outer064_70m_seed*.json at 0.448). This adds seeds 6 to 10 at both steps,
# ideal and K-bit links only, so every comparison stays paired within a seed
# and on the same hardware.
# The 0.7 runs go to lm_outer100_70m_seed*.json, a name the paper's table script
# does not read, because they hold four link cases, not the full set.
# Submit from the repo root:  sbatch cluster/pod/train_70m_outer_step_more.sbatch
#SBATCH --job-name=xdc-70m-step2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --array=6-10
#SBATCH --exclude=node122,node103,node104
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
mkdir -p logs
source cluster/pod/common.sh
SEED="$SLURM_ARRAY_TASK_ID"
CASES="ideal,1-bit,2-bit,4-bit"

python experiments/train_lm.py --model EleutherAI/pythia-70m --seed "$SEED" --device cuda \
    --outer-lr 0.448 --only "$CASES" \
    --out "results/pod/lm_outer064_70m_seed${SEED}.json"

python experiments/train_lm.py --model EleutherAI/pythia-70m --seed "$SEED" --device cuda \
    --outer-lr 0.7 --only "$CASES" \
    --out "results/pod/lm_outer100_70m_seed${SEED}.json"

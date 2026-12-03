#!/bin/bash
# Pythia-1B, the top rung of the ladder. One array task per seed.
# Memory: the script keeps about 9 full copies of the weights in RAM (4 GB each
# at 1B parameters), hence --mem=96G. On the GPU, fp32 weights, gradients and
# AdamW state need about 16 GB before activations, so this needs a 32 GB V100.
# Check the memory line printed by test_gpu.sbatch before submitting.
# Submit from the repo root:  sbatch cluster/pod/train_1b.sbatch
#SBATCH --job-name=xdc-1b
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=48:00:00
#SBATCH --array=0-1
#SBATCH --exclude=node122,node103,node104
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
mkdir -p logs
source cluster/pod/common.sh
SEED="$SLURM_ARRAY_TASK_ID"

python experiments/train_hf.py --model EleutherAI/pythia-1b --rounds 30 --seed "$SEED" \
    --device cuda --state-dir "$STATE_DIR" \
    --out "results/pod/hf_results_1b_seed${SEED}.json"

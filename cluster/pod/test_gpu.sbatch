#!/bin/bash
# Smoke test, about 5 minutes: is the GPU visible, how much memory does it have,
# and does a tiny Pythia-70M run go through the simulated link end to end?
# Submit from the repo root:  sbatch cluster/pod/test_gpu.sbatch
#SBATCH --job-name=xdc-test
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --exclude=node122,node103,node104
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
mkdir -p logs
source cluster/pod/common.sh

python -c "import torch; print('cuda available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), 'GB')"

python experiments/train_hf.py --model EleutherAI/pythia-70m --rounds 2 --only fp32,mx8 \
    --device cuda --state-dir "$STATE_DIR" --out results/pod/smoke_test.json
echo "SMOKE TEST PASSED"

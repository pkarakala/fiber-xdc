#!/bin/bash
# One-time setup on the Pod login node. Installs a private conda in $HOME (no admin
# rights needed) and a PyTorch build that matches the V100s.
set -euo pipefail

CONDA_DIR="$HOME/miniforge3"
ENV_NAME="xdc"

if [ ! -x "$CONDA_DIR/bin/conda" ]; then
    curl -fsSL -o /tmp/miniforge_$USER.sh \
        https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    bash /tmp/miniforge_$USER.sh -b -p "$CONDA_DIR"
    rm /tmp/miniforge_$USER.sh
fi

source "$CONDA_DIR/etc/profile.d/conda.sh"
if ! conda env list | grep -q "^$ENV_NAME "; then
    conda create -y -n "$ENV_NAME" python=3.11
fi
conda activate "$ENV_NAME"

# CUDA 11.8 wheels carry their own CUDA libraries and work with older NVIDIA
# drivers, which is the safe choice on a cluster of this age.
pip install --upgrade pip
pip install "torch>=2.4,<2.8" --index-url https://download.pytorch.org/whl/cu118
pip install "numpy>=2.0" "matplotlib>=3.8" "transformers>=4.45" "datasets>=3.0"

python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"
echo "Environment '$ENV_NAME' is ready."

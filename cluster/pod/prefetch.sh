#!/bin/bash
# Run on the login node. Downloads the models and the dataset once, so that jobs
# on compute nodes (which may have no internet) can run offline.
# Usage: bash cluster/pod/prefetch.sh [model ...]
set -euo pipefail
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate xdc
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"

MODELS=("$@")
if [ ${#MODELS[@]} -eq 0 ]; then
    MODELS=(EleutherAI/pythia-70m EleutherAI/pythia-410m EleutherAI/pythia-1b)
fi

python - "${MODELS[@]}" <<'PY'
import sys
from datasets import load_dataset
from huggingface_hub import snapshot_download
load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
for m in sys.argv[1:]:
    print("fetching", m, flush=True)
    snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.txt"])
PY
du -sh "$HF_HOME"

# Sourced by every job script.
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate xdc
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
fi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs results/pod
STATE_DIR="${TMPDIR:-/tmp}/xdc_opt_${SLURM_JOB_ID:-manual}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$STATE_DIR"
trap 'rm -rf "$STATE_DIR"' EXIT
echo "host $(hostname)  job ${SLURM_JOB_ID:-none}  started $(date)"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv

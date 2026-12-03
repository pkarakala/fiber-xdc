# Running on the UCSB CSC Pod cluster

Scripts for the `gpu` partition of Pod (NVIDIA V100 nodes). Everything is submitted
from the repo root on the login node.

| File | What it does | Where it runs |
| --- | --- | --- |
| `setup_env.sh` | Private conda plus a PyTorch build for the V100s (one time) | login node |
| `prefetch.sh` | Downloads models and WikiText-2 so jobs can run offline (one time) | login node |
| `test_gpu.sbatch` | 5-minute smoke test: GPU visible, memory size, tiny 70M run | gpu partition |
| `train_410m_seeds.sbatch` | Pythia-410M seeds 2 to 7, four at a time | gpu partition |
| `train_1b.sbatch` | Pythia-1B seeds 0 and 1 | gpu partition |
| `train_70m_scratch_seeds.sbatch` | Pythia-70M from scratch (`train_lm.py`), seeds 1 to 5 | gpu partition |
| `train_70m_outer_step.sbatch` | Control: ideal and K-bit links with the outer step scaled by 0.64, seeds 1 to 5 | gpu partition |
| `train_70m_outer_step_more.sbatch` | The same control on seeds 6 to 10, at both outer steps | gpu partition |

Order: `bash cluster/pod/setup_env.sh`, `bash cluster/pod/prefetch.sh`,
`sbatch cluster/pod/test_gpu.sbatch`, read `logs/xdc-test-*.out`, then the real jobs.

Notes:

- Every job passes `--mem` and excludes node122, node103 and node104.
- V100s have no native bf16. This does not matter here: `experiments/train_hf.py` trains in
  fp32, and "bf16" in the results is the simulated wire format, computed in numpy.
- The 1B job needs a 32 GB card. The smoke test prints the card's memory.
- `--time` values are guesses; the CSC docs do not state the gpu partition's limit.
  `sinfo -p gpu -o "%P %l %D %G %m"` shows it.
- Compute nodes have no internet. Download any new model on the login node with
  `prefetch.sh` before submitting a job that uses it.
- More Pythia-1B seeds: `sbatch --array=2-7 cluster/pod/train_1b.sbatch`.
- Results land in `results/pod/`, one JSON per seed, and a cut-off job resumes
  where it stopped when resubmitted.
- CSC asks for an acknowledgement in any publication that used the cluster.

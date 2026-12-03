# A Link Budget for Learning

[![arXiv](https://img.shields.io/badge/arXiv-2611.39038-b31b1b.svg)](https://arxiv.org/abs/2611.39038)
[![tests](https://github.com/pkarakala/fiber-xdc/actions/workflows/tests.yml/badge.svg)](https://github.com/pkarakala/fiber-xdc/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Code and data for the paper **"A Link Budget for Learning: What Multi-Datacenter
Training Needs from Long-Haul Fiber"** (Pranav Reddy, 2026).
[arXiv:2611.39038](https://arxiv.org/abs/2611.39038) | [Paper (PDF)](paper/main.pdf)

Methods such as DiLoCo train one model across several datacenters, and every sync
sends a model-sized update over long-haul fiber. Optical links are built to deliver
error-free bits at five-nines availability. This repo measures what training
actually needs from the link, by training through a simulated coherent link, and
states the need in the units of a link budget.

![Link budget for learning](results/link_budget/fig_link_budget.png)

Main results, per 130 GBd wavelength over 1000 km of standard fiber:

| Transport | Billion update values / s |
| --- | --- |
| bf16, error-free, five-nines margin (today) | 52 |
| 5-bit, error-free, five-nines margin | 158 |
| 5-bit, margin matched to what training tolerates | 168 |
| Shannon limit at the fidelity training needs | 471 |

- On a small task trained to convergence, an update needs about 17 dB of fidelity
  (5 bits per value) and tolerates about 2 % downtime per site.
- Unequal error protection ("tiered lanes") loses to simply sending fewer bits.
- The scale bits must arrive exactly. A bit error rate of 1e-6 on them ends a run.
- Early training of a 70M-parameter language model tolerates a 1-bit code.

Everything is simulation. Limits and caveats are in the paper and in
[docs/results.md](docs/results.md).

## Quick start

Python 3.10 or newer. The library, the tests and the toy-task experiments need only
NumPy and Matplotlib.

```bash
git clone https://github.com/pkarakala/fiber-xdc && cd fiber-xdc
pip install numpy matplotlib pytest
python3 -m pytest -q tests            # 50 unit tests, about 15 s
python3 experiments/link_budget.py    # 3 s: rebuilds the table and figure above
```

For the language-model runs, install the rest (PyTorch, Transformers, Datasets):

```bash
pip install -r requirements.txt
python3 experiments/train_lm.py --quick   # smoke test, a few minutes on CPU
```

## Reproduce the paper

Run every command from the repo root. Results are written to `results/`, and the
committed copies there are the ones the paper uses.

| Paper item | Command | Output in `results/` | Time |
| --- | --- | --- | --- |
| Table 1, Fig. 4a: fidelity needed, toy task | `python3 experiments/noise_budget.py` | `noise_budget/toy.json` | 10 min, 4 cores |
| Fig. 2, Table 2, Fig. 4b: link budget | `python3 experiments/link_budget.py` | `link_budget/budget.json` | seconds |
| Table 3: Pythia-70M from scratch | `python3 experiments/train_lm.py` | `lm_needs.json` | 9 CPU-hours |
| Table 3: later stages of training | `python3 experiments/train_lm_stages.py --phase base`, then `--phase branch --stage 100` and `--stage 300` | `lm_stages.json` | overnight on CPU |
| Table 4, Fig. 4c: fine-tuning 160M, 410M, 1B | `python3 experiments/train_hf.py --model EleutherAI/pythia-410m --rounds 30 --seed 0 --device cuda`, then `python3 experiments/hf_seeds.py` | `hf_results_*.json`, `pod/`, `hf_410m/`, `hf_1b/` | 1 to 2 GPU-hours per link |
| Appendix: bursts against scattered errors | `python3 experiments/bursts.py` | `burst_results.json` | 7 min |
| Appendix: downtime and margin | `python3 experiments/weather.py` | `weather_results.json` | 8 min |
| Appendix: training length and drift | `python3 experiments/long_horizon.py` | `noise_budget/long_horizon.json` | 45 min |
| Appendix: mantissa-only coding | `python3 experiments/mantissa.py`, `python3 experiments/mantissa_lm.py` | `mantissa/` | minutes |
| Paper figures and tables from `results/` | `python3 paper/make_figures.py` | `paper/figures/`, `paper/tables/` | seconds |

The toy-task scripts and `train_lm.py` accept `--quick` for a smoke test. The training scripts skip
configurations that are already in the output file, so an interrupted run resumes.
The 410M and 1B runs used a Kaggle T4 and a Slurm cluster. The launchers are in
`cluster/`.

## Layout

| Path | Contents |
| --- | --- |
| `xdc/` | The library: span-by-span link model (`spans.py`, `optics.py`), link budget (`budget.py`, `limits.py`), update codes and error injection (`channels.py`, `transport.py`), time-varying link (`weather.py`), NumPy DiLoCo (`diloco.py`) |
| `experiments/` | One script per experiment in the table above |
| `results/` | JSON data and figures for every experiment |
| `paper/` | LaTeX source and compiled PDF |
| `cluster/` | Slurm job scripts and the Kaggle notebook |
| `docs/` | Extended results: [language models and appendix studies](docs/results.md), [toy-task studies](docs/toy_studies.md) |
| `tests/` | Unit tests for the library |

## Contributing

Questions, corrections and extensions are welcome. [CONTRIBUTING.md](CONTRIBUTING.md)
explains how to set up, where things are and what a pull request needs. If you work
with a coding agent, [AGENTS.md](AGENTS.md) is the file it reads.

## Citation

```bibtex
@misc{reddy2026linkbudget,
  title         = {A Link Budget for Learning: What Multi-Datacenter Training Needs from Long-Haul Fiber},
  author        = {Reddy, Pranav},
  year          = {2026},
  eprint        = {2611.39038},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2611.39038}
}
```

## License

MIT. See [LICENSE](LICENSE).

# AGENTS.md

Instructions for coding agents working in this repository. People should start with
[README.md](README.md) and [CONTRIBUTING.md](CONTRIBUTING.md); this file only holds
what an agent cannot infer from the code and would otherwise get wrong.

## What this repo is

Code and data behind a published paper (arXiv 2611.39038). The numbers in `results/`
and `paper/` are the scientific record. Most tasks here are about keeping the code
runnable and readable without changing that record.

## Setup and checks

Run everything from the repo root.

```bash
pip install numpy matplotlib pytest        # enough for the library, tests and toy-task scripts
python3 -m pytest -q tests                 # 50 tests, about 15 s; must pass before any commit
python3 experiments/link_budget.py         # 3 s end-to-end check
git status --short                         # must print nothing after link_budget.py
```

`link_budget.py` is deterministic and rewrites `results/link_budget/`. If `git status`
shows a change after running it, your edit changed a paper number. Stop and say so.

`torch`, `transformers` and `datasets` are only needed by `experiments/train_hf.py`,
`train_lm.py`, `train_lm_stages.py` and `mantissa_lm.py`. Do not import them in `xdc/` or `tests/`.

## Which check to run for a change

| You changed | Run |
| --- | --- |
| Anything in `xdc/` | the tests, then `link_budget.py` and `git status` |
| A toy-task script in `experiments/` | that script with `--quick` (writes `*_quick.*`, which is git-ignored), then `git status` to confirm no committed result changed |
| `train_lm.py` | `python3 experiments/train_lm.py --quick` (a few minutes on CPU, needs torch) |
| `paper/make_figures.py` or anything in `results/` | `python3 paper/make_figures.py`, then read the diff of the generated files |
| Docs only | nothing, but check that every path and command you mention exists |

## Rules

- **Never hand-edit results.** Files in `results/` are written by the scripts in
  `experiments/`. Do not edit, reformat, rename or delete them.
- **Never rerun a full experiment to "refresh" results.** Full runs take from 10 minutes
  to many GPU-hours and overwrite the committed data the paper cites. Use `--quick`.
  Run a full experiment only when the person asks for it.
  Some `--quick` runs still redraw a committed figure. If `git status` shows a file
  under `results/` changed, restore it with `git checkout -- results/`.
- **Generated paper files:** `paper/numbers.tex`, `paper/tables/lm_scratch.tex` and
  `paper/figures/fig_results.pdf` come from `python3 paper/make_figures.py`. Edit the
  script or the data source, not the output.
- **`paper/main.tex` and `paper/main.pdf` are the published paper.** Do not change the
  paper's text, numbers or claims unless the person asks for a paper revision.
- **Do not move or rename files under `results/`.** `paper/make_figures.py`,
  `experiments/link_budget.py` and the docs read them by path.
- **Dependency direction:** `xdc/` is the library and must not import from
  `experiments/`, `paper/` or `tests/`. `xdc/` depends on NumPy only.
- **Scripts are run as files, not modules:** `python3 experiments/<name>.py` from the
  root. Each script adds the repo root to `sys.path` itself. Keep that pattern in new
  scripts so no install step is needed.
- **Resumable runs:** the training scripts skip configurations already present in
  their output JSON. Keep that behaviour, and never delete an output file to force a rerun.
- **Parallel scripts set `OMP_NUM_THREADS=1` before importing NumPy.** Keep the line;
  without it the worker pool oversubscribes the CPU and runs many times slower.
- **Seeds are explicit.** New randomness takes a seed or a generator from
  `np.random.default_rng(seed)`. Do not use NumPy's global random state.
- **Cluster scripts** in `cluster/pod/` target one university Slurm cluster and cannot
  be tested here. Change them only when asked, and keep every `--mem` and `--exclude` flag.

## Adding things

- A new experiment: one script `experiments/<name>.py` with a docstring that gives the
  command, the runtime and the output path; a `--quick` flag; output under
  `results/<name>/`; one row in the README's "Reproduce the paper" table.
- A new library function: put it in the `xdc/` module that owns the concept (the
  README's Layout table says which) and add a unit test in `tests/` that runs in under a second.

## Writing style

Docs and comments use plain words and state limits next to claims (number of seeds,
simulation only). Report a result with its seed count. `paper/STYLE.md` has the rules
for paper text.

## Ask the person first

- Changing anything that alters a number in `results/` or `paper/`.
- Runs longer than about 10 minutes, or anything on a GPU or cluster.
- Adding a dependency.
- Deleting data files, branches or history.

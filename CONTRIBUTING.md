# Contributing

Thanks for looking. This is the code for one paper, kept small on purpose, and
fixes, questions and extensions are all welcome.

## Ways to help

- **Found a mistake** in the optics model, the code or the paper? Open an issue. A
  wrong assumption is the most useful thing you can report.
- **Could not reproduce a number?** Open an issue with the command you ran, your
  Python and NumPy versions, and the output.
- **Want to extend it?** Ideas the paper leaves open: more seeds at 1B parameters,
  codes below 1 bit per value, longer training runs, other fiber types or routes.
  Open an issue first for anything larger than a small fix, so we can agree on the
  shape before you spend time on it.

## Set up

```bash
git clone https://github.com/pkarakala/fiber-xdc && cd fiber-xdc
python3 -m venv .venv && source .venv/bin/activate
pip install numpy matplotlib pytest      # all you need for the library, tests and toy-task scripts
python3 -m pytest -q tests               # 50 tests, about 15 s
python3 experiments/link_budget.py       # 3 s; rebuilds the main figure
```

Add `pip install -r requirements.txt` only if you want the language-model runs
(PyTorch, Transformers, Datasets). Python 3.10 or newer.

## Find your way around

| If you want to | Look at |
| --- | --- |
| Understand the optical link model | `xdc/spans.py`, `xdc/optics.py` |
| See how a link budget becomes values per second | `xdc/budget.py`, `xdc/limits.py`, `experiments/link_budget.py` |
| See how updates are coded and corrupted | `xdc/channels.py`, `xdc/transport.py` |
| See the training loop | `xdc/diloco.py` (NumPy toy task), `experiments/train_lm.py` (Pythia-70M) |
| Read results in more depth than the paper | `docs/results.md`, `docs/toy_studies.md` |

## Make a change

1. Fork the repo and create a branch from `main`.
2. Make the change. Keep it small and focused on one thing.
3. Run `python3 -m pytest -q tests`. Add a test if you changed the library in `xdc/`.
4. Try a script you touched with `--quick`. It writes to `*_quick.*` files that git ignores.
5. Open a pull request that says what changed and how you checked it.

## Ground rules

- **Results are data, not text.** Files in `results/` are written by scripts and are
  what the paper cites. Do not edit them by hand. If your change alters a number,
  say so in the pull request and include the command that produced the new file.
- **Say how sure you are.** Give the number of seeds with any result, and state
  limits next to claims. Everything here is simulation.
- **Keep the library light.** `xdc/` uses NumPy only. PyTorch belongs in the
  training scripts under `experiments/`.
- **Plain code over clever code.** No required formatter. Match the file you are in:
  a docstring at the top of every script with the command to run it, short functions,
  comments that explain why.

## Working with a coding agent

[AGENTS.md](AGENTS.md) holds the instructions for coding agents (Claude Code, Codex,
Cursor and similar): which checks to run, what must not be edited, and when to ask.
It is written for agents; you do not need to read it to contribute by hand.

## License

By contributing you agree that your work is released under the [MIT license](LICENSE).

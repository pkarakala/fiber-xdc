# Report: A Link Budget for Learning

Concise version (4 pages plus references and a one-page appendix), laid out like the
DiLoCo papers: schematic first, short method, experiments as named ablations.

| File | What it is |
| --- | --- |
| `main.tex`, `refs.bib`, `main.bbl` | The report. Upload the folder to Overleaf (pdfLaTeX) or build locally. |
| `main.pdf` | Compiled copy. |
| `figures/diag_*.tex` | The three schematics, drawn in TikZ so they compile with the paper and can be edited in Overleaf. |
| `make_figures.py` | Writes `figures/fig_results.pdf`, `tables/lm_scratch.tex` and `numbers.tex` from `results/`. |

```bash
python3 paper/make_figures.py
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## From-scratch seeds

Table 3 holds six seeds in its first column: `results/lm_needs.json` (seed 0) and
`results/pod/lm_needs_70m_seed{1..5}.json`. `make_figures.py` picks up every seed file it
finds, writes the mean ± 95 % interval, marks rows that lack a seed with a dagger, and
updates the seed count in the text through `numbers.tex`. It also prints the two numbers
the "Language model from scratch" paragraph quotes by hand: the seed-to-seed standard
deviation of the ideal link and the gap of any block-scale run that survived. After adding
seeds, reread that paragraph and the abstract against the new table.

## Editing a diagram

Each schematic is a short TikZ file in `figures/`. Labels and numbers are plain text in
the file; the dB values in `diag_budget.tex` come from `results/link_budget/budget.json`.

## Where each number comes from

| In the report | Source |
| --- | --- |
| Fig. 2 (dB waterfall), Table 2, Fig. 4b | `results/link_budget/budget.json` |
| Table 1, Fig. 4a | `results/noise_budget/toy.json` |
| Replica drift, appendix | `results/noise_budget/long_horizon.json` |
| Bursts, appendix | `results/burst_results.json` |
| Downtime, appendix | `results/weather_results.json` |
| Table 3 | `results/lm_needs.json`, `results/pod/lm_needs_70m_seed*.json`, `results/lm_stages.json` |
| Mantissa paragraph | `results/mantissa/toy.json` |
| Table 4, Fig. 4c | `results/hf_results_160m.json`, `results/hf_410m/summary.json`, `results/pod/hf_results_1b_seed*.json` |

Table 3 uses the mean of the last 5 rounds in every column. The from-scratch section
of `docs/results.md` uses the last 3 rounds of seed 0, so a few entries differ by
0.1 to 0.3 points.

## Status

Published as [arXiv:2611.39038](https://arxiv.org/abs/2611.39038).

Open items for a later revision:

1. Check the Center for Scientific Computing's required acknowledgment wording.
2. Volume and page numbers of the older journal references (Masnick and Wolf 1967, Shannon
   1959, Amiri and Gündüz 2020) were written from memory and should be checked.

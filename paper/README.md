# Report: A Link Budget for Learning

Concise version (4 pages plus references and a one-page appendix), laid out like the
DiLoCo papers: schematic first, short method, experiments as named ablations.

| File | What it is |
| --- | --- |
| `main.tex`, `refs.bib`, `main.bbl` | The report. Upload the folder to Overleaf (pdfLaTeX) or build locally. |
| `main.pdf` | Compiled copy. |
| `diagrams.py` | Writes the three schematics twice: `diagrams/*.drawio` (editable in draw.io) and `figures/diag_*.pdf`. |
| `make_figures.py` | Writes `figures/fig_results.pdf`, `tables/lm_scratch.tex` and `numbers.tex` from `results/`. |

```bash
python3 paper/diagrams.py
python3 paper/make_figures.py
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Adding the extra from-scratch seeds

When `results/pod/lm_needs_70m_seed{1..5}.json` arrive, rerun `python3 paper/make_figures.py`.
The first column of Table 3 becomes mean ± 95 % interval over all seeds, its header shows the
seed count, and "one seed" in the text updates through `numbers.tex`. Then reread the
"Language model from scratch" paragraph and the abstract against the new numbers; the
prose is worded so that it should hold, but check it.

## Editing a diagram

Open `diagrams/<name>.drawio` in draw.io, edit, and export as PDF (crop to selection) over
`figures/<name>.pdf`. Or change the description in `diagrams.py` and rerun it, which
rewrites both files.

## Where each number comes from

| In the report | Source |
| --- | --- |
| Fig. 2 (dB walk), Table 2, Fig. 4b | `results/link_budget/budget.json` |
| Table 1, Fig. 4a | `results/noise_budget/toy.json` |
| Replica drift, appendix | `results/noise_budget/long_horizon.json` |
| Bursts, appendix | `results/burst_results.json` |
| Downtime, appendix | `results/weather_results.json` |
| Table 3 | `results/lm_needs.json`, `results/pod/lm_needs_70m_seed*.json`, `results/lm_stages.json` |
| Mantissa paragraph | `results/mantissa/toy.json` |
| Table 4, Fig. 4c | `results/hf_results_160m.json`, `results/hf_410m/summary.json`, `results/pod/hf_results_1b_seed*.json` |

Table 3 uses the mean of the last 5 rounds in every column. The repository README's
from-scratch section uses the last 3 rounds, so a few single-seed entries differ by
0.1 to 0.3 points.

## Open items

1. Acknowledgments and AI-assistance statement (red TODO in the PDF).
2. The repository link assumes the repo is public by submission.
3. Volume and page numbers of the older journal references (Masnick and Wolf 1967, Shannon
   1959, Amiri and Gündüz 2020) were written from memory; check before submission.

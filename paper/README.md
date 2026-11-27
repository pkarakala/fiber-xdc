# Report: A Link Budget for Learning

First full draft of the arXiv report. Status: **draft for review**, not yet polished.

| File | What it is |
| --- | --- |
| `main.tex`, `refs.bib` | The report. Upload this folder to Overleaf, or build locally (below). |
| `main.pdf` | Compiled draft (6 pages plus references). |
| `main.bbl` | Compiled bibliography; arXiv wants it in the upload. |
| `make_figures.py` | Draws `figures/*.pdf` from result files and prints the numbers quoted in the text. |
| `data/` | Copies of result files that were on unmerged branches or on the Mac when the draft was written. |

```bash
python3 paper/make_figures.py          # seconds, no training
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Where each number comes from

| In the report | Source |
| --- | --- |
| Table 1 (dB walk), Table 3, Fig. 1b | `results/link_budget/budget.json` (`studies/link_budget.py`) |
| Table 2, Fig. 1a | `results/noise_budget/toy.json` (`studies/noise_budget.py`) |
| Long-horizon drift | `results/noise_budget/long_horizon.json` (`studies/long_horizon.py`) |
| Bursts | `results/burst_results.json` (`exp_bursts.py`) |
| Downtime and margin | `results/weather_results.json` (`exp_weather.py`) |
| Fig. 2a, mantissa rows | `data/lm_needs_summary.json`, `data/mantissa_lm_update.json` (PR 10, `results/lm_needs/`, `results/mantissa/`) |
| Fig. 2b | `data/lm_stages.json` (branch `claude/project-thread-qtyzn5`, `train_lm_stages.py`; round-100 branches only) |
| Table 4, 160M | `results/hf_results_160m.json` |
| Table 4 and Fig. 1c, 410M | `data/hf_410m_summary.json` (PR 11, `results/hf_410m/summary.json`) |
| Table 4, 1B | `data/hf_results_1b_seed{0,1}.json` (Pod job, three of five link cases finished) |

## Open items (red TODOs in the PDF)

1. Author name, affiliation, email.
2. Pythia-1B: two link cases still running; fill the pending rows of Table 4.
3. Round-300 branches of the staged Pythia-70M run.
4. Code link: the repository is private.
5. Acknowledgments and AI-assistance statement.

## References

Titles, authors and venues of the arXiv-listed and recent references were checked online
on 27 Nov 2026. Volume and page numbers of the older journal references (Masnick and Wolf
1967, Shannon 1959, Goblick 1965, Gastpar et al. 2003, Amiri and Gündüz 2020, Ferrari et
al. 2020) were written from memory and should be checked against the publisher pages
before submission.

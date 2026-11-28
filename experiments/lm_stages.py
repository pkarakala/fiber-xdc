"""Does the link need tighten later in training? Read results/lm_stages.json and draw it.

    python3 experiments/train_lm_stages.py --phase base                 # hours on CPU
    python3 experiments/train_lm_stages.py --phase branch --stage 100
    python3 experiments/train_lm_stages.py --phase branch --stage 300
    python3 experiments/lm_stages.py                            # seconds

Writes results/lm_stages/fig_lm_stages.png and summary.json. The round-0 column
comes from results/lm_needs.json (the 50-round runs of train_lm.py).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "lm_stages"
TAIL = 5
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
LINKS = ["noise 10 dB", "noise 0 dB", "4-bit", "2-bit", "1-bit", "ideal, outer step x0.64"]
LABEL = {"noise 10 dB": "noise at 10 dB", "noise 0 dB": "noise as loud as\nthe update (0 dB)", "4-bit": "4 bits per value",
         "2-bit": "2 bits per value", "1-bit": "1 bit per value",
         "ideal, outer step x0.64": "control: ideal link,\nouter step x 0.64"}


def penalty(curve, ref):
    return (float(np.mean(curve[-TAIL:])) / float(np.mean(ref[-TAIL:])) - 1) * 100


def main():
    res = json.loads((ROOT / "results/lm_stages.json").read_text())
    base = res["base_curve"]
    early = json.loads((ROOT / "results/lm_needs.json").read_text())
    early = early[next(iter(early))]["runs"]
    stages = sorted(res["branches"], key=int)
    table = {"0": {n: penalty(early[n]["curve"], early["ideal"]["curve"]) for n in LINKS if n in early and not early[n]["diverged"]}}
    floor = {}
    for s in stages:
        b = res["branches"][s]
        table[s] = {n: penalty(b[n]["curve"], b["ideal"]["curve"]) for n in LINKS if n in b and not b[n]["diverged"]}
        floor[s] = penalty(b["ideal, reshuffled"]["curve"], b["ideal"]["curve"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), gridspec_kw={"width_ratios": [1, 1.25]})
    ax1.plot(range(1, len(base) + 1), base, color=INK2, lw=2, label="ideal link")
    colors = {"0": BLUE, **dict(zip(stages, (ORANGE, AQUA)))}
    for s in stages:
        b, x0 = res["branches"][s], int(s)
        if "1-bit" in b:
            c = b["1-bit"]["curve"]
            ax1.plot(range(x0 + 1, x0 + len(c) + 1), c, color=colors[s], lw=2, label=f"1 bit per value from round {s}")
        if x0 >= len(base):
            c = b["ideal"]["curve"]
            ax1.plot(range(x0, x0 + len(c) + 1), [base[-1]] + c, color=INK2, lw=2)
        ax1.plot([x0], [base[x0 - 1]], "o", ms=8, color=colors[s], mec="white", mew=2, zorder=5)
    ax1.set_ylim(5.5, 7.0); ax1.set_xlim(0, len(base) + 45)
    ax1.set_xlabel("Sync round (8 local steps at each of 4 sites)", color=INK2, fontsize=9)
    ax1.set_ylabel("Validation loss", color=INK2, fontsize=9)
    ax1.set_title("1. One long run, branched at two stages", fontsize=10.5, color=INK, loc="left")
    ax1.legend(fontsize=8.5, frameon=False)

    ys = np.arange(len(LINKS))[::-1].astype(float)
    band = max(0.5, max(abs(v) for v in floor.values()))
    ax2.axvspan(-band, band, color=GRID, zorder=0)
    ax2.text(0, len(LINKS) - .42, f"within {band:g} % of ideal", fontsize=8, color=INK2, ha="center")
    order = ["0"] + stages
    for j, s in enumerate(order):
        off = (len(order) - 1) / 2 * 0.22 - j * 0.22
        for y, n in zip(ys, LINKS):
            if n in table[s]:
                p = table[s][n]
                ax2.plot([0, p], [y + off, y + off], color=colors[s], lw=2)
                ax2.plot([p], [y + off], "o", ms=8, color=colors[s], mec="white", mew=2)
                ax2.text(p + (.1 if p >= 0 else -.1), y + off, f"{p:+.1f}", va="center", ha="left" if p >= 0 else "right",
                         fontsize=8, color=INK)
        ax2.plot([], [], "o", color=colors[s], label="rounds 0 to 50" if s == "0" else f"rounds {s} to {int(s) + len(res['branches'][s]['ideal']['curve'])}")
    ax2.set_yticks(ys, [LABEL[n] for n in LINKS], fontsize=8.5)
    ax2.axvline(0, color=AXIS, lw=.8)
    ax2.set_xlim(-2.2, 2.2); ax2.set_ylim(-.7, len(LINKS) - .2)
    ax2.set_xlabel("Extra validation loss vs the ideal link over the same rounds (%)", color=INK2, fontsize=9)
    ax2.set_title("2. The cost of each link, by stage of training", fontsize=10.5, color=INK, loc="left")
    ax2.legend(fontsize=8.5, frameon=False, loc="lower right", title="link used during", title_fontsize=8.5)
    for ax in (ax1, ax2):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(AXIS)
        ax.tick_params(colors=INK2, labelsize=8.5)
        ax.grid(axis="x" if ax is ax2 else "y", color=GRID, lw=.8); ax.set_axisbelow(True)
    fig.suptitle("Does the link need tighten later in training?   (Pythia-70M architecture from scratch, DiLoCo, 4 sites, 1 seed)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_lm_stages.png", dpi=170); plt.close(fig)

    summary = {"tail_rounds": TAIL, "base_loss": {s: base[int(s) - 1] for s in stages}, "penalty_pct": table,
               "reshuffled_data_order_pct": floor,
               "sdr_db": {s: {n: res["branches"][s][n]["sdr_db"] for n in LINKS if n in res["branches"][s]} for s in stages}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{'link':24s}" + "".join(f"{'from round ' + s:>16s}" for s in order))
    for n in LINKS:
        print(f"{n:24s}" + "".join(f"{table[s][n]:+15.2f}%" if n in table[s] else f"{'-':>16s}" for s in order))
    print(f"{'reshuffled':24s}{'-':>16s}" + "".join(f"{floor[s]:+15.2f}%" for s in stages))


if __name__ == "__main__":
    main()

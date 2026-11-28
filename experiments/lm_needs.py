"""What a language model needs from the link: read results/lm_needs.json, draw it, price it.

    python3 experiments/train_lm.py                 # hours on CPU; writes results/lm_needs.json
    python3 experiments/lm_needs.py         # seconds; figure and the 1000 km prices

Writes results/lm_needs/fig_lm_needs.png and results/lm_needs/summary.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xdc.budget import Assumptions, Need, options
from xdc.optics import SSMF, LineSystem
from xdc.spans import uniform_route

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "lm_needs"
TAIL = 3
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GROUPS = [("Fidelity", BLUE, ("noise", "-bit")), ("Availability", AQUA, ("down",)), ("Integrity", ORANGE, ("mx8",))]
LM_NEED = Need(sdr_db=0.0, bits=1, max_downtime=0.05)      # read off the figure; see README
TOY_NEED = Need(sdr_db=17.2, bits=5, max_downtime=0.02)


def main():
    data = json.loads((ROOT / "results/lm_needs.json").read_text())
    key = next(iter(data))
    runs = data[key]["runs"]
    base = float(np.mean(runs["ideal"]["curve"][-TAIL:]))
    rows = []
    for group, color, tags in GROUPS:
        for name, r in runs.items():
            if any(t in name for t in tags):
                pen = None if r["diverged"] else (float(np.mean(r["curve"][-TAIL:])) / base - 1) * 100
                rows.append(dict(group=group, color=color, name=name, penalty_pct=pen, sdr_db=r.get("sdr_db"),
                                 rounds=len(r["curve"]) - 1, missed=r["rounds_missed_frac"]))
    rows.sort(key=lambda x: ([g[0] for g in GROUPS].index(x["group"]), "-bit" in x["name"], -(x["sdr_db"] or 0) if "noise" in x["name"] else 0))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})
    show = [("ideal", INK2, "ideal link"), ("noise 0 dB", BLUE, "noise as loud as the update (0 dB)"),
            ("noise -10 dB", ORANGE, "noise 10x louder (-10 dB)"), ("1-bit", AQUA, "1 bit per value")]
    for name, c, label in show:
        cv = runs[name]["curve"]
        ax1.plot(range(len(cv)), cv, color=c, lw=2, label=label)
    ax1.set_ylim(6.3, 8.2); ax1.set_xlim(0, len(runs["ideal"]["curve"]) - 1)
    ax1.set_xlabel("Sync round (8 local steps at each of 4 sites)", color=INK2, fontsize=9)
    ax1.set_ylabel("Validation loss", color=INK2, fontsize=9)
    ax1.set_title("1. Training barely notices the noise", fontsize=10.5, color=INK, loc="left")
    ax1.legend(fontsize=8.5, frameon=False)

    ys = np.arange(len(rows))[::-1]
    ax2.axvspan(-1, 1, color=GRID, zorder=0)
    ax2.text(0, len(rows) - .35, "within 1 % (one seed, so a rough noise floor)", fontsize=8, color=INK2, ha="center")
    xmax = 4.2
    for y, r in zip(ys, rows):
        if r["penalty_pct"] is None:
            ax2.plot([xmax - .25], [y], "X", ms=10, color=r["color"], mec="white", mew=1.5)
            ax2.text(xmax - .5, y, f"training broke at round {r['rounds']}", va="center", ha="right", fontsize=8.5, color=INK)
        else:
            ax2.plot([0, r["penalty_pct"]], [y, y], color=r["color"], lw=2)
            ax2.plot([r["penalty_pct"]], [y], "o", ms=9, color=r["color"], mec="white", mew=2)
            ax2.text(max(r["penalty_pct"], 0) + .18, y, f"{r['penalty_pct']:+.1f} %", va="center", fontsize=8.5, color=INK)
    ax2.set_yticks(ys, [r["name"] for r in rows], fontsize=8.5)
    ax2.axvline(0, color=AXIS, lw=.8)
    ax2.set_xlim(-1.6, xmax); ax2.set_ylim(-.7, len(rows))
    ax2.set_xlabel("Extra validation loss vs the ideal link after 50 rounds (%)", color=INK2, fontsize=9)
    ax2.set_title("2. Every link tested", fontsize=10.5, color=INK, loc="left")
    for g, c, _ in GROUPS:
        ax2.plot([], [], "o", color=c, label=g)
    ax2.legend(fontsize=8.5, frameon=False, loc="upper right", bbox_to_anchor=(1, .93))
    for ax in (ax1, ax2):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(AXIS)
        ax.tick_params(colors=INK2, labelsize=8.5)
        ax.grid(axis="x" if ax is ax2 else "y", color=GRID, lw=.8); ax.set_axisbelow(True)
    fig.suptitle("What a language model needs from the link   (Pythia-70M architecture from scratch, DiLoCo, 4 sites, 1 seed)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_lm_needs.png", dpi=170); plt.close(fig)

    route = uniform_route(LineSystem(fiber=SSMF, distance_km=1000))
    prices = {}
    for label, need in (("toy task need", TOY_NEED), ("language model need, early training", LM_NEED)):
        g = options(route, need, Assumptions())["gvals"]
        prices[label] = {"need": vars(need), "gvals": {k: v for k, v in g.items() if np.isfinite(v)}}
    (OUT / "summary.json").write_text(json.dumps({"run": key, "ideal_loss": base, "rows": rows, "prices_1000km_ssmf": prices}, indent=1))
    for r in rows:
        print(f"{r['name']:50s} " + ("broke" if r["penalty_pct"] is None else f"{r['penalty_pct']:+.2f} %"))
    for label, p in prices.items():
        print(label, {k: round(v) for k, v in p["gvals"].items()})


if __name__ == "__main__":
    main()

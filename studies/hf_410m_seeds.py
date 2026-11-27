"""Pythia-410M (8 seeds) and Pythia-1B (2 seeds) through the simulated link: combine, summarise, draw.

    python3 studies/hf_410m_seeds.py              # 410M; seconds, no training
    python3 studies/hf_410m_seeds.py --model 1b   # 1B: results/pod/hf_results_1b_seed{0,1}.json
                                                  # -> results/hf_1b/

Reads results/hf_results_410m.json (seeds 0 and 1, Kaggle T4) and
results/pod/hf_results_410m_seed{2..7}.json (UCSB Pod cluster, V100).
Writes results/hf_410m/summary.json and results/hf_410m/fig_hf_410m_seeds.png.

Every comparison is paired: a link's loss minus the ideal link's loss for the same
seed (same data order, same starting weights), in percent of the ideal loss.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
IDEAL = "fp32 (ideal link)"
BF16 = "bf16, all bits exposed @ 1e-6"
LINKS = [
    ("mx8, error-free link", "8-bit format, error-free link", BLUE),
    ("tiered lanes, 1000 km end-of-life", "Tiered lanes, end-of-life errors", AQUA),
    ("tiered lanes, stress (LSB 1e-1, mid 1e-2, sign+MSB 1e-3)", "Tiered lanes, stress errors", ORANGE),
]
YMAX = 0.3
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365}   # two-sided 95 %, by degrees of freedom


def load(model):
    """{seed: {link name: run}} from the Kaggle file (410M only) and the per-seed Pod files."""
    seeds = {}
    files = sorted((ROOT / "results/pod").glob(f"hf_results_{model}_seed*.json"))
    if model == "410m":
        files = [ROOT / "results/hf_results_410m.json"] + files
    for f in files:
        for entry in json.loads(f.read_text()).values():
            seed = entry["args"]["seed"]
            assert seed not in seeds, f"seed {seed} appears twice"
            seeds[seed] = dict(runs=entry["runs"], source="kaggle T4" if f.parent.name == "results" else "pod V100")
    return dict(sorted(seeds.items()))


def stats(x):
    x = np.asarray(x, float)
    n = len(x)
    sd = float(x.std(ddof=1)) if n > 1 else None
    se = sd / math.sqrt(n) if n > 1 else None
    return dict(n=n, mean=float(x.mean()), sd=sd, se=se, ci95=T975[n - 1] * se if n > 1 else None,
                min=float(x.min()), max=float(x.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["410m", "1b"], default="410m")
    model = ap.parse_args().model
    OUT = ROOT / "results" / f"hf_{model}"
    seeds = load(model)
    few = len(seeds) < 3          # too few seeds for an interval worth drawing
    ideal_final = {s: d["runs"][IDEAL]["curve"][-1] for s, d in seeds.items()}
    summary = dict(
        seeds={s: d["source"] for s, d in seeds.items()},
        ideal=dict(final_loss=stats(list(ideal_final.values())), per_seed=ideal_final,
                   start_loss=seeds[0]["runs"][IDEAL]["curve"][0]),
        links={},
    )
    summary["ideal"]["seed_sd_pct"] = 100 * summary["ideal"]["final_loss"]["sd"] / summary["ideal"]["final_loss"]["mean"]

    gap_curves = {}
    for name, _, _ in LINKS:
        have = [s for s, d in seeds.items() if name in d["runs"] and not d["runs"][name]["diverged"]]
        final = [seeds[s]["runs"][name]["curve"][-1] for s in have]
        gaps = np.array([[100 * (a / b - 1) for a, b in zip(seeds[s]["runs"][name]["curve"], seeds[s]["runs"][IDEAL]["curve"])]
                         for s in have])
        gap_curves[name] = (have, gaps)
        summary["links"][name] = dict(
            seeds=have, final_loss=stats(final), gap_pct=stats(gaps[:, -1]),
            gap_pct_per_seed=dict(zip(have, gaps[:, -1].tolist())),
            worst_gap_any_round_pct=float(np.abs(gaps).max()),
        )
    bf = [s for s, d in seeds.items() if BF16 in d["runs"]]
    summary["bf16_all_bits_1e-6"] = dict(seeds=bf, diverged=[s for s in bf if seeds[s]["runs"][BF16]["diverged"]],
                                         rounds_survived=[len(seeds[s]["runs"][BF16]["curve"]) - 2 for s in bf])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))

    band = summary["ideal"]["seed_sd_pct"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), gridspec_kw={"width_ratios": [1, 1.15]})
    for ax in (ax1, ax2):
        ax.axhspan(-band, band, color="#f1f1f1", zorder=0)
        ax.axhline(0, color=AXIS, lw=1, zorder=1)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=INK2, labelsize=8.5, length=0)
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)

    rng = np.random.default_rng(0)
    for i, (name, label, c) in enumerate(LINKS):
        have, gaps = gap_curves[name]
        g = summary["links"][name]["gap_pct"]
        ax1.scatter(i + rng.uniform(-0.16, 0.16, len(have)), gaps[:, -1], s=34, color=c, alpha=0.55,
                    edgecolor="white", lw=1, zorder=3)
        if few:
            ax1.plot(i + 0.3, g["mean"], "D", ms=6, color=INK, zorder=4)
            ax1.text(i + 0.36, g["mean"] + 0.02, f"{g['mean']:+.3f} %", fontsize=8.5, color=INK, ha="center", va="bottom")
        else:
            ax1.errorbar(i + 0.3, g["mean"], yerr=g["ci95"], fmt="D", ms=6, color=INK, capsize=4, lw=1.4, zorder=4)
            ax1.text(i + 0.36, g["mean"] + g["ci95"] + 0.012, f"{g['mean']:+.3f} %\n±{g['ci95']:.3f}", fontsize=8.5,
                     color=INK, ha="center", va="bottom")
        ax1.text(i + 0.07, -0.03, f"{label}\n{g['n']} seeds", fontsize=8.5, color=INK2, ha="center", va="top",
                 transform=ax1.get_xaxis_transform())
    ax1.set_xticks([]); ax1.set_xlim(-0.5, len(LINKS) - 0.3); ax1.set_ylim(-YMAX, YMAX)
    ax1.set_ylabel("Final loss vs ideal link, same seed (%)", color=INK2, fontsize=9)
    ax1.set_title("1. After 30 syncs: gaps under 0.1 %, two seeds cannot say more" if few else "1. After 30 syncs: no gap we can measure", fontsize=10.5, color=INK, loc="left")
    ax1.text(-0.45, YMAX - 0.012, "grey band: how much the ideal link itself moves from seed to seed (±1 sd" + (", from 2 seeds only)" if few else ")"),
             fontsize=8, color=INK2, ha="left", va="top")
    ax1.plot([], [], "o", color=INK2, alpha=0.55, label="one seed")
    if few:
        ax1.plot([], [], "D", ms=6, color=INK, label="mean (too few seeds for an interval)")
    else:
        ax1.errorbar([], [], yerr=[], fmt="D", ms=6, color=INK, capsize=4, label="mean and 95 % interval")
    ax1.legend(fontsize=8.5, frameon=False, loc="lower right")

    for name, label, c in LINKS:
        have, gaps = gap_curves[name]
        m, sd = gaps.mean(0), gaps.std(0, ddof=1)
        r = np.arange(gaps.shape[1])
        ax2.fill_between(r, m - sd, m + sd, color=c, alpha=0.13, lw=0, zorder=2)
        ax2.plot(r, m, color=c, lw=2, label=label, zorder=3)
    ax2.set_xlim(0, gaps.shape[1] - 1); ax2.set_ylim(-YMAX, YMAX)
    ax2.set_xlabel("Sync round (8 local steps at each of 4 sites)", color=INK2, fontsize=9)
    ax2.set_ylabel("Loss vs ideal link, mean over seeds (%)", color=INK2, fontsize=9)
    ax2.set_title("2. Round by round: no steady climb" if few else "2. Round by round: the gap does not grow", fontsize=10.5, color=INK, loc="left")
    ax2.legend(fontsize=8.5, frameon=False, loc="lower right", title="mean, band = ±1 sd across seeds", title_fontsize=8)

    n_bf = len(summary["bf16_all_bits_1e-6"]["diverged"])
    head = ("Pythia-1B across 4 simulated sites, 2 seeds: low-bit link errors cost under 0.1 %" if model == "1b" else
            "Pythia-410M across 4 simulated sites, 8 seeds: link errors on the low bits cost nothing measurable")
    fig.suptitle(head,
                 fontsize=12, color=INK, x=0.012, ha="left", y=0.985)
    fig.text(0.012, 0.012,
             f"Not on the chart: bf16 with every bit exposed at BER 1e-6 diverged in round 1 in {n_bf} of {len(bf)} seeds. "
             f"Ideal-link loss {summary['ideal']['start_loss']:.2f} to {summary['ideal']['final_loss']['mean']:.3f} "
             f"(sd {summary['ideal']['final_loss']['sd']:.4f}).", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95), w_pad=3)
    fig.savefig(OUT / f"fig_hf_{model}_seeds.png", dpi=170, facecolor="white")

    f = summary["ideal"]["final_loss"]
    print(f"{'fp32 (ideal link)':58s} n={f['n']} loss {f['mean']:.4f} (sd {f['sd']:.4f})  seed sd {band:.2f} %")
    for name, _, _ in LINKS:
        L = summary["links"][name]; f, g = L["final_loss"], L["gap_pct"]
        print(f"{name:58s} n={f['n']} loss {f['mean']:.4f} (sd {f['sd']:.4f})  gap {g['mean']:+.3f} % (sd {g['sd']:.3f}, "
              f"95 % ±{g['ci95']:.3f}, per seed {[round(v, 3) for v in L['gap_pct_per_seed'].values()]}, range {g['min']:+.3f} to {g['max']:+.3f})  worst any round {L['worst_gap_any_round_pct']:.3f} %")
    print(f"{BF16:58s} diverged {n_bf} of {len(bf)}, rounds survived {summary['bf16_all_bits_1e-6']['rounds_survived']}")


if __name__ == "__main__":
    main()

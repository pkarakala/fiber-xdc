"""A link budget for learning: from launch power to update values per second.

    python3 experiments/link_budget.py      # seconds; no training runs

Reads what the training run needs from earlier measurements
(results/noise_budget/toy.json, results/weather_results.json), walks the optical
budget span by span, and prices each transport against the Shannon limit.
Writes results/link_budget/budget.json and fig_link_budget.png.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xdc.budget import Assumptions, Need, link_budget, options
from xdc.optics import HCF, SSMF, LineSystem
from xdc.spans import closed_form_gap_db, gsnr, optimum, power_sweep, uneven_route, uniform_route

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "link_budget"
LOSS_BUDGET_PCT = 1.0
DISTANCES = [80, 300, 600, 1000, 1500, 2500, 4000]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"


def measured_need() -> tuple[Need, dict]:
    """Read the training run's requirements off the toy-task measurements."""
    toy = json.loads((ROOT / "results/noise_budget/toy.json").read_text())["cases"]
    noise = sorted((c["sdr_db"], c["penalty_pct"]) for c in toy if c["family"] == "awgn" and c["penalty_pct"] > 0)
    sdr = next(s0 + (s1 - s0) * math.log(p0 / LOSS_BUDGET_PCT) / math.log(p0 / p1)      # log-linear crossing
               for (s0, p0), (s1, p1) in zip(noise, noise[1:]) if p0 > LOSS_BUDGET_PCT >= p1)
    quant = {int(c["name"][0]): c["penalty_pct"] for c in toy if c["family"] == "bq"}
    bits = min(k for k, p in quant.items() if p <= LOSS_BUDGET_PCT)
    wx = json.loads((ROOT / "results/weather_results.json").read_text())["downtime"]
    ok = [min(float(q) for q in g) for g in wx.values()]            # start from the smallest tested
    for q in sorted({float(q) for g in wx.values() for q in g}):
        if all(g[f"{q:g}"]["extra_loss_pct_mean"] <= LOSS_BUDGET_PCT for g in wx.values()):
            ok.append(q)
        else:
            break
    down = max(ok)
    src = {"loss_budget_pct": LOSS_BUDGET_PCT, "sdr_from": "results/noise_budget/toy.json (added-noise curve)",
           "bits_from": "results/noise_budget/toy.json (K-bit, error-free)", "bits_penalty_pct": quant[bits],
           "downtime_from": "results/weather_results.json (short and long outages both within budget)"}
    return Need(sdr, bits, down), src


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8.5)
    ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True)


def main():
    need, src = measured_need()
    a = Assumptions()
    res = {"need": {**vars(need), **src}, "assumptions": vars(a), "distances": {}, "model_check": {}}
    for fib in (SSMF, HCF):
        for d in DISTANCES:
            ls = LineSystem(fiber=fib, distance_km=d)
            o = options(uniform_route(ls), need, a)
            res["distances"][f"{fib.name}|{d}"] = {
                "snr_bol_db": o["budget"]["snr_bol_db"], "snr_eol_db": o["budget"]["snr_eol_db"],
                "launch_dbm": o["budget"]["bol"].p_dbm, "margin_carrier_db": o["margin_carrier_db"],
                "margin_learning_db": o["margin_learning_db"], "lane_carrier": o["lane_carrier"],
                "lane_learning": o["lane_learning"], "gvals": o["gvals"]}
            res["model_check"][f"{fib.name}|{d}"] = closed_form_gap_db(ls)
    ref_ls = LineSystem(fiber=SSMF, distance_km=1000)
    ref, rough = uniform_route(ref_ls), uneven_route(1000, seed=1)
    walk = link_budget(ref, a)
    res["walk_1000km"] = [{"item": n, "value": v} for n, v in walk["rows"]]
    res["uneven_route_1000km"] = {"span_km": [s.length_km for s in rough.spans], "lumped_loss_db": rough.spans[0].lumped_loss_db,
                                  "snr_bol_db": optimum(rough).snr_db, "launch_dbm": optimum(rough).p_dbm,
                                  "worst_span_ase_share": max(optimum(rough).per_span_ase_w) / optimum(rough).ase_w}

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.7), gridspec_kw={"width_ratios": [1, 1, 1.25]})

    # 1. SNR vs launch power: the two noise sources and their sum
    p = np.arange(-4, 8.01, 0.25)
    sw = power_sweep(ref, p)
    snr_nli = [10 * math.log10(1e-3 * 10 ** (g.p_dbm / 10) / g.nli_w) for g in sw]
    ax1.plot(p, [g.snr_ase_db for g in sw], color=INK2, lw=1.2, ls=(0, (4, 3)))
    ax1.plot(p, snr_nli, color=INK2, lw=1.2, ls=(0, (1, 2)))
    ax1.plot(p, [g.snr_db for g in sw], color=BLUE, lw=2, label="Even 80 km spans")
    ax1.plot(p, [g.snr_db for g in power_sweep(rough, p)], color=ORANGE, lw=2, label="Uneven spans, 1 dB extra loss each")
    for route, c in ((ref, BLUE), (rough, ORANGE)):
        o = optimum(route)
        ax1.plot([o.p_dbm], [o.snr_db], "o", ms=8, color=c, mec="white", mew=2, zorder=5)
        ax1.annotate(f"{o.snr_db:.1f} dB at {o.p_dbm:+.1f} dBm", (o.p_dbm, o.snr_db), xytext=(0, -16 if c == ORANGE else 9),
                     textcoords="offset points", ha="center", fontsize=8.5, color=INK)
    ax1.text(-3.8, sw[0].snr_ase_db + 1.6, "amplifier noise only", fontsize=8, color=INK2, rotation=27)
    ax1.text(4.6, snr_nli[-14] + 1.2, "nonlinearity only", fontsize=8, color=INK2, rotation=-45)
    ax1.set_ylim(8, 24); ax1.set_xlabel("Launch power per channel (dBm)", color=INK2, fontsize=9)
    ax1.set_ylabel("SNR at the receiver (dB)", color=INK2, fontsize=9)
    ax1.set_title("1. Launch power sweep, 1000 km SSMF", fontsize=10.5, color=INK, loc="left")
    ax1.legend(fontsize=8.5, frameon=False, loc="lower center"); _style(ax1)

    # 2. the dB walk for 1000 km, ending in the two margins
    o = options(ref, need, a)
    steps = [("Amplifier noise only", walk["bol"].snr_ase_db, None),
             ("Fibre nonlinearity", None, walk["bol"].snr_line_db - walk["bol"].snr_ase_db),
             ("Transceiver noise", None, walk["bol"].snr_db - walk["bol"].snr_line_db),
             ("Ageing to end of life", None, walk["snr_eol_db"] - walk["snr_bol_db"]),
             ("Drift margin, training", None, -o["margin_learning_db"]),
             ("Extra margin for five nines", None, -(o["margin_carrier_db"] - o["margin_learning_db"]))]
    level, ys = 0.0, list(range(len(steps)))[::-1]
    for y, (name, absolute, delta) in zip(ys, steps):
        if absolute is not None:
            ax2.barh(y, absolute - 8, left=8, height=.56, color=BLUE); level = absolute
            ax2.text(absolute + .15, y, f"{absolute:.1f} dB", va="center", fontsize=8.5, color=INK)
        else:
            c = AQUA if "training" in name else ORANGE
            ax2.barh(y, delta, left=level, height=.56, color=c)
            ax2.plot([level, level], [y - .28, y + .72], color=AXIS, lw=.8)
            level += delta
            ax2.text(level - .15, y, f"{delta:+.1f}", va="center", ha="right", fontsize=8.5, color=INK)
    ax2.set_yticks(ys, [s[0] for s in steps], fontsize=8.5)
    ax2.axvline(level, color=INK2, lw=.8, ls=(0, (2, 2)))
    ax2.text(level, -0.75, f"{level:.1f} dB usable today", fontsize=8, color=INK2, ha="center")
    ax2.set_xlim(8, 21.5); ax2.set_ylim(-1, len(steps) - .4)
    ax2.set_xlabel("SNR (dB)", color=INK2, fontsize=9)
    ax2.set_title("2. Where the dB go, 1000 km SSMF", fontsize=10.5, color=INK, loc="left")
    _style(ax2); ax2.grid(axis="y", visible=False)

    # 3. what that SNR buys, by distance
    keys = list(o["gvals"])
    rows = [res["distances"][f"{SSMF.name}|{d}"]["gvals"] for d in DISTANCES]
    ax3.plot(DISTANCES, [r[keys[3]] for r in rows], color=INK2, lw=1.4, ls=(0, (4, 3)))
    for k, c in zip(keys[:3], (BLUE, ORANGE, AQUA)):
        ax3.plot(DISTANCES, [r[k] for r in rows], "o-", color=c, lw=2, ms=6, mec="white", mew=1.2, label=k)
    i = DISTANCES.index(1000)
    ax3.text(DISTANCES[0], rows[0][keys[3]] * 0.8, "Shannon limit at the fidelity training needs", ha="left", fontsize=8.5, color=INK2)
    for k, dy in ((keys[0], -13), (keys[2], 8)):
        ax3.annotate(f"{rows[i][k]:.0f}", (1000, rows[i][k]), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
    ax3.set_xscale("log"); ax3.set_yscale("log")
    ax3.set_xticks(DISTANCES, [str(d) for d in DISTANCES]); ax3.minorticks_off()
    ax3.set_yticks([30, 50, 100, 200, 400, 600], ["30", "50", "100", "200", "400", "600"])
    ax3.set_xlabel("Distance between sites (km), SSMF", color=INK2, fontsize=9)
    ax3.set_ylabel("Billion update values per second per wavelength", color=INK2, fontsize=9)
    ax3.set_title("3. What the budget buys", fontsize=10.5, color=INK, loc="left")
    ax3.legend(fontsize=8.5, frameon=False, loc="lower left"); _style(ax3)

    fig.suptitle(f"A link budget for learning   (need: {need.sdr_db:.0f} dB update fidelity = {need.bits} bits per value, "
                 f"up to {need.max_downtime * 100:.0f} % downtime per site; measured on the toy task)", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_link_budget.png", dpi=170); plt.close(fig)
    (OUT / "budget.json").write_text(json.dumps(res, indent=1))

    print(f"need: SDR {need.sdr_db:.1f} dB, {need.bits} bits ({src['bits_penalty_pct']:+.2f} %), downtime <= {need.max_downtime:g}")
    for n, v in walk["rows"]:
        print(f"  {n:42s} {v:+7.2f}")
    print(f"  margins: training {o['margin_learning_db']:.2f} dB, five nines {o['margin_carrier_db']:.2f} dB")
    for key, r in res["distances"].items():
        print(f"{key:28s} SNR {r['snr_bol_db']:.1f}/{r['snr_eol_db']:.1f}  {r['lane_carrier']['format']:>18s} -> {r['lane_learning']['format']:<18s} "
              + "  ".join(f"{v:.0f}" for v in r["gvals"].values()))
    u = res["uneven_route_1000km"]
    print(f"uneven 1000 km: {len(u['span_km'])} spans, SNR {u['snr_bol_db']:.2f} dB, worst span makes {u['worst_span_ase_share'] * 100:.0f} % of the ASE")
    g = res["model_check"][f"{SSMF.name}|1000"]
    print("model check 1000 km:", {k: round(v, 3) for k, v in g.items()})


if __name__ == "__main__":
    main()

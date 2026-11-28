"""Mantissa-only compression of the outer updates, against a shared block exponent.

    python3 experiments/mantissa.py            # toy task, 8 seeds, a few minutes on 4 cores
    python3 experiments/mantissa.py --replot

Two ways to spend bits on an update value:

  block     one exponent per 32 values (0.25 bits each), sign + K-1 magnitude bits  (`BlockQuant`)
  mantissa  sign and exponent of every value exact, M mantissa bits                 (`MantissaQuant`)

The mantissa code is the general form of "protect the important bits, relax the
rest": the mantissa can be cut, rounded at random, or sent on a lane with bit
errors, and no value is ever wrong by more than a factor of two.

Bits per value for the mantissa code = 1 + M + the measured entropy of the
exponents (an ideal entropy coder). Writes results/mantissa/toy.json and
fig_mantissa.png.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import math
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xdc.budget import Assumptions, Need, options
from xdc.channels import BlockQuant, Ideal, MantissaQuant
from xdc.diloco import DilocoConfig, Task, run_diloco
from xdc.optics import SSMF, LineSystem
from xdc.spans import uniform_route

OUT = Path(__file__).resolve().parents[1] / "results" / "mantissa"
TAIL = 5
LOSS_BUDGET_PCT = 1.0
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"


def build_cases(quick: bool):
    c = [dict(name="fp32", family="ideal")]
    for k in ([2, 4] if quick else range(1, 8)):
        c.append(dict(name=f"block, {k} bits", family="block", bits=k, rounding="nearest"))
    for k in ([] if quick else range(1, 7)):
        c.append(dict(name=f"block, {k} bits, unbiased", family="block unbiased", bits=k, rounding="stochastic"))
    for m in ([0, 2] if quick else range(0, 6)):
        c.append(dict(name=f"mantissa, {m} bits", family="mantissa", mant=m, rounding="nearest"))
        c.append(dict(name=f"mantissa, {m} bits, unbiased", family="mantissa unbiased", mant=m, rounding="stochastic"))
    for m, p in ([] if quick else [(3, 0.02), (3, 0.1), (7, 0.02), (7, 0.1), (7, 0.5)]):
        c.append(dict(name=f"mantissa, {m} bits at BER {p:g}", family="mantissa + errors", mant=m, rounding="nearest", ber=p))
    return c


def make_channel(case, seed):
    rng = np.random.default_rng(seed + 10_000)
    if case["family"] == "ideal":
        return Ideal()
    if "bits" in case:
        return BlockQuant(case["bits"], rng, rounding=case["rounding"])
    return MantissaQuant(case["mant"], rng, case["rounding"], mant_ber=case.get("ber", 0.0))


def _run(job):
    case, seed, rounds = job
    warnings.filterwarnings("ignore")
    cfg = DilocoConfig(seed=seed, outer_rounds=rounds)
    ch = make_channel(case, seed)
    r = run_diloco(cfg, ch, Task(cfg.k_sites, seed=seed))
    tail = float(np.mean(r.loss_curve[-TAIL:])) if not r.diverged else float("nan")
    return case["name"], seed, tail, r.diverged, ch.sdr_db, getattr(ch, "bits_per_value", 32.0)


def run(cases, seeds, rounds, procs):
    with Pool(procs) as pool:
        rows = pool.map(_run, [(c, s, rounds) for c in cases for s in seeds], chunksize=1)
    ref = {s: t for n, s, t, *_ in rows if n == "fp32"}
    out = []
    for c in cases:
        mine = [r for r in rows if r[0] == c["name"]]
        pen = [(t / ref[s] - 1) * 100 for _, s, t, d, _, _ in mine if not d]
        sdr = [q for *_, q, _ in mine if math.isfinite(q)]
        out.append({**c, "penalty_pct": float(np.mean(pen)) if pen else None,
                    "penalty_sem": float(np.std(pen, ddof=1) / math.sqrt(len(pen))) if len(pen) > 1 else None,
                    "diverged": sum(r[3] for r in mine), "runs": len(mine),
                    "sdr_db": float(np.mean(sdr)) if sdr else None, "bits_per_value": float(np.mean([r[5] for r in mine]))})
    return out


def cheapest(res, family):
    ok = [r for r in res if r["family"] == family and not r["diverged"] and r["penalty_pct"] is not None
          and r["penalty_pct"] <= LOSS_BUDGET_PCT]
    return min(ok, key=lambda r: r["bits_per_value"]) if ok else None


def figure(res):
    fam = [("block", BLUE, "o", "-", "block exponent, nearest"), ("block unbiased", BLUE, "s", (0, (4, 3)), "block exponent, unbiased"),
           ("mantissa", ORANGE, "o", "-", "per-value exponent, mantissa cut (nearest)"),
           ("mantissa unbiased", ORANGE, "s", (0, (4, 3)), "per-value exponent, mantissa cut (unbiased)")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.9))
    for ax, xkey, xlabel in ((ax1, "bits_per_value", "Bits per update value (exponent entropy coded)"),
                             (ax2, "sdr_db", "Fidelity delivered, SDR (dB)")):
        for f, c, mk, ls, label in fam:
            pts = sorted((r[xkey], max(r["penalty_pct"], 0.05)) for r in res if r["family"] == f and r["penalty_pct"] is not None
                         and r["diverged"] == 0)
            ax.plot(*zip(*pts), marker=mk, ls=ls, color=c, lw=2, ms=7, mew=1.4, label=label,
                    mfc=c if ls == "-" else "white", mec="white" if ls == "-" else c)
        err = [(r[xkey], max(r["penalty_pct"], 0.05), r) for r in res if r["family"] == "mantissa + errors" and r["penalty_pct"] is not None]
        ax.plot([e[0] for e in err], [e[1] for e in err], "D", color=AQUA, ms=7, mec="white", mew=1.4, ls="none",
                label="mantissa bits on a lane with bit errors")
        ax.axhline(LOSS_BUDGET_PCT, color=INK2, lw=.8, ls=(0, (2, 2)))
        ax.set_yscale("log"); ax.set_ylim(0.04, 400)
        ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
        ax.set_xlabel(xlabel, color=INK2, fontsize=9); ax.set_ylabel("Extra final loss vs lossless (%)", color=INK2, fontsize=9)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(AXIS)
        ax.tick_params(colors=INK2, labelsize=8.5); ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True)
    ax1.text(ax1.get_xlim()[1], LOSS_BUDGET_PCT * 1.15, "1 % loss budget", ha="right", fontsize=8, color=INK2)
    ax1.set_title("1. Cost in bits", fontsize=10.5, color=INK, loc="left")
    ax2.set_title("2. Same runs by delivered fidelity", fontsize=10.5, color=INK, loc="left")
    ax1.legend(fontsize=8.5, frameon=False, loc="upper right")
    fig.suptitle("Where should the bits go: a shared block exponent, or exact sign and exponent per value?   (toy task, 8 seeds)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "fig_mantissa.png", dpi=170); plt.close(fig)


def report(res):
    print(f"{'case':38s} {'bits':>6s} {'SDR dB':>7s} {'penalty %':>10s} {'±sem':>6s} {'div':>5s}")
    for r in res:
        sdr = f"{r['sdr_db']:7.1f}" if r["sdr_db"] is not None else "    inf"
        pen = f"{r['penalty_pct']:10.2f}" if r["penalty_pct"] is not None else "         -"
        sem = f"{r['penalty_sem']:6.2f}" if r["penalty_sem"] is not None else "     -"
        print(f"{r['name']:38s} {r['bits_per_value']:6.2f} {sdr} {pen} {sem} {r['diverged']:>2d}/{r['runs']}")
    lane = options(uniform_route(LineSystem(fiber=SSMF, distance_km=1000)), Need(17.2, 5, 0.02), Assumptions())["lane_carrier"]["gbps"]
    for f in ("block", "block unbiased", "mantissa", "mantissa unbiased"):
        r = cheapest(res, f)
        if r:
            print(f"cheapest within {LOSS_BUDGET_PCT:g} %: {r['name']:34s} {r['bits_per_value']:.2f} bits -> "
                  f"{lane / r['bits_per_value']:.0f} G values/s at 1000 km")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--replot", action="store_true")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--procs", type=int, default=min(4, os.cpu_count() or 1))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / ("toy_quick.json" if a.quick else "toy.json")
    if not a.replot:
        res = run(build_cases(a.quick), list(range(2 if a.quick else a.seeds)), 10 if a.quick else a.rounds, a.procs)
        path.write_text(json.dumps({"meta": {"seeds": a.seeds, "outer_rounds": a.rounds, "tail_rounds": TAIL}, "cases": res}, indent=1))
    res = json.loads(path.read_text())["cases"]
    if not a.quick:
        figure(res)
    report(res)


if __name__ == "__main__":
    main()

"""Noise budget for cross-site training: how much update fidelity does DiLoCo need,
and what is the cheapest way to deliver it over a coherent link?

    python3 experiments/noise_budget.py            # ~10 min on 4 cores
    python3 experiments/noise_budget.py --quick    # smoke test, ~1 min

Every impairment (additive noise, K-bit quantization, bit errors on a tolerant
lane, the repo's tiered mx8 design) is run through the same toy DiLoCo task and
scored on two axes:

  * the signal-to-distortion ratio (SDR) the update actually arrived with, and
  * the link time it cost, as update values per second on one wavelength.

This is the test the tiered-lane design has to pass: a bit that tolerates a
high error rate could also simply not be sent.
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

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xdc import limits
from xdc.channels import Awgn, BlockQuant, Ideal, Legacy
from xdc.diloco import DilocoConfig, Task, run_diloco
from xdc.optics import SSMF, LineSystem, best_lane, optimum_snr
from xdc.planner import design_tiers
from xdc.transport import BlockLinkErrors, TieredBlockLink

OUT = Path(__file__).resolve().parents[1] / "results" / "noise_budget"
MARGIN_DB = 3.0
SCALE_EXTRA_MARGIN_DB = 6.0
TAIL = 5          # final loss = mean of the last TAIL outer rounds


# ------------------------------------------------------------------ link costs

def reference_link(distance_km: float = 1000.0):
    """Lane rates on the reference link, all sized at end-of-life SNR."""
    ls = LineSystem(fiber=SSMF, distance_km=distance_km)
    snr_bol_db = limits.db(optimum_snr(ls)[0])
    tiers = design_tiers(ls, margin_db=MARGIN_DB)
    return {
        "ls": ls,
        "distance_km": distance_km,
        "symbol_rate_gbd": ls.symbol_rate_gbd,
        "snr_bol_db": snr_bol_db,
        "snr_eol_db": snr_bol_db - MARGIN_DB,
        "error_free": best_lane(ls, 1e-15, MARGIN_DB),
        "scale_lane": best_lane(ls, 1e-15, MARGIN_DB + SCALE_EXTRA_MARGIN_DB),
        "tiers": tiers,
    }


def tolerant_lane(ref, ber: float):
    """Fastest lane whose delivered BER stays at or under `ber` at end of life."""
    return best_lane(ref["ls"], ber, MARGIN_DB)


def values_per_s_error_free(ref, bits_per_value: float) -> float:
    return ref["error_free"]["gbps"] / bits_per_value


def values_per_s_exposed(ref, payload_bits: int, ber: float, scale_bits: float = 0.25) -> float:
    """Payload bits on a tolerant lane, the block scales on an over-protected one."""
    lane = tolerant_lane(ref, ber)
    return 1 / (scale_bits / ref["scale_lane"]["gbps"] + payload_bits / lane["gbps"])


# ---------------------------------------------------------------------- cases

def build_cases(ref, quick: bool):
    eol_lanes = {l["tier"]: (l["ber_eol"] if l["tolerated_ber"] else 0.0) for l in ref["tiers"]["lanes"]}
    tiered = (eol_lanes["LSBs"],) * 5 + (eol_lanes["mid"],) + (eol_lanes["sign+MSB"],) * 2
    analog_sdr = limits.analog_sdr_db(ref["snr_eol_db"])
    rs = ref["symbol_rate_gbd"]
    cases = [dict(name="fp32", family="ideal", kind="ideal")]
    for s in ([0, 10, 20] if quick else [-10, -5, 0, 5, 10, 15, 20, 25, 30]):
        cases.append(dict(name=f"noise {s:+d} dB", family="awgn", kind="awgn", sdr=s))
    cases.append(dict(name="analog mapping", family="analog", kind="awgn", sdr=analog_sdr,
                      gvals=limits.analog_values_per_symbol() * rs))
    for k in ([2, 4, 8] if quick else range(1, 9)):
        cases.append(dict(name=f"{k}-bit, error-free", family="bq", kind="bq", bits=k,
                          gvals=values_per_s_error_free(ref, k + 0.25)))
    for k in ([] if quick else range(1, 7)):
        cases.append(dict(name=f"{k}-bit unbiased, error-free", family="bqs", kind="bq", bits=k, rounding="stochastic",
                          gvals=values_per_s_error_free(ref, k + 0.25)))
    for k in ([4] if quick else [2, 3, 4, 5]):
        for p in ([0.02] if quick else [0.01, 0.02, 0.05, 0.1]):
            lane = tolerant_lane(ref, p)
            cases.append(dict(name=f"{k}-bit, payload BER {p:g}", family="bq+ber", kind="bq", bits=k, ber=lane["ber_eol"],
                              design_ber=p, lane=lane["format"] + ", " + lane["fec"],
                              gvals=values_per_s_exposed(ref, k, p)))
    for k in ([] if quick else [2, 3, 4]):
        lane = tolerant_lane(ref, 0.02)
        cases.append(dict(name=f"{k}-bit unbiased, payload BER 0.02", family="bqs+ber", kind="bq", bits=k,
                          rounding="stochastic", ber=lane["ber_eol"], design_ber=0.02,
                          gvals=values_per_s_exposed(ref, k, 0.02)))
    cases += [
        dict(name="mx8, error-free", family="mx8", kind="legacy", link=BlockLinkErrors(),
             gvals=values_per_s_error_free(ref, 8.25)),
        dict(name="mx8, tiered lanes", family="mx8", kind="legacy", link=TieredBlockLink(0.0, tiered),
             gvals=ref["tiers"]["effective_gbps"] / 8.25),
    ]
    if not quick:
        cases.append(dict(name="mx8, tiered stress", family="mx8", kind="legacy",
                          link=TieredBlockLink(0.0, (1e-1,) * 5 + (1e-2,) + (1e-3,) * 2)))
        for p in (0.01, 0.05, 0.2):
            cases.append(dict(name=f"4-bit, sign BER {p:g}", family="sign", kind="bq", bits=4, ber=(0, 0, 0, p)))
        for p in (1e-4, 1e-3):
            cases.append(dict(name=f"4-bit, scale BER {p:g}", family="scale", kind="bq", bits=4, scale_ber=p))
    return cases


def make_channel(case, seed):
    rng = np.random.default_rng(seed + 10_000)
    kind = case["kind"]
    if kind == "ideal":
        return Ideal()
    if kind == "awgn":
        return Awgn(case["sdr"], rng)
    if kind == "bq":
        return BlockQuant(case["bits"], rng, elem_ber=case.get("ber", 0.0), scale_ber=case.get("scale_ber", 0.0),
                          rounding=case.get("rounding", "nearest"))
    return Legacy(case["link"], rng, case["name"])


def _run(job):
    case, seed, rounds = job
    warnings.filterwarnings("ignore")
    cfg = DilocoConfig(seed=seed, outer_rounds=rounds)
    ch = make_channel(case, seed)
    r = run_diloco(cfg, ch, Task(cfg.k_sites, seed=seed))
    tail = float(np.mean(r.loss_curve[-TAIL:])) if not r.diverged else float("nan")
    return case["name"], seed, tail, r.diverged, ch.sdr_db


def run(cases, seeds, rounds, procs):
    with Pool(procs) as pool:
        rows = pool.map(_run, [(c, s, rounds) for c in cases for s in seeds], chunksize=1)
    ref_loss = {s: t for n, s, t, d, q in rows if n == "fp32"}
    out = []
    for c in cases:
        mine = [(s, t, d, q) for n, s, t, d, q in rows if n == c["name"]]
        pen = [(t / ref_loss[s] - 1) * 100 for s, t, d, q in mine if not d]
        sdr = [q for s, t, d, q in mine if math.isfinite(q)]
        rec = {k: v for k, v in c.items() if k not in ("link", "kind")}
        rec.update(
            penalty_pct=float(np.mean(pen)) if pen else None,
            penalty_sem=float(np.std(pen, ddof=1) / math.sqrt(len(pen))) if len(pen) > 1 else None,
            penalty_median=float(np.median(pen)) if pen else None,
            diverged=sum(d for s, t, d, q in mine), runs=len(mine),
            sdr_db=float(np.mean(sdr)) if sdr else None,
        )
        out.append(rec)
    return out, ref_loss


# -------------------------------------------------------------------- figures
# Three hues plus grey: the most a scatter can carry and stay colour-blind safe.

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
CAP = 2000.0      # penalties above this are drawn at the top edge


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _percent_axis(ax, floor):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ax.set_yscale("log")
    ax.set_ylim(floor * 0.5, CAP * 1.4)
    ax.yaxis.set_major_locator(FixedLocator([1, 3, 10, 30, 100, 300, 1000]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"+{v:g} %"))
    ax.axhline(floor, color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=1)


def figures(res, link, floor):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def rows(*fams):
        return [r for r in res if r["family"] in fams and r["penalty_pct"] is not None]

    def y(r):                       # log axis: clamp to the measurable range
        return min(max(r["penalty_pct"], floor), CAP)

    def label(ax, r, text, dx=7, dy=5, **kw):
        ax.annotate(text, (r["sdr_db"] if kw.pop("on_sdr", False) else r["gvals"], y(r)), textcoords="offset points",
                    xytext=(dx, dy), fontsize=8.5, color=MUTED, **kw)

    marks = dict(ms=7.5, mec=SURFACE, mew=1.3, ls="none", zorder=3)
    noise = sorted(rows("awgn", "analog"), key=lambda r: r["sdr_db"])
    rs = link["symbol_rate_gbd"]

    # ---- Fig 1: penalty against the fidelity the update arrived with
    fig, ax = plt.subplots(figsize=(7.6, 4.7), facecolor=SURFACE)
    _style(ax)
    _percent_axis(ax, floor)
    ax.plot([r["sdr_db"] for r in noise], [y(r) for r in noise], "-", color=MUTED, lw=2, zorder=2,
            label="Added Gaussian noise (reference curve)")
    ax.plot([r["sdr_db"] for r in rows("bq")], [y(r) for r in rows("bq")], "o", color=BLUE,
            label="K-bit update, nearest rounding, no errors", **marks)
    ax.plot([r["sdr_db"] for r in rows("bqs")], [y(r) for r in rows("bqs")], "s", color=AQUA,
            label="K-bit update, unbiased rounding, no errors", **marks)
    errs = [r for r in rows("bq+ber", "bqs+ber", "sign", "mx8") if r["sdr_db"] is not None and r["sdr_db"] < 35]
    ax.plot([r["sdr_db"] for r in errs], [y(r) for r in errs], "D", color=ORANGE,
            label="Links that deliver bit errors (tiered mx8, uncoded lanes)", **marks)
    for r in rows("bq"):
        if r["bits"] <= 4:
            label(ax, r, f"{r['bits']}-bit", on_sdr=True)
    for r in rows("mx8"):
        if r["name"] == "mx8, tiered lanes":
            ax.annotate("tiered mx8", (r["sdr_db"], y(r)), xytext=(22.5, 2.6), fontsize=8.5, color=MUTED,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8, shrinkB=5))
    ax.text(-10.5, floor * 0.68, f"below ±{floor:.1f} % this test cannot tell links apart", ha="left", fontsize=8, color=MUTED)
    ax.set_xlim(-11, 35)
    ax.set_xlabel("Fidelity the update arrived with: signal-to-distortion ratio (dB)", color=INK)
    ax.set_ylabel("Extra final loss vs an ideal link", color=INK)
    ax.set_title("Loss follows update fidelity: bit errors act like noise of the same power", color=INK, fontsize=11, loc="left")
    ax.legend(fontsize=8, frameon=False, labelcolor=MUTED, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "fig_penalty_vs_sdr.png", dpi=170)
    plt.close(fig)

    # ---- Fig 2: penalty against link throughput, the comparison that decides the design
    fig, ax = plt.subplots(figsize=(7.6, 4.7), facecolor=SURFACE)
    _style(ax)
    _percent_axis(ax, floor)
    grid = np.linspace(1.0, noise[-1]["sdr_db"], 300)
    pen = np.exp(np.interp(grid, [r["sdr_db"] for r in noise], [math.log(y(r)) for r in noise]))
    lim = [limits.shannon_values_per_symbol(link["snr_eol_db"], s) * rs for s in grid]
    ax.plot(lim, pen, color=MUTED, lw=1.6, ls=(0, (5, 2)), zorder=2, label="Shannon limit for this link")
    bq = sorted(rows("bq"), key=lambda r: r["bits"])
    ax.plot([r["gvals"] for r in bq], [y(r) for r in bq], "-", color=BLUE, lw=1.2, alpha=0.5, zorder=2)
    ax.plot([r["gvals"] for r in bq], [y(r) for r in bq], "o", color=BLUE, label="K-bit update on a standard error-free link", **marks)
    exposed = [r for r in rows("bq+ber") if r.get("design_ber") == 0.01]
    ax.plot([r["gvals"] for r in exposed], [y(r) for r in exposed], "D", color=AQUA,
            label="K-bit update, payload on an uncoded lane (BER 0.01)", **marks)
    mx8 = [r for r in rows("mx8") if r.get("gvals")]
    ax.plot([r["gvals"] for r in mx8], [y(r) for r in mx8], "^", color=ORANGE, label="mx8 (8-bit): error-free and tiered lanes",
            **{**marks, "ms": 9})
    analog = rows("analog")
    ax.plot([r["gvals"] for r in analog], [y(r) for r in analog], "*", color=INK, label="Analog mapping, no bits (ideal receiver)",
            **{**marks, "ms": 14})
    for r in bq:
        if r["bits"] <= 4:
            label(ax, r, f"{r['bits']}-bit", dx=-8, dy=5, ha="right")
        elif r["bits"] == 5:
            label(ax, r, "5-bit", dx=0, dy=-15, ha="center")
    for r in mx8:
        tiered = "tiered" in r["name"]
        ax.annotate("tiered lanes" if tiered else "8-bit, today", (r["gvals"], y(r)), xytext=(104, 2.6) if tiered else (84, 1.25),
                    fontsize=8.5, color=MUTED, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8, shrinkB=5))
    ax.text(1450, floor * 0.68, f"below ±{floor:.1f} % this test cannot tell links apart", ha="right", fontsize=8, color=MUTED)
    ax.set_xscale("log")
    ax.set_xlim(78, 1500)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ax.xaxis.set_major_locator(FixedLocator([100, 200, 400, 800, 1400]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel(f"Billions of update values per second on one {rs:.0f} GBd wavelength "
                  f"({link['distance_km']:.0f} km, end-of-life SNR)", color=INK)
    ax.set_ylabel("Extra final loss vs an ideal link", color=INK)
    ax.set_title("Sending fewer bits beats tiered lanes; the limit is further right still", color=INK, fontsize=11, loc="left")
    ax.legend(fontsize=8, frameon=False, labelcolor=MUTED, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_penalty_vs_throughput.png", dpi=170)
    plt.close(fig)


def report(res, link, floor):
    print(f"reference link: {link['distance_km']:.0f} km SSMF, SNR {link['snr_bol_db']:.1f} dB (EOL {link['snr_eol_db']:.1f} dB), "
          f"error-free lane {link['error_free']['gbps']:.0f} Gb/s, noise floor ±{floor:.2f} %")
    print(f"{'case':38s} {'SDR dB':>7s} {'penalty %':>10s} {'±sem':>6s} {'div':>4s} {'Gval/s':>7s}")
    for r in res:
        sdr = f"{r['sdr_db']:7.1f}" if r["sdr_db"] is not None else "    inf"
        pen = f"{r['penalty_pct']:10.2f}" if r["penalty_pct"] is not None else "         -"
        sem = f"{r['penalty_sem']:6.2f}" if r["penalty_sem"] is not None else "     -"
        gv = f"{r['gvals']:7.0f}" if r.get("gvals") else "      -"
        print(f"{r['name']:38s} {sdr} {pen} {sem} {r['diverged']:>2d}/{r['runs']} {gv}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--replot", action="store_true", help="redraw the figures from results/noise_budget/toy.json")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--procs", type=int, default=min(4, os.cpu_count() or 1))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / ("toy_quick.json" if a.quick else "toy.json")
    if a.replot:
        saved = json.loads(path.read_text())
        figures(saved["cases"], saved["meta"]["link"], saved["meta"]["noise_floor_pct"])
        return report(saved["cases"], saved["meta"]["link"], saved["meta"]["noise_floor_pct"])
    ref = reference_link()
    seeds = list(range(2 if a.quick else a.seeds))
    rounds = 10 if a.quick else a.rounds
    res, ref_loss = run(build_cases(ref, a.quick), seeds, rounds, a.procs)
    # Noise floor: twice the standard error of links that are lossless in practice (SDR >= 25 dB).
    sems = [r["penalty_sem"] for r in res if r["penalty_sem"] is not None and r["family"] in ("bq", "awgn")
            and (r["sdr_db"] or 0) >= 25]
    floor = float(2 * np.mean(sems)) if sems else 1.0
    link = {k: v for k, v in ref.items() if k not in ("ls", "tiers")}
    link["tiered_effective_gbps"] = ref["tiers"]["effective_gbps"]
    meta = {"seeds": seeds, "outer_rounds": rounds, "tail_rounds": TAIL, "noise_floor_pct": floor,
            "fp32_final_loss": ref_loss, "link": link}
    path.write_text(json.dumps({"meta": meta, "cases": res}, indent=1, default=float))
    if not a.quick:
        figures(res, link, floor)
    report(res, link, floor)


if __name__ == "__main__":
    main()

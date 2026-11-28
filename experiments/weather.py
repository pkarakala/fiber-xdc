"""How much link downtime can training take, and how much SNR margin does that buy back?

Part 1: each site's link to the hub is cut a given fraction of the time, in short
or long outages. A cut-off site sits the round out and is resynced on return.

Part 2: a 1000 km link whose SNR drifts. A conventional error-free lane is
provisioned with less and less margin: it carries more, and drops out more often.

    python3 experiments/weather.py            # ~10 min on 4 CPU cores
    python3 experiments/weather.py --quick    # smoke test
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import warnings
from multiprocessing import Pool
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xdc.diloco import DilocoConfig, Task, run_diloco
from xdc.optics import SSMF, LineSystem
from xdc.weather import Weather, threshold_lane, weather_schedule

OUT = Path(__file__).resolve().parents[1] / "results"
GRAY, TEAL, PURPLE, ORANGE = "#667085", "#0e9384", "#7a5af8", "#dc6803"

DOWNTIME = [0.02, 0.05, 0.1, 0.2, 0.4, 0.6]
OUTAGE_LEN = [(1, "short outages (about 1 round)", TEAL), (8, "long outages (about 8 rounds)", PURPLE)]
MARGINS = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0]
SKIES = [(0.5, "calm link: drift 0.5 dB", TEAL), (1.0, "rough link: drift 1 dB", ORANGE)]
DIPS = dict(dip_rate=0.02, dip_mean_db=2.0, drift_tau_rounds=10.0)


def _run(job):
    name, weather, lane, seed, rounds = job
    warnings.filterwarnings("ignore")
    cfg = DilocoConfig(seed=seed, outer_rounds=rounds)
    sched = None if weather is None else weather_schedule(weather, rounds, cfg.k_sites, seed, lane)
    r = run_diloco(cfg, sched, Task(cfg.k_sites, seed=seed))
    missed = r.rounds_missed / (rounds * cfg.k_sites)
    return name, seed, r.final_loss, r.diverged, missed, r.resyncs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    seeds = [0, 1] if a.quick else list(range(8))
    rounds = 20 if a.quick else 80
    ls = LineSystem(fiber=SSMF, distance_km=1000)
    lanes = {m: threshold_lane(ls, m) for m in MARGINS}
    cases = {"always up": (None, None)}
    for q in DOWNTIME:
        for length, _, _ in OUTAGE_LEN:
            cases[f"down|{q:g}|{length}"] = (Weather(drift_sigma_db=0, unavailability=q, outage_mean_rounds=length), None)
    for sigma, _, _ in SKIES:
        for m in MARGINS:
            cases[f"margin|{sigma:g}|{m:g}"] = (Weather(drift_sigma_db=sigma, **DIPS), lanes[m])
    with Pool(min(4, os.cpu_count() or 1)) as pool:
        rows = pool.map(_run, [(n, w, l, s, rounds) for n, (w, l) in cases.items() for s in seeds], chunksize=1)
    got = {(n, s): (l, d, m, rs) for n, s, l, d, m, rs in rows}

    def summarize(name):
        ok = [s for s in seeds if not got[name, s][1]]
        pen = [(got[name, s][0] / got["always up", s][0] - 1) * 100 for s in ok]
        return {"extra_loss_pct_mean": float(np.mean(pen)) if pen else None,
                "extra_loss_pct_se": float(np.std(pen, ddof=1) / np.sqrt(len(pen))) if len(pen) > 1 else None,
                "per_seed_pct": pen, "diverged": len(seeds) - len(ok), "runs": len(seeds),
                "rounds_missed_frac": float(np.mean([got[name, s][2] for s in seeds])),
                "resyncs_per_run": float(np.mean([got[name, s][3] for s in seeds]))}

    res = {"config": {"seeds": seeds, "outer_rounds": rounds, "link": "1000 km SSMF", "nominal_snr_db": lanes[0.0].nominal_snr_db,
                      "dips": DIPS}, "downtime": {}, "margin": {}}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for length, label, color in OUTAGE_LEN:
        rs = [summarize(f"down|{q:g}|{length}") for q in DOWNTIME]
        res["downtime"][str(length)] = dict(zip([f"{q:g}" for q in DOWNTIME], rs))
        x = [r["rounds_missed_frac"] * 100 for r in rs]
        ax1.errorbar(x, [r["extra_loss_pct_mean"] for r in rs], yerr=[r["extra_loss_pct_se"] or 0 for r in rs],
                     fmt="o-", color=color, capsize=3, label=label)
    ax1.axhline(1, color="k", ls="--", lw=.8); ax1.text(0.5, 1.15, "1 % budget", fontsize=8)
    ax1.set_xlabel("Share of rounds a site's link was down (%)")
    ax1.set_ylabel("Extra final loss vs always-up link (%)")
    ax1.set_title("How much downtime training tolerates", fontsize=10)
    ax1.legend(fontsize=8); ax1.grid(alpha=.3)

    base = lanes[3.0].gbps
    ax2.bar(range(len(MARGINS)), [(lanes[m].gbps / base - 1) * 100 for m in MARGINS], color="#e4e7ec", width=.6, zorder=1)
    for i, m in enumerate(MARGINS):
        ax2.text(i, (lanes[m].gbps / base - 1) * 100 + (1 if lanes[m].gbps >= base else -3.2), f"{lanes[m].gbps:.0f} Gb/s", ha="center", fontsize=8, color=GRAY)
    ax2.set_ylabel("Payload rate vs 3 dB margin (%)  [bars]")
    ax2.set_xticks(range(len(MARGINS)), [f"{m:g}" for m in MARGINS])
    ax2.set_xlabel("Provisioned SNR margin (dB)")
    ax2.axhline(0, color=GRAY, lw=.6)
    axr = ax2.twinx()
    for sigma, label, color in SKIES:
        rs = [summarize(f"margin|{sigma:g}|{m:g}") for m in MARGINS]
        for m, r in zip(MARGINS, rs):
            r.update(format=lanes[m].fmt, gbps=lanes[m].gbps, true_margin_db=lanes[m].true_margin_db)
        res["margin"][f"{sigma:g}"] = dict(zip([f"{m:g}" for m in MARGINS], rs))
        axr.errorbar(range(len(MARGINS)), [r["extra_loss_pct_mean"] for r in rs], yerr=[r["extra_loss_pct_se"] or 0 for r in rs],
                     fmt="o-", color=color, capsize=3, label=label, zorder=3)
        for i, r in enumerate(rs):
            if r["rounds_missed_frac"] >= 0.005:
                axr.annotate(f"{r['rounds_missed_frac'] * 100:.0f} % down", (i, r["extra_loss_pct_mean"]), textcoords="offset points",
                             xytext=(6, 6), fontsize=7, color=color)
    axr.axhline(1, color="k", ls="--", lw=.8)
    axr.set_ylabel("Extra final loss (%)  [lines]")
    axr.legend(fontsize=8, loc="upper right")
    ax2.set_title("Less margin: more capacity, more dropouts (1000 km SSMF)", fontsize=10)
    fig.suptitle(f"A link that changes over time (toy task, DiLoCo over 4 sites, {rounds} rounds, {len(seeds)} seeds)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    OUT.mkdir(exist_ok=True)
    suffix = "_quick" if a.quick else ""
    fig.savefig(OUT / f"fig6_link_weather{suffix}.png", dpi=160); plt.close(fig)
    (OUT / f"weather_results{suffix}.json").write_text(json.dumps(res, indent=1))
    for k, g in res["downtime"].items():
        for q, r in g.items():
            print(f"outage~{k} target {q}: missed {r['rounds_missed_frac']:.3f} extra {r['extra_loss_pct_mean']:.2f} +- {r['extra_loss_pct_se']:.2f} div {r['diverged']}")
    for k, g in res["margin"].items():
        for m, r in g.items():
            print(f"sigma {k} margin {m} ({r['format']}, {r['gbps']:.0f}G, true {r['true_margin_db']:.2f} dB): missed {r['rounds_missed_frac']:.3f} "
                  f"extra {r['extra_loss_pct_mean']:.2f} +- {r['extra_loss_pct_se']:.2f} div {r['diverged']}")


if __name__ == "__main__":
    main()

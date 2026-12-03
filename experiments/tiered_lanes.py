"""The original tiered-lane experiments (per-bit tolerance, lane design, degradation). Writes results/ (JSON + PNG).

    python3 experiments/tiered_lanes.py            # full run, ~4-6 min on 4 CPU cores
    python3 experiments/tiered_lanes.py --quick    # smoke test, < 1 min
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import warnings
from collections import defaultdict
from multiprocessing import Pool
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xdc import transport as T
from xdc.diloco import DilocoConfig, Task, run_diloco
from xdc.optics import HCF, SSMF, LineSystem, best_lane, hybrid_menu, hybrid_ber, optimum_snr, post_fec_ber, SD_FEC, HD_FEC, NO_FEC
from xdc.planner import MX8_TIERS, Workload, compute_utilization, design_tiers
from xdc.transport import BitPlaneSplit, BlockLinkErrors, BlockSplit, LinkErrors, TieredBlockLink

OUT = Path(__file__).resolve().parents[1] / "results"
BIT_NAMES = ["mag b0 (LSB)", "mag b1", "mag b2", "mag b3", "mag b4", "mag b5", "mag b6 (MSB)", "sign"]
GRAY, TEAL, PURPLE, ORANGE, RED = "#667085", "#0e9384", "#7a5af8", "#dc6803", "#d92d20"


def _run(job):
    name, link, seed, rounds = job
    warnings.filterwarnings("ignore")
    cfg = DilocoConfig(seed=seed, outer_rounds=rounds)
    r = run_diloco(cfg, link, Task(cfg.k_sites, seed=seed))
    return name, seed, r.final_loss, r.diverged, r.loss_curve


def run_cases(pool, cases, seeds, rounds):
    rows = pool.map(_run, [(n, l, s, rounds) for n, l in cases for s in seeds])
    ref = {s: l for n, s, l, d, c in rows if n == "fp32"}
    agg = defaultdict(lambda: {"pen": [], "div": 0, "curve": None})
    for n, s, l, d, c in rows:
        a = agg[n]
        a["div"] += int(d)
        if not d:
            a["pen"].append((l / ref[s] - 1) * 100)
        if s == seeds[0]:
            a["curve"] = c
    return {n: {"penalty_pct": float(np.mean(a["pen"])) if a["pen"] else None,
                "penalty_std": float(np.std(a["pen"])) if a["pen"] else None,
                "diverged": a["div"], "runs": len(seeds), "curve": a["curve"]} for n, a in agg.items()}


# --------------------------------------------------------------- experiments

def exp0_per_bit(pool, seeds, rounds):
    """Expose one mx8 element bit position at a time: how much BER can it take?"""
    bers = [1e-3, 1e-2, 1e-1]
    cases = [("fp32", None), ("mx8 clean", BlockLinkErrors())]
    for j in range(8):
        for b in bers:
            e = [0.0] * 8; e[j] = b
            cases.append((f"bit{j}@{b:g}", TieredBlockLink(0.0, tuple(e))))
    s = run_cases(pool, cases, seeds, rounds)
    base = s["mx8 clean"]["penalty_pct"]
    table = {BIT_NAMES[j]: {f"{b:g}": s[f"bit{j}@{b:g}"]["penalty_pct"] - base for b in bers} for j in range(8)}
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(8)
    for k, (b, c) in enumerate(zip(bers, (TEAL, ORANGE, RED))):
        ax.bar(x + (k - 1) * 0.27, [table[BIT_NAMES[j]][f"{b:g}"] for j in range(8)], 0.27, color=c, label=f"BER {b:g}")
    ax.axhline(1, color="k", ls="--", lw=.8, label="1 % budget")
    ax.set_xticks(x, BIT_NAMES, rotation=30, fontsize=8)
    ax.set_ylabel("Extra final loss vs error-free mx8 (%)")
    ax.set_title("Each bit's error tolerance (only that bit position exposed)")
    ax.legend(fontsize=8); ax.grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(OUT / "fig1_per_bit_tolerance.png", dpi=160); plt.close(fig)
    return {"mx8_quantization_penalty_pct": base, "per_bit_extra_penalty_pct": table}


def exp1_why_unequal(pool, seeds, rounds):
    """Equal protection vs significance-aware protection, end to end."""
    cases = [("fp32", None), ("mx8 clean", BlockLinkErrors())]
    for b in (1e-7, 1e-6, 1e-5):
        cases.append((f"bf16 equal @ {b:g}", LinkErrors(b, 0, None)))
        cases.append((f"mx8 equal @ {b:g}", BlockLinkErrors(b, b, BlockSplit(32, 8))))
    for b in (1e-3, 1e-2, 1e-1):
        cases.append((f"bf16 sign+exp protected @ {b:g}", LinkErrors(0, b, BitPlaneSplit(0))))
    return run_cases(pool, cases, seeds, rounds)


def exp2_tiers(pool, seeds, rounds):
    """Design the lanes per distance, then *verify* each design by training
    through its worst-case (end-of-life) BERs."""
    designs, cases = [], [("fp32", None), ("mx8 clean", BlockLinkErrors())]
    for fib in (SSMF, HCF):
        for d in (80, 300, 600, 1000, 1500, 2500, 4000):
            ls = LineSystem(fiber=fib, distance_km=d)
            r = design_tiers(ls)
            ber = {l["tier"]: l["ber_eol"] if l["tolerated_ber"] else 0.0 for l in r["lanes"]}
            elem = tuple([ber["LSBs"]] * 5 + [ber["mid"]] + [ber["sign+MSB"]] * 2)
            key = f"{fib.name[:4]} {d} km"
            cases.append((key, TieredBlockLink(0.0, elem)))
            designs.append({"fiber": fib.name, "km": d, "key": key, "snr_db": round(10 * np.log10(optimum_snr(ls)[0]), 2),
                            "latency_ms": round(ls.latency_ms, 2), "n_channels": ls.n_channels,
                            "conventional": r["conventional"], "lanes": r["lanes"],
                            "effective_gbps": r["effective_gbps"], "gain": r["gain"],
                            "pair_tbps_conv": ls.n_channels * r["conventional"]["gbps"] / 1e3,
                            "pair_tbps_codesign": ls.n_channels * r["effective_gbps"] / 1e3})
    s = run_cases(pool, cases, seeds, rounds)
    base = s["mx8 clean"]["penalty_pct"]
    for d in designs:
        d["verified_extra_penalty_pct"] = s[d["key"]]["penalty_pct"] - base if s[d["key"]]["penalty_pct"] is not None else None
        d["verified_diverged"] = s[d["key"]]["diverged"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for fib, ls_ in (("SSMF (G.652)", "-"), ("Hollow-core (DNANF)", "--")):
        r = [x for x in designs if x["fiber"] == fib]
        ax.plot([x["km"] for x in r], [x["pair_tbps_conv"] for x in r], "o" + ls_, color=GRAY, label=f"{fib}: conventional")
        ax.plot([x["km"] for x in r], [x["pair_tbps_codesign"] for x in r], "o" + ls_, color=TEAL, label=f"{fib}: significance-aware")
    ax.set_xscale("log"); ax.set_xlabel("Inter-site distance (km)")
    ax.set_ylabel("Training payload per fiber pair, C-band (Tb/s)")
    ax.set_title("Effective capacity for training updates (end-of-life design)")
    ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / "fig2_capacity_vs_distance.png", dpi=160); plt.close(fig)
    return {"designs": designs, "mx8_quantization_penalty_pct": base}


def exp3_degradation(pool, seeds, rounds):
    """1000 km SSMF: an unplanned SNR loss beyond the provisioned margin."""
    ls = LineSystem(fiber=SSMF, distance_km=1000)
    r = design_tiers(ls)
    snr0 = optimum_snr(ls)[0]
    menu = {n: (m, w) for n, _, m, w in hybrid_menu()}
    fecs = {f.name: f for f in (SD_FEC, HD_FEC, NO_FEC)}

    def lane_ber(lane, loss_db):
        m, w = menu[lane["format"]]
        return post_fec_ber(hybrid_ber(m, w, snr0 / 10 ** (loss_db / 10)), fecs[lane["fec"]])

    rows, cases = [], [("fp32", None), ("mx8 clean", BlockLinkErrors())]
    lanes = {l["tier"]: l for l in r["lanes"]}
    for loss in np.arange(0, 8.01, 0.5):
        b = {k: lane_ber(l, loss) for k, l in lanes.items()}
        rows.append({"snr_loss_db": float(loss), "conventional_ber": lane_ber(r["conventional"], loss), **{f"{k}_ber": v for k, v in b.items()}})
        if loss in (3.0, 4.0, 5.0, 6.0, 8.0):
            elem = tuple([min(b["LSBs"], .5)] * 5 + [min(b["mid"], .5)] + [min(b["sign+MSB"], .5)] * 2)
            cases.append((f"loss {loss:g} dB", TieredBlockLink(min(b["scale"], .5), elem)))
    s = run_cases(pool, cases, seeds, rounds)
    base = s["mx8 clean"]["penalty_pct"]
    train = {k: {"extra_penalty_pct": (v["penalty_pct"] - base) if v["penalty_pct"] is not None else None, "diverged": v["diverged"]}
             for k, v in s.items() if k.startswith("loss")}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = [q["snr_loss_db"] for q in rows]
    ax.semilogy(x, [max(q["conventional_ber"], 1e-15) for q in rows], color=GRAY, lw=2.5, label="Conventional lane (all bits, error-free design)")
    for k, c in (("scale", "#101828"), ("sign+MSB", PURPLE), ("mid", ORANGE), ("LSBs", TEAL)):
        ax.semilogy(x, [max(q[f"{k}_ber"], 1e-15) for q in rows], color=c, label=f"Tiered lane: {k}", ls=":" if k == "scale" else "-")
    ax.axvline(3.0, color="k", lw=.8); ax.text(3.08, 1e-9, "provisioned\nmargin (3 dB)", fontsize=8)
    ax.set_xlabel("SNR loss vs. beginning of life (dB), 1000 km SSMF")
    ax.set_ylabel("Delivered (post-FEC) BER"); ax.set_ylim(1e-16, 1)
    ax.set_title("Past the margin: conventional link drops, tolerant lanes degrade")
    ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / "fig3_graceful_degradation.png", dpi=160); plt.close(fig)
    return {"ber_vs_loss": rows, "training_beyond_margin": train}


def exp4_utilization(designs):
    """400B-param model, 4 sites on a 1000 km ring: utilization vs lit wavelengths.

    With DiLoCo a full C-band fiber pair is far more than one sync needs, so the
    scarce resource is lit wavelengths (transceivers), not fiber."""
    d = next(x for x in designs if x["fiber"].startswith("SSMF") and x["km"] == 1000)
    rtt = 2 * d["latency_ms"]
    waves = [1, 2, 4, 8, 16, 32]
    out = []
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for H, ls_ in ((1, "-"), (10, "--")):
        w = Workload(params_b=400, bytes_per_param=8.25 / 8, step_time_s=6.0, inner_steps=H, n_sites=4)
        for mode, gbps, c in (("conventional", d["conventional"]["gbps"], GRAY), ("significance-aware", d["effective_gbps"], TEAL)):
            u = [compute_utilization(w, gbps * n / 1e3, rtt) for n in waves]
            out.append({"H": H, "mode": mode, "wavelengths": waves, "utilization": u})
            ax.plot(waves, [v * 100 for v in u], "o" + ls_, color=c, label=f"{mode}, sync every {H} step{'s' if H > 1 else ''}")
    ax.set_xscale("log", base=2); ax.set_xlabel("Lit 800G-class wavelengths per inter-site link")
    ax.set_ylabel("Accelerator compute utilization (%)")
    ax.set_title("400B model, 4 sites, 1000 km ring")
    ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / "fig4_utilization.png", dpi=160); plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    seeds = [0] if a.quick else [0, 1, 2, 3]
    rounds = 10 if a.quick else 40
    with Pool(min(4, os.cpu_count() or 1)) as pool:
        res = {"config": {"seeds": seeds, "outer_rounds": rounds, "tiers": MX8_TIERS}}
        res["exp0_per_bit"] = exp0_per_bit(pool, seeds, rounds); print("exp0 done", flush=True)
        res["exp1_equal_vs_unequal"] = exp1_why_unequal(pool, seeds, rounds); print("exp1 done", flush=True)
        res["exp2_tiers"] = exp2_tiers(pool, seeds, rounds); print("exp2 done", flush=True)
        res["exp3_degradation"] = exp3_degradation(pool, seeds, rounds); print("exp3 done", flush=True)
    res["exp4_utilization"] = exp4_utilization(res["exp2_tiers"]["designs"])
    for v in res["exp1_equal_vs_unequal"].values():
        v.pop("curve", None)
    # --quick must not overwrite the committed full-run data
    (OUT / ("results_quick.json" if a.quick else "results.json")).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["exp0_per_bit"], indent=1))
    for k, v in res["exp1_equal_vs_unequal"].items():
        print(f"{k:34s} pen={v['penalty_pct']} div={v['diverged']}/{v['runs']}")
    for d in res["exp2_tiers"]["designs"]:
        print(d["key"], d["conventional"]["format"], round(d["conventional"]["gbps"]), "->", round(d["effective_gbps"]),
              f"x{d['gain']:.2f}", "verified extra pen", d["verified_extra_penalty_pct"], "div", d["verified_diverged"])
    print(json.dumps(res["exp3_degradation"]["training_beyond_margin"], indent=1))


if __name__ == "__main__":
    main()

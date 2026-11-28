"""Does training care whether link errors are scattered or bursty?

Every case delivers the same long-run average bit-error rate to the same bits.
Only the clustering changes: independent flips, garbage bursts of growing
length (receiver lost the signal), or uncorrected FEC frames.

    python3 experiments/bursts.py            # ~10 min on 4 CPU cores
    python3 experiments/bursts.py --quick    # smoke test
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
from xdc.transport import BlockLinkErrors, BlockSplit, Burst, LinkErrors, TieredBlockLink

OUT = Path(__file__).resolve().parents[1] / "results"
GRAY, TEAL, PURPLE, ORANGE, RED = "#667085", "#0e9384", "#7a5af8", "#dc6803", "#d92d20"

FEC_FRAME = Burst(5440, 4e-3, geometric=False)   # one uncorrected RS(544,514) codeword
SHAPES = [("scattered", None, GRAY),
          ("burst 64 b", Burst(64), TEAL),
          ("burst 1 kb", Burst(1024), PURPLE),
          ("burst 16 kb", Burst(16384), ORANGE),
          ("FEC frame", FEC_FRAME, RED)]

# (group title, exposed bits per value, average BERs, how to build the link for a given BER and burst shape)
GROUPS = [
    ("mx8: all 8 element bits exposed", 8.0, [1e-3, 1e-2, 3e-2],
     lambda b, s: TieredBlockLink(0.0, (b,) * 8, burst=s)),
    ("mx8: only the 5 low bits exposed", 5.0, [1e-2, 1e-1],
     lambda b, s: TieredBlockLink(0.0, (b,) * 5 + (0.0,) * 3, burst=s)),
    ("mx8: only the block scales exposed", 8 / 32, [1e-4, 1e-3, 1e-2],
     lambda b, s: TieredBlockLink(b, (0.0,) * 8, burst=s)),
    ("bf16: all 16 bits exposed", 16.0, [1e-6, 1e-5, 1e-4],
     lambda b, s: LinkErrors(b, 0.0, None, burst=s)),
]


def _run(job):
    name, link, seed, rounds = job
    warnings.filterwarnings("ignore")
    cfg = DilocoConfig(seed=seed, outer_rounds=rounds)
    r = run_diloco(cfg, link, Task(cfg.k_sites, seed=seed), one_stream=True)
    return name, seed, r.final_loss, r.diverged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    seeds = [0, 1] if a.quick else list(range(8))
    rounds = 10 if a.quick else 40
    cases = {"fp32": None, "mx8 clean": BlockLinkErrors(), "bf16 clean": LinkErrors(0, 0, None)}
    for title, _, bers, make in GROUPS:
        for b in bers:
            for sname, shape, _ in SHAPES:
                if shape is not None and b > shape.density:
                    continue
                cases[f"{title}|{b:g}|{sname}"] = make(b, shape)
    with Pool(min(4, os.cpu_count() or 1)) as pool:
        rows = pool.map(_run, [(n, l, s, rounds) for n, l in cases.items() for s in seeds], chunksize=1)
    loss = {(n, s): (l, d) for n, s, l, d in rows}

    def summarize(name, ref):
        pen = [(loss[name, s][0] / loss[ref, s][0] - 1) * 100 for s in seeds if not loss[name, s][1]]
        return {"extra_loss_pct_median": float(np.median(pen)) if pen else None,
                "extra_loss_pct_mean": float(np.mean(pen)) if pen else None,
                "extra_loss_pct_worst": float(np.max(pen)) if pen else None,
                "per_seed_pct": pen, "diverged": sum(loss[name, s][1] for s in seeds), "runs": len(seeds)}

    res = {"config": {"seeds": seeds, "outer_rounds": rounds, "one_stream": True,
                      "shapes": {n: (None if s is None else vars(s)) for n, s, _ in SHAPES}},
           "baselines": {"mx8 clean vs fp32": summarize("mx8 clean", "fp32"),
                         "bf16 clean vs fp32": summarize("bf16 clean", "fp32")},
           "groups": {}}
    fig, axes = plt.subplots(1, len(GROUPS), figsize=(4.3 * len(GROUPS), 4.2))
    n_values = sum(t.size for t in __import__('xdc.diloco', fromlist=['init_params']).init_params(np.random.default_rng(0)))
    sends = rounds * DilocoConfig().k_sites * 2
    for ax, (title, bits_per_value, bers, _) in zip(axes, GROUPS):
        ref = "bf16 clean" if title.startswith("bf16") else "mx8 clean"
        g = res["groups"][title] = {}
        width = 0.8 / len(SHAPES)
        for k, (sname, shape, color) in enumerate(SHAPES):
            for i, b in enumerate(bers):
                name = f"{title}|{b:g}|{sname}"
                if name not in cases:
                    continue
                r = g.setdefault(f"{b:g}", {})[sname] = summarize(name, ref)
                # how many error events one run sees; below ~3 the cell is mostly luck
                per_event = 1.0 if shape is None else shape.mean_bits * shape.density
                r["expected_events_per_run"] = n_values * bits_per_value * sends * b / per_event
                rare = r["expected_events_per_run"] < 3
                x = i + (k - (len(SHAPES) - 1) / 2) * width
                if r["per_seed_pct"]:
                    v = np.maximum(r["per_seed_pct"], 0.03)
                    ax.plot([x] * len(v), v, "o", ms=3.5, color=color, alpha=.75,
                            mfc="none" if rare else color, label=sname if i == 0 and not rare else None)
                    if not rare:
                        ax.plot([x - width * .35, x + width * .35], [max(r["extra_loss_pct_median"], 0.03)] * 2, color=color, lw=2)
                if r["diverged"]:
                    ax.text(x, 2e4, f"{r['diverged']}/{r['runs']}\ndiverged", ha="center", va="top", fontsize=6.5, color=color)
        ax.set_yscale("log"); ax.set_ylim(0.03, 3e4)
        ax.axhline(1, color="k", ls="--", lw=.8)
        ax.set_xticks(range(len(bers)), [f"{b:g}" for b in bers])
        ax.set_xlabel("Average bit-error rate on the exposed bits")
        ax.set_title(title, fontsize=10); ax.grid(alpha=.3, axis="y")
    axes[0].set_ylabel("Extra final loss vs error-free link (%)\n(dots: seeds, bar: median, dashed: 1 % budget)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(SHAPES), fontsize=8, frameon=False,
               title="hollow dots: fewer than 3 bursts expected per run, too rare to judge on this small model", title_fontsize=7.5)
    fig.suptitle("Same average error rate, different clustering (toy task, DiLoCo over 4 sites)", fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    OUT.mkdir(exist_ok=True)
    suffix = "_quick" if a.quick else ""
    fig.savefig(OUT / f"fig5_burst_vs_scattered{suffix}.png", dpi=160); plt.close(fig)
    (OUT / f"burst_results{suffix}.json").write_text(json.dumps(res, indent=1))
    for title, g in res["groups"].items():
        print(title)
        for b, shapes in g.items():
            print("  BER", b, " | ".join(f"{n}: med {r['extra_loss_pct_median'] if r['extra_loss_pct_median'] is None else round(r['extra_loss_pct_median'], 2)} "
                                         f"worst {r['extra_loss_pct_worst'] if r['extra_loss_pct_worst'] is None else round(r['extra_loss_pct_worst'], 1)} div {r['diverged']} ev {r['expected_events_per_run']:.1f}"
                                         for n, r in shapes.items()))


if __name__ == "__main__":
    main()

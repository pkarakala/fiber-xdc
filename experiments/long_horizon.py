"""Do link errors accumulate? The same links at 40, 160 and 640 sync rounds.

    python3 experiments/long_horizon.py                 # both sets, ~45 min on 4 cores
    python3 experiments/long_horizon.py --set tracked --seeds 4 --horizons 160 640

Downlink distortion lands in each site's replica and is never removed, so the
replicas random-walk away from the hub's parameters. A 30 or 40 round test
cannot see that. Two fixes are compared:

  * resync: resend exact parameters every 10 rounds (works for any link, costs link time);
  * tracked: the hub applies the update as the sites will decode it. Free, but
    only possible when the distortion is known to the sender, i.e. quantization
    on an error-free lane. Random link errors cannot be tracked.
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

from studies.noise_budget import TAIL, build_cases, make_channel, reference_link
from xdc.diloco import DilocoConfig, Task, run_diloco

OUT = Path(__file__).resolve().parents[1] / "results" / "noise_budget"
# (link, resync_every, track_downlink)
SETS = {
    "drift": [("mx8, error-free", 0, False), ("mx8, tiered lanes", 0, False), ("4-bit, error-free", 0, False),
              ("mx8, tiered lanes", 10, False)],
    "tracked": [("5-bit, error-free", 0, False), ("5-bit, error-free", 0, True), ("4-bit, error-free", 0, True)],
}


def label(name, resync, tracked):
    return name + (" + resync every 10" if resync else "") + (" + tracked downlink" if tracked else "")


def _run(job):
    case, seed, rounds, resync, tracked = job
    warnings.filterwarnings("ignore")
    cfg = DilocoConfig(seed=seed, outer_rounds=rounds)
    ch = make_channel(case, seed)
    r = run_diloco(cfg, ch, Task(cfg.k_sites, seed=seed), resync_every=resync, track_downlink=tracked)
    tail = float(np.mean(r.loss_curve[-TAIL:])) if not r.diverged else float("nan")
    return label(case["name"], resync, tracked), seed, rounds, tail, float(r.drift[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=[*SETS, "all"], default="all")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--horizons", type=int, nargs="+", default=[40, 160, 640])
    ap.add_argument("--procs", type=int, default=min(4, os.cpu_count() or 1))
    a = ap.parse_args()
    configs = [c for k, v in SETS.items() if a.set in (k, "all") for c in v]
    cases = {c["name"]: c for c in build_cases(reference_link(), quick=False)}
    jobs = [(cases[n], s, h, rs, tr) for h in a.horizons for n, rs, tr in [("fp32", 0, False)] + configs
            for s in range(a.seeds)]
    with Pool(a.procs) as pool:
        rows = pool.map(_run, sorted(jobs, key=lambda j: -j[2]), chunksize=1)
    ref = {(s, h): t for n, s, h, t, d in rows if n == "fp32"}
    path = OUT / "long_horizon.json"
    saved = {(r["link"], r["rounds"]): r for r in json.loads(path.read_text())["rows"]} if path.exists() else {}
    print(f"{'link':42s} {'rounds':>6s} {'penalty %':>10s} {'±sem':>6s} {'drift %':>8s} {'seeds':>5s}")
    for h in a.horizons:
        for cfg in configs:
            name = label(*cfg)
            mine = [(s, t, d) for n, s, hh, t, d in rows if n == name and hh == h]
            pen = [(t / ref[(s, h)] - 1) * 100 for s, t, d in mine if math.isfinite(t)]
            rec = dict(link=name, rounds=h, penalty_pct=float(np.mean(pen)),
                       penalty_sem=float(np.std(pen, ddof=1) / math.sqrt(len(pen))),
                       drift_pct=float(np.mean([d for s, t, d in mine]) * 100), seeds=len(mine))
            saved[(name, h)] = rec
            print(f"{name:42s} {h:6d} {rec['penalty_pct']:10.2f} {rec['penalty_sem']:6.2f} {rec['drift_pct']:8.2f} {len(mine):5d}")
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"rows": sorted(saved.values(), key=lambda r: (r["link"], r["rounds"]))}, indent=1))


if __name__ == "__main__":
    main()

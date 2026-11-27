"""Draw the figures of the report from result files. Seconds, no training.

    python3 paper/make_figures.py

Reads results/ (on main) and paper/data/ (copies of result files that live on
branches not yet merged when the draft was written; see paper/README.md).
Writes paper/figures/*.pdf and prints the numbers quoted in the text.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "paper" / "data"
OUT = ROOT / "paper" / "figures"
BLUE, ORANGE, GREEN, GREY, INK = "#1f6fd0", "#e2622a", "#0a9a78", "#777777", "#111111"
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365}

plt.rcParams.update({
    "font.size": 8, "font.family": "serif", "mathtext.fontset": "cm",
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
    "legend.fontsize": 7, "pdf.fonttype": 42, "axes.titlesize": 8.5,
})


def load(p):
    return json.loads(Path(p).read_text())


def fig_budget():
    toy = load(ROOT / "results/noise_budget/toy.json")["cases"]
    budget = load(ROOT / "results/link_budget/budget.json")
    s410 = load(DATA / "hf_410m_summary.json")
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.35))

    # (a) loss penalty against the fidelity the update arrived with
    a = ax[0]
    noise = sorted([c for c in toy if c["family"] == "awgn" and c["sdr"] >= 0], key=lambda c: c["sdr_db"])
    a.errorbar([c["sdr_db"] for c in noise], [c["penalty_pct"] for c in noise], [c["penalty_sem"] for c in noise],
               color=GREY, lw=1, marker="o", ms=2.5, capsize=1.5, label="added Gaussian noise")
    bq = [c for c in toy if c["family"] == "bq" and c["bits"] >= 2]
    a.errorbar([c["sdr_db"] for c in bq], [c["penalty_pct"] for c in bq], [c["penalty_sem"] for c in bq],
               color=BLUE, ls="none", marker="s", ms=3.2, capsize=1.5, label="$K$-bit, error-free")
    for c in bq:
        a.annotate(str(c["bits"]), (c["sdr_db"], c["penalty_pct"]), xytext=(3, 3), textcoords="offset points",
                   fontsize=6.5, color=BLUE)
    be = [c for c in toy if c["family"] in ("bq+ber", "sign")]
    a.errorbar([c["sdr_db"] for c in be], [c["penalty_pct"] for c in be], [c["penalty_sem"] for c in be],
               color=ORANGE, ls="none", marker="x", ms=3, capsize=0, lw=0.7, label="$K$-bit with bit errors")
    tl = [c for c in toy if c["name"] in ("mx8, tiered lanes", "mx8, tiered stress")]
    a.errorbar([c["sdr_db"] for c in tl], [c["penalty_pct"] for c in tl], [c["penalty_sem"] for c in tl],
               color=GREEN, ls="none", marker="D", ms=3.2, capsize=1.5, label="8-bit, tiered lanes")
    a.axhline(1, color=INK, lw=0.5, ls=":")
    a.set_yscale("symlog", linthresh=2, linscale=0.6)
    a.set_ylim(-1.2, 300)
    a.set_yticks([-1, 0, 1, 2, 10, 100]); a.set_yticklabels(["$-1$", "0", "1", "2", "10", "100"])
    a.set_xlim(-1, 46); a.set_xticks([0, 10, 20, 30])
    a.set_xlabel("Delivered update fidelity, SDR (dB)")
    a.set_ylabel("Extra final loss (%)")
    a.set_title("(a) Toy task, 8 seeds", loc="left")
    a.legend(loc="upper right", handletextpad=0.3, borderaxespad=0.0, labelspacing=0.25, fontsize=6.5)

    # (b) what the budget buys against distance
    b = ax[1]
    rows = {int(k.split("|")[1]): v["gvals"] for k, v in budget["distances"].items() if k.startswith("SSMF")}
    d = sorted(rows)
    names = [("Shannon limit at the needed fidelity", "Shannon limit at 17 dB SDR", GREY, "--", None),
             ("5-bit, margin matched to training", "5-bit, margin matched to training", GREEN, "-", "o"),
             ("5-bit, error-free, five nines", "5-bit, five-nines margin", ORANGE, "-", "s"),
             ("bf16, error-free, five nines", "bf16, five-nines margin", BLUE, "-", "^")]
    for key, lab, col, ls, mk in names:
        b.plot(d, [rows[x][key] for x in d], color=col, ls=ls, marker=mk, ms=2.8, lw=1, label=lab)
    b.set_xscale("log"); b.set_yscale("log")
    b.set_xticks(d); b.set_xticklabels([str(x) if x in (80, 300, 1000, 4000) else "" for x in d]); b.minorticks_off()
    b.set_yticks([30, 50, 100, 200, 400, 600]); b.set_yticklabels(["30", "50", "100", "200", "400", "600"])
    b.set_ylim(15, 700)
    b.set_xlabel("Distance (km), standard fibre")
    b.set_ylabel(r"$10^9$ update values / s per wavelength")
    b.set_title("(b) Link budget, toy-task need", loc="left")
    b.legend(loc="lower left", handletextpad=0.4, borderaxespad=0.1, labelspacing=0.25)

    # (c) Pythia-410M, paired gap to the ideal link of the same seed
    c = ax[2]
    links = [("mx8, error-free link", "8-bit,\nno errors", BLUE),
             ("tiered lanes, 1000 km end-of-life", "tiered,\nEOL", GREEN),
             ("tiered lanes, stress (LSB 1e-1, mid 1e-2, sign+MSB 1e-3)", "tiered,\nstress", ORANGE)]
    rng = np.random.default_rng(0)
    for i, (key, lab, col) in enumerate(links):
        g = s410["links"][key]
        v = list(g["gap_pct_per_seed"].values())
        c.plot(i + rng.uniform(-0.12, 0.12, len(v)), v, ls="none", marker="o", ms=2.6, color=col, alpha=0.55, mew=0)
        c.errorbar([i + 0.3], [g["gap_pct"]["mean"]], [g["gap_pct"]["ci95"]], color=INK, marker="_", ms=6, capsize=2.5, lw=0.9)
        c.text(i, -0.135, f"n={g['gap_pct']['n']}", ha="center", fontsize=6.5, color=GREY)
    sd = s410["ideal"]["seed_sd_pct"]
    c.axhspan(-sd, sd, color=GREY, alpha=0.12, lw=0)
    c.text(2.62, sd - 0.012, "ideal link, seed-to-seed s.d.", ha="right", va="top", fontsize=6.3, color=GREY)
    c.axhline(0, color=INK, lw=0.5)
    c.set_xticks(range(3)); c.set_xticklabels([l for _, l, _ in links])
    c.set_xlim(-0.5, 2.7); c.set_ylim(-0.25, 0.25)
    c.set_ylabel("Final loss vs ideal link, same seed (%)")
    c.set_title("(c) Pythia-410M, 8 seeds", loc="left")

    fig.tight_layout(pad=0.4, w_pad=1.2)
    fig.savefig(OUT / "fig_budget.pdf")
    plt.close(fig)


def fig_lm():
    s = load(DATA / "lm_needs_summary.json")
    st = load(DATA / "lm_stages.json")
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.2), gridspec_kw=dict(width_ratios=[1.45, 1]))

    a = ax[0]
    short = {"noise 10 dB": "noise, 10 dB SDR", "noise 5 dB": "noise, 5 dB", "noise 0 dB": "noise, 0 dB",
             "noise -10 dB": r"noise, $-10$ dB", "1-bit": "1-bit block code (1.25 b/value)",
             "mantissa 0-bit": "sign + exponent only (4.9 b/value)",
             "down 5 %, outages ~1 round": "5 % downtime", "down 20 %, outages ~1 round": "20 % downtime, short outages",
             "down 20 %, outages ~8 rounds": "20 % downtime, long outages",
             "mx8, element bits at BER 1e-2, scattered": r"8-bit elements, BER $10^{-2}$, scattered",
             "mx8, element bits at BER 1e-2, bursts of 1 kb": r"8-bit elements, BER $10^{-2}$, bursts",
             "mx8, block scales at BER 1e-6, scattered": r"block scales, BER $10^{-6}$, scattered",
             "mx8, block scales at BER 1e-6, bursts of 1 kb": r"block scales, BER $10^{-6}$, bursts"}
    col = {"Fidelity": BLUE, "Availability": GREEN, "Integrity": ORANGE}
    rows = [r for r in s["rows"] if r["name"] in short]
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        if r["penalty_pct"] is None:
            a.text(0.08, yi, f"diverged in round {r['rounds']}", va="center", fontsize=6.5, color=col[r["group"]])
        else:
            a.barh(yi, r["penalty_pct"], color=col[r["group"]], height=0.62)
    a.axvline(0, color=INK, lw=0.5)
    a.axvspan(-1, 1, color=GREY, alpha=0.12, lw=0)
    a.set_yticks(y); a.set_yticklabels([short[r["name"]] for r in rows], fontsize=6.8)
    a.set_xlim(-1.3, 2.6)
    a.set_xlabel("Extra loss after 50 rounds vs ideal link (%)")
    a.set_title("(a) From scratch, rounds 0-50, one seed", loc="left")

    b = ax[1]
    br = st["branches"]["300"]
    ref = np.array(br["ideal"]["curve"])
    x = np.arange(301, 301 + len(ref))
    style = {"ideal, reshuffled": ("ideal, new data order", GREY, "--"),
             "ideal, outer step x0.64": (r"ideal, outer step $\times0.64$", INK, "--"),
             "noise 0 dB": ("noise, 0 dB", ORANGE, "-"),
             "4-bit": ("4-bit", GREEN, "-"), "2-bit": ("2-bit", BLUE, "-"), "1-bit": ("1-bit", INK, "-")}
    for k, (lab, c_, ls) in style.items():
        b.plot(x, 100 * (np.array(br[k]["curve"]) / ref - 1), color=c_, ls=ls, lw=0.9, label=lab)
    b.axhline(0, color=INK, lw=0.5)
    b.set_xlabel("Sync round"); b.set_ylabel("Loss vs ideal continuation (%)")
    b.set_ylim(-4.4, 1.2); b.set_yticks([-2, -1, 0, 1])
    b.set_title("(b) Branches from round 300", loc="left")
    b.legend(ncol=2, loc="lower left", columnspacing=0.8, handlelength=1.6, borderaxespad=0.1, fontsize=6.3, labelspacing=0.2)
    fig.tight_layout(pad=0.4, w_pad=1.0)
    fig.savefig(OUT / "fig_lm.pdf")
    plt.close(fig)


def numbers():
    """Print the numbers the text quotes that are not already in a README table."""
    st = load(DATA / "lm_stages.json")
    base = st["base_curve"]
    print("70M base loss at rounds 50/100/200/300:", [round(base[i - 1], 3) for i in (50, 100, 200, 300)])
    for stage, br in st["branches"].items():
        ref = np.array(br["ideal"]["curve"])
        for k, r in br.items():
            c = np.array(r["curve"])
            if len(c) == len(ref) and k != "ideal":
                print(f"  stage {stage} {k:18s} final {100 * (c[-1] / ref[-1] - 1):+.2f} %  "
                      f"mean of last 5 {100 * (c[-5:].mean() / ref[-5:].mean() - 1):+.2f} %  "
                      f"largest |gap| {100 * np.abs(c / ref - 1).max():.2f} %")
    print("Pythia-1B (finished cases only):")
    for seed in (0, 1):
        f = DATA / f"hf_results_1b_seed{seed}.json"
        if not f.exists():
            continue
        runs = next(iter(load(f).values()))["runs"]
        ideal = runs["fp32 (ideal link)"]["curve"]
        for k, r in runs.items():
            c = r["curve"]
            gaps = [100 * (a / b - 1) for a, b in zip(c, ideal)]
            print(f"  seed {seed} {k:58s} final {c[-1]:.4f}  gap {gaps[-1]:+.3f} %  worst {max(map(abs, gaps)):.3f} %"
                  f"  diverged {r.get('diverged')}")
    h = load(ROOT / "results/hf_results_160m.json")
    print("160M keys:", list(h))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_budget()
    fig_lm()
    numbers()

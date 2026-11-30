"""Draw the figures of the report from result files. Seconds, no training.

    python3 paper/make_figures.py

Reads results/. Writes paper/figures/fig_results.pdf, paper/tables/lm_scratch.tex and
paper/numbers.tex, and prints the numbers quoted in the text. The from-scratch table
picks up results/pod/lm_needs_70m_seed*.json as those files arrive.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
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
    s410 = load(ROOT / "results/hf_410m/summary.json")
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.9))

    # (a) loss penalty against the fidelity the update arrived with
    a = ax[0]
    noise = sorted([c for c in toy if c["family"] == "awgn" and c["sdr"] >= 0], key=lambda c: c["sdr_db"])
    be = [c for c in toy if c["family"] in ("bq+ber", "sign") and c["sdr_db"] >= 4]
    a.plot([c["sdr_db"] for c in be], [c["penalty_pct"] for c in be], ls="none", marker="o", ms=2.2,
           color=ORANGE, alpha=0.45, mew=0, label="$K$ bits + bit errors", zorder=2)
    a.errorbar([c["sdr_db"] for c in noise], [c["penalty_pct"] for c in noise], [c["penalty_sem"] for c in noise],
               color=GREY, lw=1.1, marker="o", ms=2.5, capsize=1.5, label="added noise", zorder=3)
    bq = [c for c in toy if c["family"] == "bq" and c["bits"] >= 2]
    a.errorbar([c["sdr_db"] for c in bq], [c["penalty_pct"] for c in bq], [c["penalty_sem"] for c in bq],
               color=BLUE, ls="none", marker="s", ms=3.4, capsize=1.5, label="$K$ bits", zorder=4)
    for c in bq:
        a.annotate(str(c["bits"]), (c["sdr_db"], c["penalty_pct"]), xytext={5: (7, 3), 7: (-1, -11)}.get(c["bits"], (5, 4)),
                   textcoords="offset points", ha="center", fontsize=6.5, color=BLUE)
    tl = [c for c in toy if c["name"] in ("mx8, tiered lanes", "mx8, tiered stress")]
    a.errorbar([c["sdr_db"] for c in tl], [c["penalty_pct"] for c in tl], [c["penalty_sem"] for c in tl],
               color=GREEN, ls="none", marker="D", ms=3.4, capsize=1.5, label="unequal protection", zorder=5)
    a.axhline(1, color=INK, lw=0.5, ls=":")
    a.text(39.5, 1.08, "1 %", ha="right", va="bottom", fontsize=6.5, color=INK)
    a.set_yscale("symlog", linthresh=2, linscale=0.8)
    a.set_ylim(-1.2, 150)
    a.set_yticks([-1, 0, 1, 2, 10, 100]); a.set_yticklabels(["$-1$", "0", "1", "2", "10", "100"])
    a.set_xlim(-1, 40); a.set_xticks([0, 10, 20, 30, 40])
    a.set_xlabel("Update fidelity, SDR (dB)")
    a.set_ylabel("Extra final loss (%)")
    a.set_title("(a) Toy task, 8 seeds", loc="left")
    h, l = a.get_legend_handles_labels()
    order = [l.index(x) for x in ("added noise", "$K$ bits", "$K$ bits + bit errors", "unequal protection")]
    a.legend([h[i] for i in order], [l[i] for i in order], loc="upper center", bbox_to_anchor=(0.5, -0.27),
             ncol=2, handletextpad=0.4, columnspacing=1.0, labelspacing=0.5, fontsize=6.8)

    # (b) what the budget buys against distance
    b = ax[1]
    rows = {int(k.split("|")[1]): v["gvals"] for k, v in budget["distances"].items() if k.startswith("SSMF")}
    d = sorted(rows)
    names = [("Shannon limit at the needed fidelity", "Shannon bound", GREY, "--", None),
             ("5-bit, margin matched to training", "5-bit, training margin", GREEN, "-", "o"),
             ("5-bit, error-free, five nines", "5-bit, five nines", ORANGE, "-", "s"),
             ("bf16, error-free, five nines", "bf16, five nines", BLUE, "-", "^")]
    for key, lab, col, ls, mk in names:
        b.plot(d, [rows[x][key] for x in d], color=col, ls=ls, marker=mk, ms=2.8, lw=1, label=lab)
    b.set_xscale("log"); b.set_yscale("log")
    b.set_xticks(d); b.set_xticklabels([str(x) if x in (80, 300, 1000, 4000) else "" for x in d]); b.minorticks_off()
    b.set_yticks([30, 50, 100, 200, 400, 600]); b.set_yticklabels(["30", "50", "100", "200", "400", "600"])
    b.set_ylim(25, 700)
    b.set_xlabel("Distance (km), standard fiber")
    b.set_ylabel(r"$10^9$ update values / s per wavelength")
    b.set_title("(b) Link budget, toy-task need", loc="left")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, handletextpad=0.4, columnspacing=1.0,
             labelspacing=0.5, fontsize=6.8)

    # (c) Pythia-410M, paired gap to the ideal link of the same seed
    c = ax[2]
    links = [("mx8, error-free link", "8-bit", BLUE),
             ("tiered lanes, 1000 km end-of-life", "UEP,\nend of life", GREEN),
             ("tiered lanes, stress (LSB 1e-1, mid 1e-2, sign+MSB 1e-3)", "UEP,\nstress", ORANGE)]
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
    c.set_xticks(range(3)); c.set_xticklabels([l for _, l, _ in links], fontsize=6.5)
    c.set_xlim(-0.5, 2.7); c.set_ylim(-0.25, 0.25)
    c.set_ylabel("Loss vs ideal link (%)")
    c.set_title("(c) Pythia-410M, 8 seeds", loc="left")

    fig.tight_layout(pad=0.4, w_pad=1.2)
    fig.savefig(OUT / "fig_results.pdf")
    plt.close(fig)


def paired_stat(vals):
    """Mean and 95 % t half-width of per-seed gaps; half-width None for one seed."""
    v = np.asarray(vals, float)
    n = len(v)
    return float(v.mean()), (T975[n - 1] * float(v.std(ddof=1)) / np.sqrt(n) if n > 1 else None), n


def fmt(mean, half, digits=1):
    m = f"{mean:+.{digits}f}".replace("-", "{-}")
    return f"${m}$" if half is None else f"${m}\\pm{half:.{digits}f}$"


def lm_tables():
    """tables/lm_scratch.tex and numbers.tex. Picks up every from-scratch seed file that exists,
    so new seeds update the table and the seed count in the text with one rerun."""
    files = [ROOT / "results/lm_needs.json"] + sorted((ROOT / "results/pod").glob("lm_needs_70m_seed*.json"))
    seeds = {}
    for f in files:
        for entry in load(f).values():
            seeds[entry["args"]["seed"]] = entry["runs"]
    st = load(ROOT / "results/lm_stages.json")["branches"]

    fewer = set()   # seed counts of rows that lack some seeds, marked with a dagger

    def scratch(name):
        gaps, div, n = [], 0, 0
        for runs in seeds.values():
            if name not in runs or "ideal" not in runs:
                continue
            n += 1
            r = runs[name]
            if r["diverged"] or len(r["curve"]) != len(runs["ideal"]["curve"]):
                div += 1
            else:
                gaps.append(100 * (np.mean(r["curve"][-5:]) / np.mean(runs["ideal"]["curve"][-5:]) - 1))
        if n == 0:
            return ""
        few = "\\rlap{$^{\\dagger}$}" if n < len(seeds) else ""
        if n < len(seeds):
            fewer.add(n)
        if div:
            return f"{div}/{n} diverged{few}"
        return fmt(*paired_stat(gaps)[:2]) + few

    def stage(key, name):
        br = st.get(key, {})
        if name not in br:
            return ""
        ref, c = np.array(br["ideal"]["curve"]), np.array(br[name]["curve"])
        return fmt(100 * (c[-5:].mean() / ref[-5:].mean() - 1), None)

    rows = [("Noise, 10\\,dB SDR", "noise 10 dB", "noise 10 dB"), ("Noise, 5\\,dB SDR", "noise 5 dB", None),
            ("Noise, 0\\,dB SDR", "noise 0 dB", "noise 0 dB"),
            ("Noise, $-10$\\,dB SDR", "noise -10 dB", None), ("4-bit block code", "4-bit", "4-bit"),
            ("2-bit block code", "2-bit", "2-bit"), ("1-bit block code", "1-bit", "1-bit"),
            ("Sign and exponent only", "mantissa 0-bit", None), None,
            ("5\\pct{} of rounds missed", "down 5 %, outages ~1 round", None),
            ("20\\pct{} missed, short", "down 20 %, outages ~1 round", None),
            ("20\\pct{} missed, long", "down 20 %, outages ~8 rounds", None), None,
            ("Element bits, BER $10^{-2}$", "mx8, element bits at BER 1e-2, scattered", None),
            ("\\quad in 1\\,kb bursts", "mx8, element bits at BER 1e-2, bursts of 1 kb", None),
            ("Block scales, BER $10^{-6}$", "mx8, block scales at BER 1e-6, scattered", None),
            ("\\quad in 1\\,kb bursts", "mx8, block scales at BER 1e-6, bursts of 1 kb", None), None,
            ("Control, new data order", None, "ideal, reshuffled"),
            ("Control, step $\\times0.64$", None, "ideal, outer step x0.64")]
    n = len(seeds)
    out = ["% generated by paper/make_figures.py; do not edit by hand",
           "\\begin{tabular}{@{}lrrr@{}}", "\\toprule",
           f"Link & 0--50 & 100--140 & 300--340 \\\\", f" & ($n={n}$) & ($n=1$) & ($n=1$) \\\\", "\\midrule"]
    for r in rows:
        if r is None:
            out.append("\\midrule")
            continue
        label, a, b = r
        out.append(f"{label} & {scratch(a) if a else ''} & {stage('100', b) if b else ''} & {stage('300', b) if b else ''} \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    (ROOT / "paper/tables").mkdir(exist_ok=True)
    (ROOT / "paper/tables/lm_scratch.tex").write_text("\n".join(out) + "\n")
    words = {1: "one seed", 2: "two seeds", 3: "three seeds", 4: "four seeds", 5: "five seeds", 6: "six seeds"}
    (ROOT / "paper/numbers.tex").write_text(
        "% generated by paper/make_figures.py; do not edit by hand\n"
        f"\\newcommand{{\\scratchn}}{{{n}}}\n"
        f"\\newcommand{{\\scratchseeds}}{{{words.get(n, str(n) + ' seeds')}}}\n"
        f"\\newcommand{{\\scratchfew}}{{{' or '.join(words.get(k, str(k) + ' seeds') for k in sorted(fewer)) or 'fewer seeds'}}}\n")
    ideal = [np.mean(r["ideal"]["curve"][-5:]) for r in seeds.values()]
    if n > 1:
        print(f"ideal link, seed-to-seed s.d.: {100 * np.std(ideal, ddof=1) / np.mean(ideal):.2f} %")
    for name in ("mx8, block scales at BER 1e-6, scattered", "mx8, block scales at BER 1e-6, bursts of 1 kb"):
        for sd, runs in sorted(seeds.items()):
            r = runs.get(name)
            if r and not r["diverged"] and len(r["curve"]) == len(runs["ideal"]["curve"]):
                gap = 100 * (np.mean(r["curve"][-5:]) / np.mean(runs["ideal"]["curve"][-5:]) - 1)
                print(f"survived: seed {sd}, {name}: {gap:+.0f} %")
    print(f"from-scratch seeds found: {sorted(seeds)}")
    print((ROOT / "paper/tables/lm_scratch.tex").read_text())


def numbers():
    """Print the fine-tuning numbers the text quotes."""
    print("Pythia-1B:")
    for seed in (0, 1):
        runs = next(iter(load(ROOT / f"results/pod/hf_results_1b_seed{seed}.json").values()))["runs"]
        ideal = runs["fp32 (ideal link)"]["curve"]
        for k, r in runs.items():
            c = r["curve"]
            if r.get("diverged"):
                print(f"  seed {seed} {k:58s} diverged")
                continue
            gaps = [100 * (a / b - 1) for a, b in zip(c, ideal)]
            print(f"  seed {seed} {k:58s} final {c[-1]:.4f}  gap {gaps[-1]:+.3f} %  worst {max(map(abs, gaps)):.3f} %")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_budget()
    lm_tables()
    numbers()

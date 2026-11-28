"""What does a language model need from the link? DiLoCo from scratch, through measured channels.

    python3 experiments/train_lm.py --quick                      # smoke test, a few minutes on CPU
    python3 experiments/train_lm.py --device mps                 # full sweep on an Apple-silicon Mac
    python3 experiments/train_lm.py --only "ideal,noise"         # a subset; finished configs are skipped on rerun

`experiments/train_hf.py` fine-tunes a pretrained model with a tiny learning rate and plain
averaging, which turned out too gentle to tell links apart. This script trains
the same architecture from random weights with the DiLoCo outer optimizer
(Nesterov momentum), so the updates crossing the link are large and matter.

Each config answers one line of the link budget:

  noise N dB     fidelity: Gaussian noise at a fixed signal-to-distortion ratio
  K-bit          fidelity: K-bit block quantizer on an error-free lane, hub tracks
                 what it sent so replicas do not drift
  mantissa M-bit fidelity: sign and exponent of every value exact, M mantissa bits
  down ...       availability: each site's link is cut for a share of the rounds
  mx8 ...        integrity and clustering: scattered vs bursty errors at equal BER

Results: results/lm_needs.json (one curve of validation loss per config).
"""
import argparse
import json
import math
import time
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xdc.channels import Awgn, BlockQuant, Legacy, MantissaQuant
from xdc.transport import Burst, TieredBlockLink
from xdc.weather import Weather, outage_mask

CHUNK = 1 << 22          # values per channel call; a multiple of the 32-value block, bounds RAM
TAIL = 3                 # final loss = mean of the last TAIL rounds


def configs(quick: bool):
    """name -> dict(kind=..., ...). Order is the order they run in."""
    c = {"ideal": dict(kind="ideal")}
    for s in ([10] if quick else [-10, 0, 5, 10]):
        c[f"noise {s} dB"] = dict(kind="awgn", sdr=s)
    for k in ([4] if quick else [1, 2, 4]):
        c[f"{k}-bit"] = dict(kind="bq", bits=k, track=True)
    if not quick:
        c["mantissa 0-bit"] = dict(kind="mant", mant=0, track=True)     # sign + exponent only
    for q, length in ([(0.2, 1)] if quick else [(0.05, 1), (0.2, 1), (0.2, 8)]):
        c[f"down {q * 100:g} %, outages ~{length} round{'s' if length > 1 else ''}"] = dict(kind="down", q=q, length=length)
    if not quick:
        for label, burst in (("scattered", None), ("bursts of 1 kb", Burst(1024))):
            c[f"mx8, element bits at BER 1e-2, {label}"] = dict(kind="mx8", elem=1e-2, scale=0.0, burst=burst)
            c[f"mx8, block scales at BER 1e-6, {label}"] = dict(kind="mx8", elem=0.0, scale=1e-6, burst=burst)
    return c


def make_channel(cfg, seed):
    rng = np.random.default_rng(seed + 10_000)
    kind = cfg["kind"]
    if kind == "awgn":
        return Awgn(cfg["sdr"], rng)
    if kind == "bq":
        return BlockQuant(cfg["bits"], rng)
    if kind == "mant":
        return MantissaQuant(cfg["mant"], rng)
    if kind == "mx8":
        return Legacy(TieredBlockLink(cfg["scale"], (cfg["elem"],) * 8, burst=cfg["burst"]), rng)
    return None


def send(chan, v):
    if chan is None:
        return v
    out = np.empty_like(v)
    for i in range(0, v.size, CHUNK):
        out[i:i + CHUNK] = chan(v[i:i + CHUNK])
    np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)     # receiver guard
    return out


def flat(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()]).cpu().numpy()


def load_flat(model, vec):
    i = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(torch.from_numpy(vec[i:i + n]).view_as(p))
            i += n


def batches(ids, seq, bs, rng):
    n = (len(ids) - 1) // seq
    while True:
        idx = rng.integers(0, n, bs) * seq
        yield torch.stack([ids[i:i + seq] for i in idx])


@torch.no_grad()
def evaluate(model, vec, val, a):
    if not np.all(np.isfinite(vec)):
        return float("inf")
    load_flat(model, vec)
    model.eval()
    tot = 0.0
    for b in range(a.eval_batches):
        x = torch.stack([val[(b * a.batch + j) * a.seq:(b * a.batch + j + 1) * a.seq] for j in range(a.batch)]).to(model.device)
        tot += model(input_ids=x, labels=x).loss.item()
    model.train()
    return tot / a.eval_batches


def run(name, cfg, a, tok_train, tok_val, init_vec, model):
    K = a.sites
    chan = make_channel(cfg, a.seed)
    track = cfg.get("track", False)
    up = np.ones((a.rounds, K), bool)
    if cfg["kind"] == "down":
        rng_w = np.random.default_rng(a.seed + 20_000)
        w = Weather(drift_sigma_db=0, unavailability=cfg["q"], outage_mean_rounds=cfg["length"])
        for s in range(K):
            up[:, s] = ~outage_mask(w, a.rounds, rng_w)
    shard = len(tok_train) // K
    gens = [batches(tok_train[s * shard:(s + 1) * shard], a.seq, a.batch, np.random.default_rng(a.seed + s)) for s in range(K)]
    glob = init_vec.copy()
    replicas = [init_vec.copy() for _ in range(K)]
    mom = np.zeros_like(glob)
    opts = [torch.optim.AdamW(model.parameters(), lr=a.inner_lr, weight_decay=a.weight_decay) for _ in range(K)]
    steps = [0] * K
    cut_off = [False] * K
    curve = [evaluate(model, glob, tok_val, a)]
    print(f"[{name}] round 0 val loss {curve[0]:.4f}", flush=True)
    t0 = time.time()
    diverged = False
    for rnd in range(a.rounds):
        d, n_up = np.zeros_like(glob), 0
        for s in range(K):
            if not up[rnd, s]:
                cut_off[s] = True
                continue
            if cut_off[s]:                      # back online: take the current global model
                replicas[s][:] = glob
                cut_off[s] = False
            load_flat(model, replicas[s])
            for _ in range(a.inner_steps):
                steps[s] += 1
                for g in opts[s].param_groups:
                    g["lr"] = a.inner_lr * min(1.0, steps[s] / a.warmup)
                x = next(gens[s]).to(model.device)
                loss = model(input_ids=x, labels=x).loss
                opts[s].zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opts[s].step()
            delta = replicas[s] - flat(model)
            d += send(chan, delta)                                  # uplink
            n_up += 1
            del delta
        if n_up:
            d /= n_up
            mom = a.outer_momentum * mom + d
            upd = (-a.outer_lr * (d + a.outer_momentum * mom)).astype(np.float32)
            if track:
                upd = send(chan, upd)           # hub applies what the sites will decode
            glob += upd
            for s in range(K):
                if up[rnd, s]:
                    replicas[s] += upd if track else send(chan, upd)   # downlink
            del upd
        v = evaluate(model, glob, tok_val, a)
        curve.append(v)
        print(f"[{name}] round {rnd + 1}/{a.rounds} val loss {v:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if not math.isfinite(v) or v > 20:
            diverged = True
            print(f"[{name}] diverged", flush=True)
            break
    return {"curve": curve, "diverged": diverged, "seconds": time.time() - t0,
            "bits_per_value": getattr(chan, "bits_per_value", None),
            "sdr_db": None if chan is None or not math.isfinite(chan.sdr_db) else chan.sdr_db,
            "rounds_missed_frac": float(1 - up.mean()), "config": {k: (vars(v) if isinstance(v, Burst) else v) for k, v in cfg.items()}}


def final(curve):
    return float(np.mean(curve[-TAIL:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-70m", help="architecture and tokenizer; weights are random")
    ap.add_argument("--sites", type=int, default=4)
    ap.add_argument("--inner-steps", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--inner-lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=40, help="inner steps of linear warmup per site")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--outer-lr", type=float, default=0.7)
    ap.add_argument("--outer-momentum", type=float, default=0.9)
    ap.add_argument("--eval-batches", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", default="", help="comma-separated substring filters on config names")
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    ap.add_argument("--quick", action="store_true", help="4 configs, 4 rounds")
    ap.add_argument("--out", default="results/lm_needs.json")
    a = ap.parse_args()
    if a.quick:
        a.rounds, a.eval_batches = min(a.rounds, 4), 4
        a.out = a.out.replace(".json", "_quick.json")
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    enc = lambda split: torch.tensor(tok("\n".join(t for t in ds[split]["text"] if t.strip()))["input_ids"])
    tok_train, tok_val = enc("train"), enc("validation")
    model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(a.model))     # random weights
    dev = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else
                                               "mps" if torch.backends.mps.is_available() else "cpu")
    model.float().to(dev).train()                 # the published config asks for fp16; train in fp32
    init_vec = flat(model).copy()
    print(f"{a.model} from scratch: {init_vec.size / 1e6:.1f}M params, {len(tok_train)} train tokens, device {dev}", flush=True)
    out = Path(a.out)
    out.parent.mkdir(exist_ok=True)
    res = json.loads(out.read_text()) if out.exists() else {}
    key = f"{a.model} seed {a.seed}"
    res.setdefault(key, {"args": vars(a), "runs": {}})
    only = [o for o in a.only.split(",") if o]
    for name, cfg in configs(a.quick).items():
        if only and not any(o in name for o in only):
            continue
        if name in res[key]["runs"]:            # finished in an earlier invocation
            continue
        res[key]["runs"][name] = run(name, cfg, a, tok_train, tok_val, init_vec, model)
        out.write_text(json.dumps(res, indent=1, default=float))
    base = res[key]["runs"].get("ideal")
    for name, r in res[key]["runs"].items():
        rel = f"{(final(r['curve']) / final(base['curve']) - 1) * 100:+.2f} % vs ideal" if base and not r["diverged"] else ""
        sdr = f"SDR {r['sdr_db']:.1f} dB" if r.get("sdr_db") is not None else ""
        print(f"{name:52s} final val loss {final(r['curve']):.4f} {'DIVERGED' if r['diverged'] else rel}  {sdr}")


if __name__ == "__main__":
    main()

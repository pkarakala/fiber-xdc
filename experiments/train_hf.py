"""Cross-site DiLoCo on a real Hugging Face language model, through the simulated fiber link.

    python3 experiments/train_hf.py --model EleutherAI/pythia-70m            # ~1 h on 4 CPU cores
    python3 experiments/train_hf.py --model EleutherAI/pythia-160m --rounds 20

K simulated datacenters each fine-tune their own replica on their own shard of
WikiText-2 (contiguous shards -> different articles per site). Every H steps the
sites send pseudo-gradients to a hub and get the outer update back. Both
directions cross `xdc.transport`, so the bit errors of each lane design hit the
real model weights.
"""
import argparse
import gc
import json
import math
import os
import tempfile
import time
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xdc.optics import SSMF, LineSystem
from xdc.planner import design_tiers
from xdc.transport import (BlockLinkErrors, LinkErrors, TieredBlockLink, sanitize, transmit,
                           transmit_block, transmit_tiered)


def link_configs(distance_km):
    r = design_tiers(LineSystem(fiber=SSMF, distance_km=distance_km))
    ber = {l["tier"]: (l["ber_eol"] if l["tolerated_ber"] else 0.0) for l in r["lanes"]}
    eol = tuple([ber["LSBs"]] * 5 + [ber["mid"]] + [ber["sign+MSB"]] * 2)
    return {
        "fp32 (ideal link)": None,
        "mx8, error-free link": BlockLinkErrors(),
        f"tiered lanes, {distance_km} km end-of-life": TieredBlockLink(0.0, eol),
        "tiered lanes, stress (LSB 1e-1, mid 1e-2, sign+MSB 1e-3)": TieredBlockLink(0.0, (1e-1,) * 5 + (1e-2,) + (1e-3,) * 2),
        "bf16, all bits exposed @ 1e-6": LinkErrors(1e-6, 0.0, None),
    }, {"lanes": r["lanes"], "gain": r["gain"], "conventional_gbps": r["conventional"]["gbps"],
        "effective_gbps": r["effective_gbps"]}


def make_sender(link, rng):
    if link is None:
        return lambda v: v
    if isinstance(link, TieredBlockLink):
        one = lambda v: transmit_tiered(v, link, rng)
    elif isinstance(link, BlockLinkErrors):
        one = lambda v: transmit_block(v, link, rng)
    else:
        one = lambda v: sanitize(transmit(v, link, rng))

    def chunked(v, n=1 << 22):      # multiple of the 32-value block, bounds bit-buffer RAM
        out = np.empty_like(v)
        for i in range(0, v.size, n):
            out[i:i + n] = one(v[i:i + n])
        return out
    return chunked


def flat(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()]).cpu().numpy().copy()


def load_flat(model, vec):
    i = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(torch.from_numpy(vec[i:i + n]).view_as(p).to(p.device))
            i += n


def batches(ids, seq, bs, rng):
    n = (len(ids) - 1) // seq
    while True:
        idx = rng.integers(0, n, bs) * seq
        yield torch.stack([ids[i:i + seq] for i in idx])


@torch.no_grad()
def evaluate(model, val, seq, bs, n_batches):
    model.eval()
    tot = 0.0
    for b in range(n_batches):
        x = torch.stack([val[(b * bs + j) * seq:(b * bs + j + 1) * seq] for j in range(bs)])
        x = x.to(model.device)
        tot += model(input_ids=x, labels=x, use_cache=False).loss.item()
    model.train()
    return tot / n_batches


def release(model, opt):
    """Free a site's optimizer state and gradients before the next site starts.

    Only one site is on the GPU at a time, so nothing from the previous site may
    stay behind: at 410M parameters each leftover AdamW state is 3.2 GB.
    """
    opt.state.clear()
    model.zero_grad(set_to_none=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def gpu_mem():
    if not torch.cuda.is_available():
        return ""
    return f"  gpu {torch.cuda.memory_allocated() / 2**30:.1f} GB now, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB peak"


def run(name, link, a, tok_train, tok_val, init_vec, model):
    rng = np.random.default_rng(a.seed)
    send = make_sender(link, np.random.default_rng(a.seed + 10_000))
    K = a.sites
    shard = len(tok_train) // K
    gens = [batches(tok_train[s * shard:(s + 1) * shard], a.seq, a.batch, np.random.default_rng(a.seed + s)) for s in range(K)]
    glob = init_vec.copy()
    replicas = [init_vec.copy() for _ in range(K)]
    mom = np.zeros_like(glob)
    state_dir = tempfile.mkdtemp(prefix="xdc_opt_", dir=a.state_dir)   # per-site AdamW state lives on disk to bound RAM
    state_paths = [None] * K
    curve = [evaluate_vec(model, glob, tok_val, a)]
    print(f"[{name}] round 0 val loss {curve[0]:.4f}", flush=True)
    t0 = time.time()
    for rnd in range(a.rounds):
        d = np.zeros_like(glob)
        for s in range(K):
            load_flat(model, replicas[s])
            opt = torch.optim.AdamW(model.parameters(), lr=a.inner_lr, weight_decay=0.0)
            if state_paths[s] is not None:
                sd = torch.load(state_paths[s], map_location="cpu")    # load_state_dict moves it to the GPU
                opt.load_state_dict(sd)
                del sd
            for _ in range(a.inner_steps):
                x = next(gens[s]).to(model.device)
                loss = model(input_ids=x, labels=x, use_cache=False).loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                del loss, x
            state_paths[s] = os.path.join(state_dir, f"site{s}.pt")
            torch.save(opt.state_dict(), state_paths[s])
            release(model, opt)
            del opt
            d += send(replicas[s] - flat(model)) / K                # uplink
        mom = a.outer_momentum * mom + d
        upd = (-a.outer_lr * (d + a.outer_momentum * mom)).astype(np.float32)
        glob = glob + upd
        for s in range(K):
            replicas[s] = replicas[s] + send(upd)                   # downlink
        v = evaluate_vec(model, glob, tok_val, a)
        curve.append(v)
        print(f"[{name}] round {rnd + 1}/{a.rounds} val loss {v:.4f}  ({time.time() - t0:.0f}s){gpu_mem()}", flush=True)
        if not math.isfinite(v) or v > 20:
            print(f"[{name}] diverged", flush=True)
            _cleanup(state_dir)
            return {"curve": curve, "diverged": True}
    _cleanup(state_dir)
    return {"curve": curve, "diverged": False}


def _cleanup(d):
    for f in os.listdir(d):
        os.remove(os.path.join(d, f))
    os.rmdir(d)


def evaluate_vec(model, vec, val, a):
    with np.errstate(all="ignore"):
        if not np.all(np.isfinite(vec)):
            return float("inf")
    load_flat(model, vec)
    return evaluate(model, val, a.seq, a.batch, a.eval_batches)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-70m")
    ap.add_argument("--sites", type=int, default=4)
    ap.add_argument("--inner-steps", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--inner-lr", type=float, default=1e-5)
    ap.add_argument("--outer-lr", type=float, default=1.0)
    ap.add_argument("--outer-momentum", type=float, default=0.0)
    ap.add_argument("--eval-batches", type=int, default=24)
    ap.add_argument("--distance-km", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", default="", help="comma-separated substring filters on config names")
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    ap.add_argument("--state-dir", default=None, help="scratch dir for per-site optimizer state")
    ap.add_argument("--out", default="results/hf_results.json")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    enc = lambda split: torch.tensor(tok("\n".join(t for t in ds[split]["text"] if t.strip()))["input_ids"])
    tok_train, tok_val = enc("train"), enc("validation")
    try:
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32)
    except TypeError:               # older transformers spell it torch_dtype
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32)
    dev = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)
    model.train()
    init_vec = flat(model)
    print(f"{a.model}: {init_vec.size / 1e6:.1f}M params, {len(tok_train)} train tokens, device {dev}", flush=True)
    cfgs, design = link_configs(a.distance_km)
    out = Path(a.out)
    out.parent.mkdir(exist_ok=True)
    res = json.loads(out.read_text()) if out.exists() else {}
    key = a.model if a.seed == 0 else f"{a.model} seed {a.seed}"
    res.setdefault(key, {"args": vars(a), "lane_design": design, "runs": {}})
    only = [o for o in a.only.split(",") if o]
    for name, link in cfgs.items():
        if only and not any(o in name for o in only):
            continue
        if name in res[key]["runs"]:            # finished in an earlier invocation: resume past it
            continue
        res[key]["runs"][name] = run(name, link, a, tok_train, tok_val, init_vec, model)
        out.write_text(json.dumps(res, indent=1, default=float))
    base = res[key]["runs"].get("fp32 (ideal link)")
    for name, r in res[key]["runs"].items():
        fin = r["curve"][-1]
        rel = f"{(fin / base['curve'][-1] - 1) * 100:+.2f}% vs fp32" if base and not r["diverged"] else ""
        print(f"{name:60s} final val loss {fin:.4f} {'DIVERGED' if r['diverged'] else rel}")


if __name__ == "__main__":
    main()

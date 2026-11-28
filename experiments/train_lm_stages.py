"""Does the link need tighten as training proceeds? Branch a long run at several stages.

    python3 experiments/train_lm_stages.py --phase base                  # one long ideal-link run, checkpointed
    python3 experiments/train_lm_stages.py --phase branch --stage 100    # from round 100, continue through each link

`experiments/train_lm.py` measures the first 50 rounds, where almost any link is good enough.
This script trains the same model on an ideal link for `--rounds` rounds, saves
the full state (global model, replicas, outer momentum, every site's optimizer)
at each `--stages` round, then continues from each saved state for `--branch`
rounds through different links. The gap to the ideal continuation is the cost of
the link *at that stage*, for a fraction of the compute of full runs per link.

"ideal, reshuffled" continues on the ideal link with a different data order; its
gap to the ideal continuation is the noise floor.

Both phases are resumable: rerun the same command until it prints "done".
Results: results/lm_stages.json. Checkpoints (4 GB each) go to --ckpt, outside the repo.
"""
import argparse
import json
import math
import pickle
import time
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train_lm import batches, evaluate, flat, load_flat, make_channel, send

BRANCHES = {
    "ideal": dict(kind="ideal"),
    "ideal, reshuffled": dict(kind="ideal", reshuffle=True),
    "noise 10 dB": dict(kind="awgn", sdr=10),
    "noise 0 dB": dict(kind="awgn", sdr=0),
    "1-bit": dict(kind="bq", bits=1, track=True),
    "2-bit": dict(kind="bq", bits=2, track=True),
    "4-bit": dict(kind="bq", bits=4, track=True),
    # control: the 1-bit code shrinks the update along its own direction by 0.64; is its gain just a smaller outer step?
    "ideal, outer step x0.64": dict(kind="ideal", outer_lr_scale=0.64),
}


def new_state(init_vec, a):
    return dict(rnd=0, glob=init_vec.copy(), replicas=[init_vec.copy() for _ in range(a.sites)],
                mom=np.zeros_like(init_vec), opt=[None] * a.sites, steps=[0] * a.sites,
                rngs=[np.random.default_rng(a.seed + s) for s in range(a.sites)], curve=[])


def save(state, path):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(state, f, protocol=4)
    tmp.replace(path)


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def rounds(state, n_rounds, a, model, tok_train, tok_val, chan=None, track=False, label="", every=None):
    """Advance `state` by n_rounds in place. `every(state)` is called after each round."""
    K = a.sites
    shard = len(tok_train) // K
    gens = [batches(tok_train[s * shard:(s + 1) * shard], a.seq, a.batch, state["rngs"][s]) for s in range(K)]
    opts = []
    for s in range(K):
        o = torch.optim.AdamW(model.parameters(), lr=a.inner_lr, weight_decay=a.weight_decay)
        if state["opt"][s] is not None:
            o.load_state_dict(state["opt"][s])
        opts.append(o)
    glob, replicas = state["glob"], state["replicas"]
    t0 = time.time()
    for _ in range(n_rounds):
        d = np.zeros_like(glob)
        for s in range(K):
            load_flat(model, replicas[s])
            for _ in range(a.inner_steps):
                state["steps"][s] += 1
                for g in opts[s].param_groups:
                    g["lr"] = a.inner_lr * min(1.0, state["steps"][s] / a.warmup)
                x = next(gens[s]).to(model.device)
                loss = model(input_ids=x, labels=x).loss
                opts[s].zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opts[s].step()
            d += send(chan, replicas[s] - flat(model))
        d /= K
        state["mom"] = a.outer_momentum * state["mom"] + d
        upd = (-a.outer_lr * (d + a.outer_momentum * state["mom"])).astype(np.float32)
        if track:
            upd = send(chan, upd)
        glob += upd
        for s in range(K):
            replicas[s] += upd if track else send(chan, upd)
        del upd, d
        state["rnd"] += 1
        v = evaluate(model, glob, tok_val, a)
        state["curve"].append(v)
        print(f"[{label}] round {state['rnd']} val loss {v:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        state["opt"] = [o.state_dict() for o in opts]
        if every:
            every(state)
        if not math.isfinite(v) or v > 20:
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["base", "branch"], required=True)
    ap.add_argument("--model", default="EleutherAI/pythia-70m")
    ap.add_argument("--rounds", type=int, default=300, help="length of the ideal-link base run")
    ap.add_argument("--stages", default="100,300", help="rounds of the base run to branch from")
    ap.add_argument("--stage", type=int, help="branch phase: which stage")
    ap.add_argument("--branch", type=int, default=40, help="rounds per branch")
    ap.add_argument("--only", default="", help="branch names separated by |")
    ap.add_argument("--sites", type=int, default=4)
    ap.add_argument("--inner-steps", type=int, default=8)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--inner-lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--outer-lr", type=float, default=0.7)
    ap.add_argument("--outer-momentum", type=float, default=0.9)
    ap.add_argument("--eval-batches", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--ckpt", default="../lm_ckpt")
    ap.add_argument("--out", default="results/lm_stages.json")
    a = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    enc = lambda split: torch.tensor(tok("\n".join(t for t in ds[split]["text"] if t.strip()))["input_ids"])
    tok_train, tok_val = enc("train"), enc("validation")
    model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(a.model)).float().train()
    ckpt = Path(a.ckpt)
    ckpt.mkdir(parents=True, exist_ok=True)
    out = Path(a.out)
    res = json.loads(out.read_text()) if out.exists() else {"args": {k: v for k, v in vars(a).items() if k not in ("phase", "stage", "only")},
                                                           "base_curve": [], "branches": {}}
    stages = [int(s) for s in a.stages.split(",")]

    if a.phase == "base":
        rolling = ckpt / "base_rolling.pkl"
        state = load(rolling) if rolling.exists() else new_state(flat(model).copy(), a)
        print(f"base run: at round {state['rnd']} of {a.rounds}", flush=True)

        def every(st):
            if st["rnd"] in stages:
                save(st, ckpt / f"stage_{st['rnd']}.pkl")
            if st["rnd"] % a.save_every == 0 or st["rnd"] in stages:
                save(st, rolling)
                res["base_curve"] = st["curve"]
                out.write_text(json.dumps(res, indent=1))

        rounds(state, a.rounds - state["rnd"], a, model, tok_train, tok_val, label="base", every=every)
        save(state, rolling)
        res["base_curve"] = state["curve"]
        out.write_text(json.dumps(res, indent=1))
        print("done", flush=True)
        return

    only = [o.strip() for o in a.only.split("|") if o.strip()]
    key = str(a.stage)
    res["branches"].setdefault(key, {})
    for name, cfg in BRANCHES.items():
        if (only and name not in only) or name in res["branches"][key]:
            continue
        state = load(ckpt / f"stage_{a.stage}.pkl")
        start = len(state["curve"])
        if cfg.get("reshuffle"):
            state["rngs"] = [np.random.default_rng(a.seed + 1000 + s) for s in range(a.sites)]
        chan = make_channel(cfg, a.seed)
        t0 = time.time()
        b = argparse.Namespace(**{**vars(a), "outer_lr": a.outer_lr * cfg.get("outer_lr_scale", 1.0)})
        ok = rounds(state, a.branch, b, model, tok_train, tok_val, chan=chan, track=cfg.get("track", False),
                    label=f"stage {a.stage}, {name}")
        res = json.loads(out.read_text()) if out.exists() else res          # the base phase may have written meanwhile
        res["branches"].setdefault(key, {})[name] = {
            "curve": state["curve"][start:], "diverged": not ok, "seconds": time.time() - t0,
            "sdr_db": None if chan is None or not math.isfinite(chan.sdr_db) else chan.sdr_db,
            "bits_per_value": getattr(chan, "bits_per_value", None)}
        out.write_text(json.dumps(res, indent=1))
        del state
    print("done", flush=True)


if __name__ == "__main__":
    main()

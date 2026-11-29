"""Rate against fidelity for both codes on a real language-model update (no link training).

    python3 experiments/mantissa_lm.py        # about a minute on CPU

Trains one site of the Pythia-70M architecture from scratch for a few rounds
(same settings as train_lm.py), takes the last round's update, and measures the
fidelity (SDR) each code delivers for its bits. Writes results/mantissa/lm_update.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train_lm import batches, flat
from xdc.channels import BlockQuant, MantissaQuant

OUT = Path(__file__).resolve().parents[1] / "results" / "mantissa"
ROUNDS, INNER, SEQ, BATCH, LR, WARMUP = 6, 8, 64, 8, 3e-4, 40


def main():
    from datasets import load_dataset
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    name = "EleutherAI/pythia-70m"
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(name)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    ids = torch.tensor(tok("\n".join(t for t in ds["train"]["text"][:6000] if t.strip()))["input_ids"])
    model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(name)).float().train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    gen = batches(ids, SEQ, BATCH, np.random.default_rng(0))
    step = 0
    for _ in range(ROUNDS):
        before = flat(model).copy()
        for _ in range(INNER):
            step += 1
            for g in opt.param_groups:
                g["lr"] = LR * min(1.0, step / WARMUP)
            x = next(gen)
            loss = model(input_ids=x, labels=x).loss
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    delta = before - flat(model)
    z = delta / delta.std()
    rows = []
    for label, ch in ([(f"block, {k} bits", BlockQuant(k)) for k in range(1, 7)]
                      + [(f"mantissa, {m} bits", MantissaQuant(m)) for m in range(0, 4)]):
        ch(delta)
        rows.append({"name": label, "bits_per_value": ch.bits_per_value, "sdr_db": ch.sdr_db})
        print(f"{label:20s} {ch.bits_per_value:5.2f} bits  SDR {ch.sdr_db:5.1f} dB")
    meta = {"model": name, "values": int(delta.size), "round": ROUNDS, "loss": loss.item(),
            "kurtosis": float(np.mean(z ** 4)), "zeros_frac": float(np.mean(delta == 0))}
    print(meta)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "lm_update.json").write_text(json.dumps({"meta": meta, "codes": rows}, indent=1))


if __name__ == "__main__":
    main()

# fiber-xdc: significance-aware optical links for cross-datacenter training

Low-communication training (DiLoCo, Streaming DiLoCo, Decoupled DiLoCo) lets one
model train across several datacenters, but each sync still moves a model-sized
update over long-haul fiber. Today's coherent links deliver *every* bit
error-free, paying ~25 % FEC overhead and ~3 dB of end-of-life margin.

Training updates don't need that. In a block-scaled 8-bit format (mx8), only the
shared block scales (~3 % of bits) must arrive exactly; low magnitude bits
tolerate BER ~1e-1. This repo simulates loading each significance tier onto its
own optical lane (format + FEC matched to that tier's tolerance) and verifies the
designs by actually training through the resulting bit errors.

## Results so far (toy MLP task, 4 seeds, 4 simulated sites)

| Finding | Number |
| --- | --- |
| Training payload per wavelength vs an error-free link | +16 % to +29 % (80 km to 4000 km SSMF) |
| Extra final loss at the worst-case (end-of-life) bit-error rates | about 1 % or less; 0 of 56 verification runs diverged |
| Bits that must arrive error-free | ~3 % (the shared block scales) |
| BER tolerated by the 5 low magnitude bits (61 % of payload) | ~1e-1 |
| bf16 with every bit exposed equally | 24x worse loss at BER 1e-7, diverges at 1e-6 |
| Past the 3 dB margin (1000 km) | error-free link is down at 3.5 dB; tiered link keeps training at +28 % loss (4 dB) until lanes are remapped |

## Pythia-70M (real language model)

4 simulated sites fine-tuning `EleutherAI/pythia-70m` on WikiText-2, 15 sync rounds of
8 local steps, every update sent through the simulated 1000 km link in both directions.
One seed, so differences below about 0.1 % are noise.

| Link | Final validation loss | vs ideal |
| --- | --- | --- |
| fp32, ideal link | 4.1242 (from 4.8407) | baseline |
| mx8, error-free link | 4.1265 | +0.05 % |
| Tiered lanes at 1000 km end-of-life BER (LSBs 2.3e-2, others 8.6e-4) | 4.1244 | +0.00 % |
| Tiered lanes, stress (LSBs 1e-1, mid 1e-2, sign+MSB 1e-3) | 4.1268 | +0.06 % |
| bf16, every bit exposed at BER 1e-6 | NaN | diverged in round 1 |

Full curves: `results/hf_results.json`, `results/hf_log.txt`.

## Pythia-160M (3 seeds, longer runs)

Same setup with `EleutherAI/pythia-160m` (162M parameters), 30 sync rounds of 8 local
steps, 3 seeds. Loss on the ideal link falls from 4.2942 to 3.58.

| Link | Final validation loss, mean of 3 seeds (sd) | vs ideal, per-seed mean (sd) |
| --- | --- | --- |
| fp32, ideal link | 3.5813 (0.0049) | baseline |
| Tiered lanes at 1000 km end-of-life BER | 3.5831 (0.0083) | +0.05 % (0.11 %) |
| Tiered lanes, stress (LSBs 1e-1, mid 1e-2, sign+MSB 1e-3) | 3.5825 (0.0059) | +0.03 % (0.08 %) |
| mx8, error-free link (seed 0 only) | 3.5858 | -0.03 % |
| bf16, every bit exposed at BER 1e-6 (seed 0 only) | NaN | diverged in round 1 |

The gap to the ideal link is smaller than the seed-to-seed spread of the ideal link
itself (0.14 %), and it never exceeded 0.17 % at any round, so there is no sign of
errors accumulating over 30 syncs. Full curves: `results/hf_results_160m.json`.

## Pythia-410M (Kaggle T4 GPU, 2 seeds)

Same setup with `EleutherAI/pythia-410m` (405M parameters), 30 sync rounds of 8 local
steps, run on a free Kaggle T4 with `kaggle/pythia410m_kaggle.ipynb`. Loss on the ideal
link falls from 3.8097 to 3.10. The notebook stops starting new configs after 8.5 h, so
seed 1 has only the ideal link and the end-of-life tiered link.

| Link | Final validation loss, seed 0 | Seed 1 | vs ideal, seed 0 / seed 1 |
| --- | --- | --- | --- |
| fp32, ideal link | 3.0988 | 3.0986 | baseline |
| Tiered lanes at 1000 km end-of-life BER | 3.0976 | 3.1006 | -0.04 % / +0.07 % |
| Tiered lanes, stress (LSBs 1e-1, mid 1e-2, sign+MSB 1e-3) | 3.0988 | not run | -0.00 % |
| bf16, every bit exposed at BER 1e-6 | 1.1e33 | not run | diverged in round 1 |

The gap to the ideal link never exceeded 0.09 % at any round. Two seeds is too few for
an error bar, so treat this as consistent with the 160M result, not as a tighter bound.
Full curves: `results/hf_results_410m.json`, `results/hf_log_410m.txt`.

![capacity vs distance](results/fig2_capacity_vs_distance.png)

## Run

```bash
pip install -r requirements.txt
python3 experiments.py --quick   # ~30 s smoke test
python3 experiments.py           # full run, ~5 min on 4 cores -> results/
python3 train_hf.py --rounds 15   # Pythia-70M through the link, ~80 min on 4 CPU cores
python3 train_hf.py --model EleutherAI/pythia-160m --rounds 30 --seed 1 --only "fp32,end-of-life,stress" \
    --out results/hf_results_160m.json   # ~3 h per seed, needs ~10 GB RAM; reruns skip finished configs
python3 train_hf.py --model EleutherAI/pythia-410m --rounds 30 --device cuda \
    --out results/hf_results_410m.json   # ~1.2 h (ideal) to ~2.2 h (tiered) per config on a T4
```

## Layout

| Path | Contents |
| --- | --- |
| `xdc/optics.py` | GN-model link physics (ASE + NLI), SSMF / hollow-core presets, M-QAM BER, hybrid formats, FEC profiles |
| `xdc/transport.py` | bf16 / mx8 encoding, bit-exact error injection, two-lane and tiered links |
| `xdc/diloco.py` | NumPy DiLoCo across K non-IID sites, link errors on uplink and downlink |
| `xdc/planner.py` | Significance-aware bit loading per tier; wall-clock / utilization model |
| `train_hf.py` | DiLoCo on a Hugging Face causal LM (Pythia) with every inter-site update sent through the simulated link |
| `kaggle/pythia410m_kaggle.ipynb` | Self-contained Kaggle notebook (writes `xdc/` and `train_hf.py`, runs 410M on a T4) |
| `experiments.py` | Experiments 0-4 from the design doc; writes `results/results.json` and figures |

## Experiments

0. Per-bit tolerance: expose one mx8 bit position at a time.
1. Equal vs unequal protection (bf16 and mx8).
2. Lane design vs distance (SSMF, hollow-core) + training verification at end-of-life BER.
3. Graceful degradation: SNR loss beyond provisioned margin.
4. Accelerator utilization for a 400B model on a 4-site 1000 km ring.

Caveats: the training task is a small teacher-student MLP; the optical model is
closed-form GN with an AWGN BER model and a waterfall FEC approximation. See the
design doc's Limitations section.

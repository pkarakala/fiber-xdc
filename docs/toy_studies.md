# Toy-task studies: what does training need from the link?

These scripts test the tiered-lane design against the baselines a reviewer would
ask for first. They use the repo's toy DiLoCo task (22k-parameter MLP, 4 sites),
so they show which comparisons matter and how to run them. What a language model
needs is in [results.md](results.md).

```bash
pip install -r requirements.txt pytest
python3 -m pytest -q tests                 # unit tests, seconds
python3 experiments/noise_budget.py            # 51 link types x 8 seeds, ~10 min on 4 cores
python3 experiments/noise_budget.py --replot   # redraw figures from results/noise_budget/toy.json
python3 experiments/long_horizon.py            # 40 / 160 / 640 sync rounds, ~45 min on 4 cores
```

## The idea

Every impairment between sites (quantization, bit errors on a tolerant lane,
added noise) is an `xdc.channels.Channel`. Each one reports the
signal-to-distortion ratio (SDR) the update actually arrived with, so unlike
impairments can be compared on one axis. `xdc.channels.BlockQuant` is a K-bit
version of mx8, the baseline the tiered link has to beat: a bit that tolerates a
10 % error rate could also simply not be sent. `xdc.limits` gives the Shannon
bound on update values per symbol for a link SNR and a target SDR.

## Result 1: fewer bits beat tiered lanes

Reference link: 1000 km SSMF at end-of-life SNR (12.4 dB), 130 GBd. 40 sync
rounds, 8 seeds. Differences under 0.4 % are below the noise floor of the test.

| Transport | SDR delivered (dB) | Extra final loss | Billion values / s per wavelength |
| --- | --- | --- | --- |
| mx8 (8-bit), error-free link | 41.3 | -0.3 % ± 0.2 | 95 |
| mx8, tiered lanes | 18.1 | +0.8 % ± 0.4 | 114 |
| 5-bit, error-free link | 21.4 | +0.4 % ± 0.3 | 149 |
| 5-bit, payload on an uncoded lane (BER 0.01) | 18.8 | +0.5 % ± 0.4 | 160 |
| 4-bit, error-free link | 17.1 | +1.8 % ± 0.3 | 184 |
| 3-bit, error-free link | 12.5 | +5.2 % ± 0.4 | 240 |
| Analog mapping (idealized receiver) | 12.7 | +3.4 % ± 0.5 | 520 |

![penalty vs throughput](../results/noise_budget/fig_penalty_vs_throughput.png)

The tiered link delivers 4-to-5-bit quality while paying for 8.25 bits. A 5-bit
update on the standard lane carries 31 % more at equal or lower loss, with no
change to the optics.

## Result 2: random errors act like noise of the same power

![penalty vs SDR](../results/noise_budget/fig_penalty_vs_sdr.png)

Above roughly 8 dB, links that deliver bit errors (tiered mx8, uncoded lanes,
sign-only errors) fall on the curve for added Gaussian noise of the same power.
Nearest-rounding quantizers at 4 bits and below are 1.5 to 1.8 times worse than
their SDR predicts; unbiased (stochastic) rounding is on or under the curve. A
1-bit sign quantizer is unstable with the Nesterov outer step. Errors in the
block scale are catastrophic at a BER of 1e-4, which is the positive control.

## Result 3: errors accumulate, and quantization can be made immune

Each site applies its own distorted copy of the hub's update, so replicas drift
away from the hub and never come back. Extra final loss vs an ideal link:

| Link | 40 rounds | 160 rounds | 640 rounds | Seeds |
| --- | --- | --- | --- | --- |
| mx8, error-free | -0.3 % ± 0.2 | -0.8 % ± 1.0 | +0.4 % ± 1.7 | 8 |
| mx8, tiered lanes | +0.8 % ± 0.4 | +4.3 % ± 1.3 | +28.6 % ± 3.7 | 8 |
| mx8, tiered lanes, exact resync every 10 rounds | +0.1 % ± 0.5 | -0.7 % ± 1.5 | +0.9 % ± 1.5 | 8 |
| 4-bit, error-free | +1.8 % ± 0.3 | +10.2 % ± 1.6 | +86.2 % ± 7.5 | 8 |
| 5-bit, error-free | | +4.3 % ± 2.4 | +35.4 % ± 3.7 | 4 |
| 4-bit, error-free, tracked downlink | | -1.1 % ± 1.4 | -2.3 % ± 1.2 | 4 |
| 5-bit, error-free, tracked downlink | | -1.4 % ± 2.2 | -3.0 % ± 2.1 | 4 |

"Tracked downlink" means the hub applies the update as the sites will decode it
(`run_diloco(..., track_downlink=True)`). It costs nothing and removes drift
completely, but it only works when the sender knows the distortion, which is
true for quantization and false for random link errors. A link that delivers
errors needs periodic exact resync instead, and that costs link time the planner
does not yet count.

Result 1 was run without drift control for every link, so its penalties are
upper bounds for the error-free quantized rows.

## Caveats

- Toy task. A 22k-parameter MLP says nothing certain about a transformer.
- The analog row assumes an ideal linear receiver at the QAM link SNR. Real
  converters, pilots and peak-to-average power will cost some of it.
- Lane rates come from `xdc.optics`, including its FEC model (25 % overhead with
  a 2.0e-2 threshold). Under other FEC assumptions the tiered gain at 1000 km
  ranges from 15 % to 23 %.

# fiber-xdc: a link budget for learning

Low-communication training (DiLoCo, Streaming DiLoCo) lets one model train across
several datacenters, but every sync still moves a model-sized update over long-haul
fiber. An optical link budget normally ends with one question: is there enough
margin for an error-free link at five-nines availability? This repo keeps the
budget and changes the question. The receiver is a training run, so the budget
ends with what the run needs, measured by training through a simulated link:

| What the run needs | Measured (toy task, 1 % loss budget) | What it sets on the link |
| --- | --- | --- |
| Fidelity of each update | about 17 dB signal-to-distortion | 5 bits per value instead of 16 |
| Availability | up to about 2 % of rounds missed per site (5 to 10 % costs 2 to 4 %) | SNR margin of about 2 standard deviations of drift, not 4 |
| Integrity of the fragile bits (block scales) | no undetected error events; one is enough to wreck a run | full FEC, and a failed frame is dropped, not delivered |

![link budget](results/link_budget/fig_link_budget.png)

Reading the chart for 1000 km of standard fibre, per 130 GBd wavelength:

| Transport | Billion update values / s | Step |
| --- | --- | --- |
| bf16, error-free, five-nines margin | 52 | today's default |
| 5-bit, error-free, five-nines margin | 158 | x3.0 from sending only the bits the run uses |
| 5-bit, margin matched to what training tolerates | 168 | +6 % from 1.1 dB less margin |
| Shannon limit at 17 dB fidelity and this SNR | 471 | x2.8 still on the table |

What this says, plainly:

- Most of the gain is fewer bits, which Streaming DiLoCo already exploits with 4-bit
  updates. That part is not new; it is the baseline every other idea has to beat.
- Relaxing availability is real but small: 4 to 14 % more payload depending on distance,
  because one dB of margin moves a coherent modem by a fraction of a format step.
- The large remaining gap splits into two parts of similar size. A uniform 5-bit
  quantizer spends 5.25 bits where rate-distortion theory needs 2.9 (x1.8), and the
  modem carries 6.8 bits per symbol where capacity is 10.4 (x1.5). Entropy-coded or
  joint source-channel transport is where the next factor is, not unequal error
  protection.
- The tiered-lane design this repo started with (16 to 29 % from exposing low bits
  to errors) does not survive the fewer-bits baseline: a 5-bit update on a standard
  lane carries more at equal or lower loss. See `studies/README.md`.

The numbers in the first table come from a 22k-parameter model trained to convergence.
The next section repeats the measurement on a language model, where the need turns
out far looser early in training.

## What a language model needs (Pythia-70M from scratch)

![What a language model needs from the link](results/lm_needs/fig_lm_needs.png)

`train_lm.py` trains the Pythia-70M architecture from random weights on WikiText-2
with DiLoCo (4 sites, 8 local steps, Nesterov outer step, 50 rounds) and sends every
update through a measured channel. One seed, about 9 CPU-hours in total.

| Requirement | Measured | Extra loss vs ideal |
|---|---|---|
| Fidelity | noise at 10, 5, 0 dB SDR | +0.2, +0.2, +0.4 % |
| | noise at -10 dB SDR | +2.2 % |
| | 1 bit per value, error-free, hub tracks what it sent | -0.9 % |
| | sign and exponent only (no mantissa), tracked | +0.7 % |
| Availability | each site cut off 5 % of rounds | +0.9 % |
| | 20 % of rounds, short or long outages | +2.2, +2.3 % |
| Integrity | mx8 element bits at BER 1e-2, scattered or in bursts | -0.1, +0.0 % |
| | mx8 block scales at BER 1e-6, scattered | broke at round 1 |
| | mx8 block scales at BER 1e-6, bursts of 1 kb | broke at round 28 |

What this says:

- **Fidelity is almost free at this stage.** Noise as loud as the update itself is
  inside the run-to-run noise (about 1 %; the 1-bit run came out 0.9 % *better*,
  a step-size effect explained in the next section). A
  sign per value plus a block scale is enough, which matches what sign-based
  compression results would predict. Priced at 1000 km: 666 billion values/s per
  wavelength against 52 for bf16 and 158 for the toy task's 5 bits.
- **The scale bits are still a cliff.** The same model that shrugs off 0 dB noise
  dies from a handful of flipped block scales. Bursts delayed the failure (fewer
  error events for the same BER) but did not prevent it. Exponent-like bits need
  exact delivery; mantissa-like bits need almost nothing.
- **Downtime is tolerated in proportion.** 5 % is at the noise floor, 20 % costs
  about 2 %, and outage length made no difference here.

What it does not say: this is the first 400 steps per site, at a loss of 6.5, far
from converged, and one seed, so differences under about 1 % are not resolved. The
next section checks later stages. `python3 studies/lm_needs.py` redraws the figure
and prices.

## Does the need tighten later in training?

![Link cost by stage of training](results/lm_stages/fig_lm_stages.png)

The toy task needed 17 dB at convergence, so the worry was that the loose need above
is an early-training effect. `train_lm_stages.py` tests that cheaply: one 300-round
run on an ideal link, with the full state (model, replicas, outer momentum, every
optimizer) saved at rounds 100 and 300, then 40-round continuations from each saved
state through different links. Resuming is bit-exact, so the ideal continuation is
the reference, and a continuation with a different data order gives the noise floor
(0.15 % and 0.03 %).

| Link | Rounds 0-50 | Rounds 100-140 | Rounds 300-340 |
|---|---|---|---|
| noise at 10 dB SDR | +0.1 % | -0.1 % | -0.3 % |
| noise at 0 dB SDR | +0.4 % | -0.0 % | -0.2 % |
| 4 bits per value, tracked | | -0.2 % | -0.2 % |
| 2 bits per value, tracked | | -0.6 % | -0.5 % |
| 1 bit per value, tracked | -0.9 % | -0.9 % | -1.3 % |
| control: ideal link, outer step x 0.64 | | | -1.4 % |

- **No tightening through 340 rounds** (2,700 steps per site, loss 6.5 to 5.7). Noise
  as loud as the update and 1 bit per value still cost nothing.
- **The 1-bit "gain" is a step-size effect, not a better link.** The 1-bit code
  shrinks each update along its own direction by a factor of 0.64. An ideal link with
  the outer step scaled by 0.64 gains the same 1.4 %. So the outer step of 0.7 is a
  little too large at this stage, and coarse codes happen to correct it. Compare
  compressed links against a tuned baseline, or the code gets credit it has not
  earned.

Limits: one seed; 40-round continuations measure the cost of a link over a window,
not errors that might build up over thousands of rounds; the model is still far from
converged (WikiText-2 is small and the loss is still falling), so "the need never
tightens" is not shown, only "not yet". The honest range stays 1 to 5 bits.

## Mantissa-only compression: where should the bits go?

A researcher who worked on DiLoCo suggested a more general frame than "some lanes
with lighter FEC": compress only the mantissa of the outer updates and keep sign and
exponent exact. `xdc.channels.MantissaQuant` does that per value, and
`studies/mantissa.py` compares it with the block format, which shares one exponent
across 32 values.

![Mantissa-only against block exponent](results/mantissa/fig_mantissa.png)

| Measured | Block exponent | Per-value exponent, mantissa cut |
|---|---|---|
| Toy task, cheapest code within 1 % loss (8 seeds) | 5 bits, 5.25 bits/value | 1 mantissa bit, 5.6 bits/value |
| Real Pythia-70M update, fidelity for the bits | 1.25 bits: 10.5 dB; 3.25 bits: 16 dB | 4.6 bits: 11.8 dB; 5.6 bits: 19 dB |
| Pythia-70M training, 50 rounds, 1 seed | 1.25 bits/value: -0.9 % | 4.9 bits/value (no mantissa at all): +0.7 % |

- **The rule holds.** With sign and exponent exact, training needs at most one
  mantissa bit on the toy task and none on the language model. Mantissa bits also
  shrug off errors: 7 mantissa bits at a 10 % bit error rate cost +0.4 %. No value
  can be wrong by more than a factor of two, so nothing diverges.
- **The price is the exponent.** Even with ideal entropy coding, a per-value exponent
  costs 3.6 to 3.9 bits. Sharing it across a block costs 0.25 bits and loses little,
  because neighbouring update values have similar size. On the real update a
  1.25-bit block code delivers what the 4.6-bit per-value code does.
- **So tiered lanes, fewer bits and mantissa cuts are one family:** protect the
  scale information, spend almost nothing on the rest. The block format is the
  cheap way to carry the scale; the open step is entropy coding below 1 bit per
  value and a middle ground (exponent per small group).

Limits: the toy runs do not track the downlink; the language-model numbers are one
seed, early in training; the exponent entropy assumes an ideal coder.

## How the budget is built

1. `xdc/spans.py` walks the route span by span: each amplifier adds noise for the loss
   it restores, each span adds nonlinear interference (closed-form GN model,
   Poggiolini et al., JLT 2014), and the launch power sweep finds the optimum. Uneven
   spans, lumped losses and ageing are per-span inputs. On 1000 km the walk is
   19.3 dB with amplifier noise only, -1.8 dB nonlinearity, -1.6 dB transceiver,
   -0.5 dB ageing, leaving 15.5 dB at end of life. A route with uneven spans (50 to
   110 km, 1 dB extra loss each) loses another 1.5 dB.
2. `xdc/weather.py` makes the link move in time (drift, dips, outages) and
   `xdc/transport.py` makes its errors bursty, so availability and error clustering
   are tested, not assumed.
3. `xdc/channels.py` and `studies/noise_budget.py` measure the fidelity the run needs
   and score every transport by the fidelity it delivers.
4. `xdc/budget.py` and `studies/link_budget.py` put the two together and price each
   option against the Shannon limit (`xdc/limits.py`).

Assumptions that are choices, not measurements: SNR drift of 0.5 dB standard
deviation, 0.5 dB repair loss per span and 0.5 dB noise-figure rise at end of life,
oFEC-class FEC at 25 % overhead with a 2e-2 threshold, 21 dB transceiver SNR.

The span model corrects one term of the older closed form in `xdc/optics.py`, which
used half the asymptotic effective length and so overstated nonlinear noise: it
reads 0.5 dB low at 1000 km (15.4 vs 16.0 dB). Results produced with `xdc/optics.py`
(everything below this section) are therefore slightly pessimistic about SNR.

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

## Pythia-410M (8 seeds)

Same setup with `EleutherAI/pythia-410m` (405M parameters), 30 sync rounds of 8 local
steps. Seeds 0 and 1 ran on a free Kaggle T4 (`kaggle/pythia410m_kaggle.ipynb`), seeds
2 to 7 on V100s of the UCSB CSC Pod cluster (`cluster/pod/train_410m_seeds.sbatch`).
Loss on the ideal link falls from 3.81 to 3.09.

![Pythia-410M, 8 seeds](results/hf_410m/fig_hf_410m_seeds.png)

| Link | Seeds | Final validation loss, mean (sd) | vs ideal, same seed: mean ± 95 % interval (range) |
| --- | --- | --- | --- |
| fp32, ideal link | 8 | 3.0919 (0.0064) | baseline |
| Tiered lanes at 1000 km end-of-life BER | 8 | 3.0919 (0.0065) | +0.001 % ± 0.034 (-0.04 to +0.07) |
| Tiered lanes, stress (LSBs 1e-1, mid 1e-2, sign+MSB 1e-3) | 7 | 3.0911 (0.0060) | +0.005 % ± 0.012 (-0.01 to +0.02) |
| mx8, error-free link | 6 | 3.0899 (0.0052) | +0.009 % ± 0.024 (-0.03 to +0.04) |
| bf16, every bit exposed at BER 1e-6 | 7 | none finished | 7 of 7 diverged in round 1 |

What this says:

- **No penalty we can measure.** Every interval includes zero. With 8 seeds the
  end-of-life link is within about 0.04 % of the ideal link, and the stress link
  (errors on one in ten of the low bits) within about 0.02 %.
- **The noise floor is the seeds, not the link.** The ideal link alone moves 0.21 %
  from seed to seed (the grey band), about five times the largest gap in the table.
  The comparison is only this tight because each link is compared with the ideal run
  of the same seed.
- **The errors do not pile up.** The largest gap at any round, in any seed, was
  0.08 %, and the mean gap is flat over the 30 syncs.
- **Exposing every bit of bf16 is fatal every time**, at a bit-error rate ten
  thousand times lower than the low bits of the tiered link shrug off.

What it does not say: this is 30 syncs of fine-tuning a pretrained model with small
updates, not training to convergence, and the toy task suggests the need tightens
late in training. It also does not rescue tiered lanes as a capacity gain: the
error-free 8-bit row is just as close to ideal, and the link budget above shows that
sending fewer bits beats exposing low bits to errors. The lower mean loss in the mx8
and stress rows is not an improvement; those rows are missing seed 0 or seeds 0 and 1,
which were on the high side (Kaggle stopped starting new configs after 8.5 h).

`python3 studies/hf_410m_seeds.py` rebuilds the table and figure in seconds. Per-seed
curves: `results/hf_results_410m.json` (seeds 0, 1) and `results/pod/` (seeds 2 to 7,
with the job logs). Summary: `results/hf_410m/summary.json`.

## Pythia-1B (2 seeds)

Same setup with `EleutherAI/pythia-1b` (1012M parameters), 30 sync rounds, two seeds on
V100s of the UCSB CSC Pod cluster (`cluster/pod/train_1b.sbatch`, about 19 GB of GPU
memory at peak). Loss on the ideal link falls from 3.64 to 2.94.

![Pythia-1B, 2 seeds](results/hf_1b/fig_hf_1b_seeds.png)

| Link | Final validation loss, seed 0 / seed 1 | vs ideal, same seed |
| --- | --- | --- |
| fp32, ideal link | 2.9415 / 2.9385 | baseline |
| mx8, error-free link | 2.9415 / 2.9380 | +0.00 % / -0.02 % |
| Tiered lanes at 1000 km end-of-life BER | 2.9420 / 2.9409 | +0.02 % / +0.08 % |
| Tiered lanes, stress (LSBs 1e-1, mid 1e-2, sign+MSB 1e-3) | 2.9440 / 2.9389 | +0.09 % / +0.02 % |
| bf16, every bit exposed at BER 1e-6 | none finished | 2 of 2 diverged in round 1 |

What this says:

- **The pattern holds at a billion parameters.** Low-bit errors cost under 0.1 % of
  final loss in both seeds, and exposing every bit of bf16 still kills the run in
  round 1.
- **There may be a small real cost here, unlike at 410M.** All four tiered gaps are
  positive, the tiered curves sit about 0.05 % above ideal for most of the run and
  touched 0.28 % in one seed at round 4, while the error-free 8-bit link stays within
  0.03 % throughout. That points at the bit errors, not the 8-bit format. It is a
  hint, not a finding: the 410M gaps ranged from -0.04 to +0.07 % seed to seed, and
  four small positives from two seeds would not be surprising by chance.
- **The gap does not grow.** It is no larger at round 30 than at round 5.

What it does not say: two seeds give no usable error bar (a 95 % interval on two
points is ±0.4 %), so no size trend from 160M to 1B can be claimed in either
direction. Same caveats as 410M: 30 syncs of fine-tuning, and no capacity case for
tiered lanes over simply sending fewer bits.

`python3 studies/hf_410m_seeds.py --model 1b` rebuilds the figure. Per-seed curves and
job logs: `results/pod/`. Summary: `results/hf_1b/summary.json`.

## Bursty vs scattered link errors (toy task, 8 seeds)

Real links do not fail one bit at a time: an uncorrected FEC codeword or a lost
carrier lock corrupts a run of neighbouring bits. `xdc.transport.Burst` clusters
errors while holding the average bit-error rate fixed, so the only thing that
changes is where the bad bits land. `python3 exp_bursts.py` (~7 min on 4 cores)
trains through scattered errors, random-data bursts of 64 / 1024 / 16384 bits, and
uncorrected RS(544,514) frames (5440 bits, 0.4 % of them wrong).

| Exposed bits | Scattered | Bursty, same average BER | Reading |
| --- | --- | --- | --- |
| mx8, 5 low magnitude bits, BER 1e-1 | +2.8 % loss | +1.3 % to +2.5 % | No measurable difference |
| mx8, all 8 element bits, BER 1e-2 | +4.6 % | +6.1 % to +7.0 % | Bursts cost somewhat more (paired difference 1.6 to 2.5 points, se about 1) |
| mx8, all 8 element bits, BER 3e-2 | +19 % | +23 % to +27 % | Same direction |
| mx8 block scales, BER 1e-3 | 8 of 8 runs diverged | 7 of 8 (64 b), 4 of 8 (1 kb), 0 of 8 (16 kb) | Damage follows the number of error events, not the number of bad bits |
| bf16, all bits, BER 1e-5 | 8 of 8 diverged | 8 of 8 (64 b), 3 of 8 (1 kb), 0 of 8 (16 kb) | Same |

Two consequences for a link budget. For bits whose errors are bounded (mx8
elements) the average BER is a fair currency: clustering changes the loss by tens
of percent of the penalty, not by orders of magnitude. For bits whose errors are
unbounded (block scales, bf16 exponents) BER is the wrong currency: one event is
enough to wreck a run whether it flips 1 bit or 8000, so the budget line has to be
an event rate (errored frames per sync), which is how FEC is already specified.

Limits: the model has 22k parameters, so a 16 kb burst covers 9 % of an update and
the rare-burst cells (hollow markers in the figure, under 3 expected bursts per
run) are mostly luck. No receiver-side clipping or outlier rejection is applied.
Burst lengths and densities are illustrative, not measured from a transceiver.
Data: `results/burst_results.json`.

![burst vs scattered](results/fig5_burst_vs_scattered.png)

## A link that changes over time (toy task, 8 seeds, 80 rounds)

`xdc/weather.py` makes the link move: slow SNR drift (mean-reverting, in dB), short
dips, and hard outages. A site whose link is down sits the round out and is handed
the current global model when it returns. `python3 exp_weather.py` (~8 min).

How much downtime training tolerates (per-site link, extra final loss vs always up):

| Share of rounds down | Short outages (about 1 round) | Long outages (about 8 rounds) |
| --- | --- | --- |
| 2 % | +0.8 % (se 1.3) | +0.4 % (se 1.0) |
| 5 to 7 % | -0.2 % (se 1.1) | +1.6 % (se 0.8) |
| 10 % | +2.4 % (se 1.1) | +3.8 % (se 1.7) |
| 21 to 25 % | +6.7 % (se 1.7) | +15.9 % (se 3.9) |
| 41 to 45 % | +18.6 % (se 2.6) | +39.8 % (se 10.7) |

How much SNR margin a conventional error-free lane needs (1000 km SSMF, nominal SNR
15.4 dB, drift correlation 10 rounds plus a 2 dB dip every 50 rounds on average):

| Provisioned margin | Format, rate per wavelength | Calm link (drift 0.5 dB) | Rough link (drift 1 dB) |
| --- | --- | --- | --- |
| 3 dB (today) | 8QAM/16QAM 75 %, 780 Gb/s | 0.7 % down, +0.6 % (se 0.9) | 0.6 % down, +0.9 % (se 1.2) |
| 2 dB | 16QAM, 832 Gb/s (+7 %) | 0.7 % down, +0.6 % (se 0.9) | 0.7 % down, +1.2 % (se 0.8) |
| 1 dB | 16QAM/32QAM 25 %, 884 Gb/s (+13 %) | 0.9 % down, +0.6 % (se 0.7) | 3.1 % down, +1.4 % (se 1.5) |
| 0.5 dB | 16QAM/32QAM 50 %, 936 Gb/s (+20 %) | 3.5 % down, +2.1 % (se 1.5) | 17 % down, +8.7 % (se 2.7) |
| 0 dB | 16QAM/32QAM 75 %, 988 Gb/s (+27 %) | 28 % down, +14.8 % (se 3.2) | 36 % down, +31.7 % (se 8.5) |

Reading: a few percent of downtime per site is inside the seed noise (about 1 %),
and the same downtime hurts roughly twice as much when it comes in long outages.
Carrier links are engineered for 99.99 % availability or better; this workload
looks content with about 97 to 99 %. Spending that slack on margin buys 7 to 13 %
more rate per wavelength here, with the safe margin set by about two standard
deviations of the drift.

Limits: toy model; time is counted in rounds, so the drift correlation time and
outage lengths are free parameters, not measured values; a cut-off site's work is
thrown away (no catch-up); the penalty at high downtime includes the lost compute,
not only the lost communication; losses are compared at equal rounds, not equal
wall-clock, so the faster link gets no credit for finishing sooner. Data:
`results/weather_results.json`.

![link weather](results/fig6_link_weather.png)

## Where this started: tiered lanes

The first version of this project loaded each significance tier of an 8-bit format
onto its own optical lane. The findings below are correct as measured, but the
headline gain is against an 8-bit baseline and disappears against 5-bit updates.

| Finding | Number |
| --- | --- |
| Training payload per wavelength vs an error-free link | +16 % to +29 % (80 km to 4000 km SSMF) |
| Extra final loss at the worst-case (end-of-life) bit-error rates | about 1 % or less; 0 of 56 verification runs diverged |
| Bits that must arrive error-free | ~3 % (the shared block scales) |
| BER tolerated by the 5 low magnitude bits (61 % of payload) | ~1e-1 |
| bf16 with every bit exposed equally | 24x worse loss at BER 1e-7, diverges at 1e-6 |
| Past the 3 dB margin (1000 km) | error-free link is down at 3.5 dB; tiered link keeps training at +28 % loss (4 dB) until lanes are remapped |

![capacity vs distance](results/fig2_capacity_vs_distance.png)

## Run

```bash
pip install -r requirements.txt
python3 experiments.py --quick   # ~30 s smoke test
python3 experiments.py           # full run, ~5 min on 4 cores -> results/
python3 studies/link_budget.py   # the link budget chart, seconds, no training
python3 exp_bursts.py            # bursty vs scattered errors, ~7 min on 4 cores
python3 exp_weather.py           # downtime and margin on a time-varying link, ~8 min
python3 -m pytest -q tests       # unit tests
python3 train_hf.py --rounds 15   # Pythia-70M through the link, ~80 min on 4 CPU cores
python3 train_hf.py --model EleutherAI/pythia-160m --rounds 30 --seed 1 --only "fp32,end-of-life,stress" \
    --out results/hf_results_160m.json   # ~3 h per seed, needs ~10 GB RAM; reruns skip finished configs
python3 train_hf.py --model EleutherAI/pythia-410m --rounds 30 --device cuda \
    --out results/hf_results_410m.json   # ~1.2 h (ideal) to ~2.2 h (tiered) per config on a T4
```

## Layout

| Path | Contents |
| --- | --- |
| `xdc/spans.py` | Span-by-span line model: per-span ASE and NLI, launch power sweep, uneven routes, ageing |
| `xdc/budget.py` | Link budget for learning: dB walk, margins from availability, transports priced against Shannon |
| `studies/` | Fidelity harness, long-horizon drift, and the link budget study; see `studies/README.md` |
| `xdc/optics.py` | GN-model link physics (ASE + NLI), SSMF / hollow-core presets, M-QAM BER, hybrid formats, FEC profiles |
| `xdc/transport.py` | bf16 / mx8 encoding, bit-exact error injection, two-lane and tiered links |
| `xdc/diloco.py` | NumPy DiLoCo across K non-IID sites, link errors on uplink and downlink |
| `xdc/planner.py` | Significance-aware bit loading per tier; wall-clock / utilization model |
| `train_lm.py` | DiLoCo from scratch on a Pythia architecture through measured channels (noise, K-bit, outages, bursts); `studies/lm_needs.py` draws and prices the result |
| `train_lm_stages.py` | One long ideal-link run with saved states, then short continuations through each link from rounds 100 and 300; `studies/lm_stages.py` draws the result |
| `train_hf.py` | DiLoCo on a Hugging Face causal LM (Pythia) with every inter-site update sent through the simulated link |
| `studies/hf_410m_seeds.py` | Combines the Pythia-410M seeds (Kaggle and Pod), or the Pythia-1B seeds with `--model 1b`, into the tables and figures above |
| `kaggle/pythia410m_kaggle.ipynb` | Self-contained Kaggle notebook (writes `xdc/` and `train_hf.py`, runs 410M on a T4) |
| `xdc/weather.py` | Time-varying link: SNR drift, dips, outages; conventional lane with a chosen margin; per-round link schedule |
| `exp_weather.py` | Downtime tolerance and margin trade-off; writes `results/weather_results.json` and figure 6 |
| `exp_bursts.py` | Bursty vs scattered errors at equal average BER; writes `results/burst_results.json` and figure 5 |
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

"""A link that changes over time: slow SNR drift, short dips, hard outages.

`xdc.optics` gives one SNR number for a link. A real link moves around it:

  * slow drift   - temperature, ageing, amplifier tilt, slow polarization-
                   dependent loss. Modelled as an Ornstein-Uhlenbeck process in
                   dB (mean-reverting random walk) with a chosen spread and
                   correlation time.
  * short dips   - fast polarization transients (lightning, vibration) and
                   transient PDL. Poisson arrivals, exponential depth in dB.
  * hard outages - fibre cut, amplifier failure, protection switch. A two-state
                   (up/down) Markov chain with a chosen unavailability and mean
                   outage length.

Time is counted in sync rounds. The model says nothing about how many seconds a
round is; the correlation time and outage length are free parameters.

`ThresholdLane` turns an SNR trace into what a conventional transceiver does
with it: a format picked for (nominal SNR - margin) delivers error-free while
the SNR stays above its FEC threshold and delivers nothing below it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .optics import SD_FEC, FecProfile, LineSystem, best_lane, hybrid_ber, hybrid_menu, optimum_snr

DOWN = "down"   # link state: nothing is delivered this round


@dataclass(frozen=True)
class Weather:
    drift_sigma_db: float = 0.5     # long-run standard deviation of the slow drift
    drift_tau_rounds: float = 10.0  # correlation time of the drift
    dip_rate: float = 0.0           # short dips per round
    dip_mean_db: float = 2.0        # mean dip depth
    unavailability: float = 0.0     # long-run fraction of rounds in hard outage
    outage_mean_rounds: float = 1.0


def snr_penalty_db(w: Weather, n_rounds: int, rng: np.random.Generator) -> np.ndarray:
    """SNR penalty per round in dB (positive = worse than nominal)."""
    pen = np.zeros(n_rounds)
    if w.drift_sigma_db > 0:
        rho = math.exp(-1.0 / w.drift_tau_rounds)
        x = rng.normal(0, w.drift_sigma_db)           # start in the stationary state
        for t in range(n_rounds):
            pen[t] = x
            x = rho * x + math.sqrt(1 - rho * rho) * rng.normal(0, w.drift_sigma_db)
    if w.dip_rate > 0:
        hit = rng.random(n_rounds) < w.dip_rate
        pen = pen + hit * rng.exponential(w.dip_mean_db, n_rounds)
    return pen


def outage_mask(w: Weather, n_rounds: int, rng: np.random.Generator) -> np.ndarray:
    """True where the link is in hard outage (two-state Markov chain)."""
    q = w.unavailability
    if q <= 0:
        return np.zeros(n_rounds, bool)
    p_recover = 1.0 / max(w.outage_mean_rounds, 1.0)
    p_fail = min(1.0, q * p_recover / (1 - q))
    down = rng.random() < q
    out = np.zeros(n_rounds, bool)
    for t in range(n_rounds):
        out[t] = down
        down = (rng.random() >= p_recover) if down else (rng.random() < p_fail)
    return out


@dataclass(frozen=True)
class ThresholdLane:
    """A conventional error-free lane provisioned with `margin_db` of SNR margin."""
    fmt: str
    gbps: float
    required_snr_db: float   # SNR at which the format just clears the FEC threshold
    nominal_snr_db: float

    @property
    def true_margin_db(self) -> float:
        return self.nominal_snr_db - self.required_snr_db

    def is_up(self, penalty_db) -> np.ndarray:
        return np.asarray(penalty_db) <= self.true_margin_db


def threshold_lane(ls: LineSystem, margin_db: float, fec: FecProfile = SD_FEC) -> ThresholdLane:
    snr0 = optimum_snr(ls)[0]
    lane = best_lane(ls, 1e-15, margin_db, fecs=(fec,))
    mods, w = next((m, w) for n, _, m, w in hybrid_menu() if n == lane["format"])
    lo, hi = 0.0, 40.0
    for _ in range(50):   # bisect the SNR where pre-FEC BER meets the FEC threshold
        mid = (lo + hi) / 2
        if hybrid_ber(mods, w, 10 ** (mid / 10)) > fec.ber_threshold:
            lo = mid
        else:
            hi = mid
    return ThresholdLane(lane["format"], lane["gbps"], hi, 10 * math.log10(snr0))


class Schedule:
    """Per-round, per-site link state for `run_diloco`: an `up` matrix
    [round, site]; up rounds use `link` (None = ideal), others deliver nothing."""

    def __init__(self, up: np.ndarray, link=None):
        self.up = np.asarray(up, bool)
        self.link = link

    def state(self, rnd: int, site: int):
        return self.link if self.up[rnd, site] else DOWN

    @property
    def unavailability(self) -> float:
        return float(1 - self.up.mean())


def weather_schedule(w: Weather, n_rounds: int, n_sites: int, seed: int,
                     lane: ThresholdLane | None = None, link=None) -> Schedule:
    """Independent weather on each site's link to the hub. With a `lane`, a
    round is also lost whenever the SNR penalty exceeds the lane's margin."""
    rng = np.random.default_rng(seed + 20_000)
    up = np.ones((n_rounds, n_sites), bool)
    for s in range(n_sites):
        up[:, s] &= ~outage_mask(w, n_rounds, rng)
        if lane is not None:
            up[:, s] &= lane.is_up(snr_penalty_db(w, n_rounds, rng))
    return Schedule(up, link)

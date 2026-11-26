"""Coherent optical link model for inter-datacenter (scale-across) fiber.

Physics layer of the simulator:
  * Closed-form Gaussian-Noise (GN) model for amplified spans (ASE + Kerr NLI),
    with optimum launch power found numerically.
  * Standard single-mode fiber (SSMF) and hollow-core fiber (HCF) presets.
  * Exact Gray-coded square/cross M-QAM pre-FEC BER vs SNR.
  * Format selection under an FEC threshold and an operator SNR margin.

All quantities are SI unless the name says otherwise.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

H_PLANCK = 6.62607015e-34
C_LIGHT = 299_792_458.0
NU_1550 = C_LIGHT / 1550e-9


@dataclass(frozen=True)
class Fiber:
    name: str
    alpha_db_per_km: float       # attenuation
    gamma_per_w_km: float        # Kerr nonlinearity coefficient
    beta2_ps2_per_km: float      # |group velocity dispersion|
    group_index: float           # sets latency
    span_km: float = 80.0        # amplifier spacing

    @property
    def latency_us_per_km(self) -> float:
        return self.group_index / C_LIGHT * 1e3 * 1e6


SSMF = Fiber("SSMF (G.652)", 0.20, 1.3, 21.7, 1.468, 80.0)
# Nested antiresonant nodeless HCF (DNANF-class). Nonlinearity is ~3 orders of
# magnitude lower; dispersion ~ 2-3 ps/nm/km; light travels at ~c.
HCF = Fiber("Hollow-core (DNANF)", 0.11, 1.3e-3, 3.0, 1.0026, 80.0)


@dataclass(frozen=True)
class LineSystem:
    fiber: Fiber = SSMF
    distance_km: float = 600.0
    amp_nf_db: float = 5.0
    symbol_rate_gbd: float = 130.0     # 800G-class coherent
    channel_spacing_ghz: float = 150.0
    optical_bw_thz: float = 4.8        # C-band ~4.8 THz, C+L ~ 9.6-12 THz
    transceiver_snr_db: float = 21.0   # implementation (TRx) SNR ceiling

    @property
    def n_spans(self) -> int:
        return max(1, math.ceil(self.distance_km / self.fiber.span_km))

    @property
    def n_channels(self) -> int:
        return int(self.optical_bw_thz * 1e3 // self.channel_spacing_ghz)

    @property
    def latency_ms(self) -> float:
        return self.distance_km * self.fiber.latency_us_per_km / 1e3


def _gn_terms(ls: LineSystem):
    f = ls.fiber
    span_m = ls.distance_km * 1e3 / ls.n_spans
    alpha = f.alpha_db_per_km / (10 * math.log10(math.e)) / 1e3   # 1/m (power)
    gain = math.exp(alpha * span_m)
    rs = ls.symbol_rate_gbd * 1e9
    nf = 10 ** (ls.amp_nf_db / 10)
    # ASE noise power in the signal bandwidth, all spans
    p_ase = ls.n_spans * nf * H_PLANCK * NU_1550 * (gain - 1) * rs
    # Closed-form GN (Poggiolini, incoherent span accumulation), Nyquist-ish WDM
    gamma = f.gamma_per_w_km / 1e3
    beta2 = f.beta2_ps2_per_km * 1e-27
    l_eff = (1 - math.exp(-alpha * span_m)) / alpha
    l_eff_a = 1 / (2 * alpha)
    b_wdm = ls.n_channels * ls.channel_spacing_ghz * 1e9
    asinh_term = math.asinh(0.5 * math.pi ** 2 * beta2 * l_eff_a * b_wdm ** 2)
    # P_NLI = eta * P^3 per channel, with P = G * Rs (PSD G)
    eta_span = (8 / 27) * gamma ** 2 * l_eff ** 2 * asinh_term / (math.pi * beta2 * l_eff_a) / rs ** 2
    eta = ls.n_spans * eta_span
    return p_ase, eta


def snr_at_power(ls: LineSystem, p_ch_dbm: float) -> float:
    p_ase, eta = _gn_terms(ls)
    p = 1e-3 * 10 ** (p_ch_dbm / 10)
    snr_line = p / (p_ase + eta * p ** 3)
    snr_trx = 10 ** (ls.transceiver_snr_db / 10)
    return 1 / (1 / snr_line + 1 / snr_trx)


def optimum_snr(ls: LineSystem) -> tuple[float, float]:
    """Return (best SNR [linear], optimum launch power [dBm/ch])."""
    p_ase, eta = _gn_terms(ls)
    p_opt = (p_ase / (2 * eta)) ** (1 / 3)
    p_opt_dbm = 10 * math.log10(p_opt / 1e-3)
    p_opt_dbm = min(p_opt_dbm, 10.0)  # practical per-channel ceiling (HCF case)
    return snr_at_power(ls, p_opt_dbm), p_opt_dbm


# ---------------------------------------------------------------- modulation

def _erfc(x):
    x = np.asarray(x, dtype=float)
    return np.vectorize(math.erfc)(x)


def qam_ber(m: int, snr_lin) -> np.ndarray:
    """Approximate Gray-coded M-QAM BER on AWGN vs per-symbol SNR (Es/N0)."""
    snr_lin = np.asarray(snr_lin, dtype=float)
    k = math.log2(m)
    if m == 2:  # BPSK
        return 0.5 * _erfc(np.sqrt(snr_lin))
    if m == 4:
        return 0.5 * _erfc(np.sqrt(snr_lin / 2))
    # General square-QAM approximation, also used for 8QAM / cross QAM
    # (within ~0.5 dB of exact for the BER range of interest, 1e-4..3e-2).
    arg = np.sqrt(3 * snr_lin / (2 * (m - 1)))
    return np.clip((4 / k) * (1 - 1 / math.sqrt(m)) * 0.5 * _erfc(arg), 0, 0.5)


FORMATS = {  # name: (M, bits per symbol per polarization)
    "BPSK": (2, 1), "QPSK": (4, 2), "8QAM": (8, 3), "16QAM": (16, 4),
    "32QAM": (32, 5), "64QAM": (64, 6), "128QAM": (128, 7), "256QAM": (256, 8),
}


@dataclass(frozen=True)
class FecProfile:
    name: str
    overhead: float          # e.g. 0.25 -> 25 % redundancy
    ber_threshold: float     # pre-FEC BER the code cleans to ~error-free


SD_FEC = FecProfile("oFEC / SD-FEC (~25 %)", 0.25, 2.0e-2)
HD_FEC = FecProfile("Staircase HD-FEC (~7 %)", 0.067, 4.5e-3)
NO_FEC = FecProfile("Uncoded", 0.0, 1.0)


def post_fec_ber(pre_ber: float, fec: FecProfile) -> float:
    """Waterfall approximation: ~0 below threshold, then steeply rising.

    Above threshold a hard-decision code loses its grip quickly; we model the
    residual as the pre-FEC BER scaled by how far past the cliff we are.
    For the uncoded profile this is just the raw BER.
    """
    if fec is NO_FEC:
        return pre_ber
    if pre_ber <= fec.ber_threshold:
        return 1e-15
    ratio = pre_ber / fec.ber_threshold
    return float(min(pre_ber, 1e-6 * ratio ** 12))


@dataclass
class Channel:
    fmt: str
    fec: FecProfile
    snr_db: float
    pre_ber: float
    post_ber: float
    net_gbps: float   # per wavelength, dual polarization, after FEC


def channel_rate(ls: LineSystem, fmt: str, fec: FecProfile) -> float:
    _, bits = FORMATS[fmt]
    return 2 * bits * ls.symbol_rate_gbd / (1 + fec.overhead)


def best_reliable_channel(ls: LineSystem, margin_db: float, fec: FecProfile = SD_FEC) -> Channel:
    """Classic engineering rule: highest format whose BER at (SNR - margin)
    still clears the FEC threshold. This is how links are provisioned today."""
    snr, _ = optimum_snr(ls)
    snr_db = 10 * math.log10(snr)
    design = 10 ** ((snr_db - margin_db) / 10)
    best = None
    for name, (m, _) in FORMATS.items():
        if qam_ber(m, design) <= fec.ber_threshold:
            best = name
    if best is None:
        raise ValueError("link infeasible even with QPSK at this margin")
    pre = float(qam_ber(FORMATS[best][0], snr))
    return Channel(best, fec, snr_db, pre, post_fec_ber(pre, fec), channel_rate(ls, best, fec))


def channel_for(ls: LineSystem, fmt: str, fec: FecProfile, snr_penalty_db: float = 0.0) -> Channel:
    snr, _ = optimum_snr(ls)
    snr_db = 10 * math.log10(snr) - snr_penalty_db
    pre = float(qam_ber(FORMATS[fmt][0], 10 ** (snr_db / 10)))
    return Channel(fmt, fec, snr_db, pre, post_fec_ber(pre, fec), channel_rate(ls, fmt, fec))


def fiber_capacity_tbps(ls: LineSystem, ch: Channel) -> float:
    return ls.n_channels * ch.net_gbps / 1e3


# ------------------------------------------------- time-domain hybrid formats
# Real transceivers reach fine rate granularity with probabilistic shaping or
# time-domain hybrid QAM (TDHQ). We model TDHQ: a fraction f of symbols uses
# the next-larger constellation. Bits/symbol and BER interpolate accordingly.

def hybrid_menu(steps: int = 4):
    names = list(FORMATS)
    menu = []
    for i, n in enumerate(names):
        m1, b1 = FORMATS[n]
        menu.append((n, b1, (m1,), (1.0,)))
        if i + 1 < len(names):
            m2, b2 = FORMATS[names[i + 1]]
            for k in range(1, steps):
                f = k / steps
                bits = (1 - f) * b1 + f * b2
                w1, w2 = (1 - f) * b1 / bits, f * b2 / bits
                menu.append((f"{n}/{names[i + 1]} {int(f * 100)}%", bits, (m1, m2), (w1, w2)))
    return menu


def hybrid_ber(mods, weights, snr_lin) -> float:
    return float(sum(w * qam_ber(m, snr_lin) for m, w in zip(mods, weights)))


def best_lane_at_snr(snr_bol: float, snr_eol: float, symbol_rate_gbd: float, max_post_ber: float,
                     fecs=None, max_bits=8):
    """Highest-rate (format, FEC) whose post-FEC BER at the design SNR `snr_eol`
    (linear) stays <= max_post_ber. `snr_bol` only sets the reported BOL BER."""
    fecs = fecs or (SD_FEC, HD_FEC, NO_FEC)
    best = None
    for fec in fecs:
        for name, bits, mods, w in hybrid_menu():
            if bits > max_bits:
                continue
            post_eol = post_fec_ber(hybrid_ber(mods, w, snr_eol), fec)
            if post_eol > max_post_ber:
                continue
            rate = 2 * bits * symbol_rate_gbd / (1 + fec.overhead)
            if best is None or rate > best["gbps"]:
                best = {"format": name, "fec": fec.name, "gbps": rate,
                        "ber_bol": post_fec_ber(hybrid_ber(mods, w, snr_bol), fec), "ber_eol": post_eol}
    return best


def best_lane(ls: LineSystem, max_post_ber: float, margin_db: float, fecs=None, max_bits=8):
    """Highest-rate (format, FEC) whose post-FEC BER at end of life
    (SNR - margin) stays <= max_post_ber. Returns dict with BOL/EOL BERs."""
    snr, _ = optimum_snr(ls)
    return best_lane_at_snr(snr, snr / 10 ** (margin_db / 10), ls.symbol_rate_gbd, max_post_ber, fecs, max_bits)

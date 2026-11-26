"""Span-by-span line model: every amplifier and every span accounted for.

`xdc.optics` treats a link as N identical spans and returns one SNR at the
optimum launch power. This module keeps each span separate, so a route can have
uneven span lengths, lumped losses (connectors, splices, repairs) and different
amplifiers, and so the SNR can be swept against launch power.

Per span, with the closed-form GN model of Poggiolini et al., "The GN-model of
fiber non-linear propagation and its applications", JLT 2014:

  ASE   P_ase = NF * h * nu * (G - 1) * Rs          the amplifier restores the span loss G
  NLI   P_nli = eta * P^3, with (eq. 37, ideal Nyquist-WDM, centre channel)
        eta = (8/27) gamma^2 L_eff^2 asinh((pi^2/2) |b2| L_eff,a B_wdm^2) / (pi |b2| L_eff,a) / Rs^2
  spans add incoherently, then the total grows as N^eps (eq. 18; closed form eq. 41)

The paper writes loss as a *field* coefficient alpha (power falls as
exp(-2 alpha z)), so L_eff,a = 1/(2 alpha_field) = 1/alpha_power. This module
works in power units throughout. `xdc.optics._gn_terms` uses 1/(2 alpha_power)
for L_eff,a, which overstates NLI; see `closed_form_gap_db`.

The generalized SNR (GSNR) combines ASE, NLI and the transceiver's own noise:
1/SNR = (P_ase + P_nli)/P + 1/SNR_trx.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .optics import C_LIGHT, H_PLANCK, NU_1550, SSMF, Fiber, LineSystem, optimum_snr

_NP_PER_DB = math.log(10) / 10


@dataclass(frozen=True)
class Span:
    length_km: float
    fiber: Fiber = SSMF
    lumped_loss_db: float = 0.0   # connectors, splices, repairs
    amp_nf_db: float = 5.0

    @property
    def loss_db(self) -> float:
        return self.length_km * self.fiber.alpha_db_per_km + self.lumped_loss_db


@dataclass(frozen=True)
class Route:
    spans: tuple
    symbol_rate_gbd: float = 130.0
    channel_spacing_ghz: float = 150.0
    optical_bw_thz: float = 4.8
    transceiver_snr_db: float = 21.0

    @property
    def distance_km(self) -> float:
        return sum(s.length_km for s in self.spans)

    @property
    def b_wdm_hz(self) -> float:
        return int(self.optical_bw_thz * 1e3 // self.channel_spacing_ghz) * self.channel_spacing_ghz * 1e9

    @property
    def latency_ms(self) -> float:
        return sum(s.length_km * s.fiber.latency_us_per_km for s in self.spans) / 1e3


def uniform_route(ls: LineSystem) -> Route:
    """The same link `xdc.optics` describes: equal spans, no lumped loss."""
    n = ls.n_spans
    return Route(tuple(Span(ls.distance_km / n, ls.fiber, 0.0, ls.amp_nf_db) for _ in range(n)),
                 ls.symbol_rate_gbd, ls.channel_spacing_ghz, ls.optical_bw_thz, ls.transceiver_snr_db)


def uneven_route(distance_km: float, fiber: Fiber = SSMF, seed: int = 0, span_min_km: float = 50.0,
                 span_max_km: float = 110.0, lumped_loss_db: float = 1.0, **kw) -> Route:
    """A route whose huts are where the real estate was: span lengths uniform in
    [min, max] and a fixed lumped loss per span."""
    rng = np.random.default_rng(seed)
    lengths, left = [], distance_km
    while left > span_max_km:
        lengths.append(float(rng.uniform(span_min_km, span_max_km)))
        left -= lengths[-1]
    lengths.append(left)
    return Route(tuple(Span(l, fiber, lumped_loss_db) for l in lengths), **kw)


def aged(route: Route, repair_db_per_span: float = 0.5, nf_ageing_db: float = 0.5) -> Route:
    """End of life: every span has picked up repair splices and its amplifier is noisier."""
    return replace(route, spans=tuple(replace(s, lumped_loss_db=s.lumped_loss_db + repair_db_per_span,
                                              amp_nf_db=s.amp_nf_db + nf_ageing_db) for s in route.spans))


def _asinh_term(route: Route, fiber: Fiber):
    alpha = fiber.alpha_db_per_km * _NP_PER_DB / 1e3          # power attenuation, 1/m
    beta2 = fiber.beta2_ps2_per_km * 1e-27
    l_eff_a = 1 / alpha
    return alpha, beta2, l_eff_a, math.asinh(0.5 * math.pi ** 2 * beta2 * l_eff_a * route.b_wdm_hz ** 2)


def span_ase_w(route: Route, s: Span) -> float:
    gain = 10 ** (s.loss_db / 10)
    return 10 ** (s.amp_nf_db / 10) * H_PLANCK * NU_1550 * (gain - 1) * route.symbol_rate_gbd * 1e9


def span_eta(route: Route, s: Span) -> float:
    """NLI coefficient of one span [1/W^2]: P_nli = eta * P^3 per channel."""
    alpha, beta2, l_eff_a, asinh = _asinh_term(route, s.fiber)
    gamma = s.fiber.gamma_per_w_km / 1e3
    l_eff = (1 - math.exp(-alpha * s.length_km * 1e3)) / alpha
    return (8 / 27) * gamma ** 2 * l_eff ** 2 * asinh / (math.pi * beta2 * l_eff_a) / (route.symbol_rate_gbd * 1e9) ** 2


def coherence_exponent(route: Route) -> float:
    """eps in the N^(1+eps) NLI accumulation law (GN-model paper eq. 41)."""
    s = route.spans[0]
    _, _, l_eff_a, asinh = _asinh_term(route, s.fiber)
    mean_span_m = route.distance_km * 1e3 / len(route.spans)
    return 0.3 * math.log(1 + 6 / mean_span_m * l_eff_a / asinh)


@dataclass(frozen=True)
class Gsnr:
    p_dbm: float
    ase_w: float
    nli_w: float
    snr_ase_db: float     # signal over ASE only
    snr_line_db: float    # ASE + NLI
    snr_db: float         # ... + transceiver noise: what the DSP sees
    per_span_ase_w: tuple
    per_span_nli_w: tuple


def gsnr(route: Route, p_dbm: float, coherent: bool = True) -> Gsnr:
    """GSNR at the receiver with every span launched at `p_dbm` per channel."""
    p = 1e-3 * 10 ** (p_dbm / 10)
    ase = [span_ase_w(route, s) for s in route.spans]
    growth = len(route.spans) ** coherence_exponent(route) if coherent else 1.0
    nli = [span_eta(route, s) * p ** 3 * growth for s in route.spans]
    a, n = sum(ase), sum(nli)
    line = p / (a + n)
    total = 1 / (1 / line + 10 ** (-route.transceiver_snr_db / 10))
    db = lambda x: 10 * math.log10(x)
    return Gsnr(p_dbm, a, n, db(p / a), db(line), db(total), tuple(ase), tuple(nli))


def optimum(route: Route, coherent: bool = True, max_dbm: float = 10.0) -> Gsnr:
    """Best launch power (ASE = 2 x NLI, GN-model paper eq. 29), capped at `max_dbm`."""
    g = gsnr(route, 0.0, coherent)
    eta_total = g.nli_w / 1e-9                       # at P = 1 mW, P^3 = 1e-9
    p_opt = (g.ase_w / (2 * eta_total)) ** (1 / 3)
    return gsnr(route, min(10 * math.log10(p_opt / 1e-3), max_dbm), coherent)


def power_sweep(route: Route, p_dbm, coherent: bool = True):
    return [gsnr(route, float(p), coherent) for p in p_dbm]


def closed_form_gap_db(ls: LineSystem) -> dict:
    """SNR here minus SNR from `xdc.optics` for the same uniform link, split into
    the L_eff,a correction and the coherent-accumulation term."""
    old = 10 * math.log10(optimum_snr(ls)[0])
    r = uniform_route(ls)
    return {"optics_db": old, "spans_incoherent_db": optimum(r, coherent=False).snr_db,
            "spans_db": optimum(r).snr_db, "eps": coherence_exponent(r)}

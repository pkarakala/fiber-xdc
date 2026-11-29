"""A link budget for learning.

A classic optical link budget walks from launch power to received SNR in dB and
ends with one question: is there enough margin for an error-free link at
five-nines availability? This module keeps the walk and changes the question.
The receiver is a training run, and what it needs is measured:

  * fidelity      - the signal-to-distortion ratio (SDR) an update must arrive
                    with, which fixes the bits per value worth sending;
  * availability  - the share of sync rounds a site may miss, which fixes how
                    much SNR margin has to be held against drift;
  * integrity     - the block scales must never arrive wrong *undetected*. An
                    FEC frame that fails is dropped, so it counts as downtime.

`link_budget` turns a route into the dB walk; `options` prices transports on it
in update values per second per wavelength, next to the Shannon limit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

from . import limits
from .optics import SD_FEC, best_lane_at_snr
from .spans import Route, aged, gsnr, optimum

SCALE_BITS_PER_VALUE = 8 / 32      # one 8-bit block scale per 32 values


@dataclass(frozen=True)
class Need:
    """What the training run needs from the link (measured, see experiments/link_budget.py)."""
    sdr_db: float            # update fidelity for the loss budget
    bits: int                # smallest K-bit quantizer that delivers it
    max_downtime: float      # share of rounds a site may miss


@dataclass(frozen=True)
class Assumptions:
    drift_sigma_db: float = 0.5          # slow SNR drift (standard deviation)
    repair_db_per_span: float = 0.5      # end-of-life splice loss per span
    nf_ageing_db: float = 0.5            # end-of-life amplifier noise-figure rise
    carrier_downtime: float = 1e-5       # five nines


def drift_margin_db(sigma_db: float, downtime: float) -> float:
    """Margin that keeps a Gaussian SNR drift above threshold all but `downtime` of the time."""
    return sigma_db * NormalDist().inv_cdf(1 - downtime)


def link_budget(route: Route, a: Assumptions = Assumptions()) -> dict:
    """The dB walk from launch power to the SNR the modem can count on."""
    bol = optimum(route)
    eol = gsnr(aged(route, a.repair_db_per_span, a.nf_ageing_db), bol.p_dbm)   # power stays where it was set
    rows = [
        ("Launch power per channel (dBm)", bol.p_dbm),
        ("SNR with amplifier noise only (dB)", bol.snr_ase_db),
        ("Fibre nonlinearity (dB)", bol.snr_line_db - bol.snr_ase_db),
        ("Transceiver noise (dB)", bol.snr_db - bol.snr_line_db),
        ("SNR at beginning of life (dB)", bol.snr_db),
        ("Ageing: repairs and amplifier wear (dB)", eol.snr_db - bol.snr_db),
        ("SNR at end of life (dB)", eol.snr_db),
    ]
    return {"rows": rows, "bol": bol, "eol": eol, "snr_bol_db": bol.snr_db, "snr_eol_db": eol.snr_db}


def _lane(route: Route, snr_bol_db: float, design_db: float):
    lane = best_lane_at_snr(limits.lin(snr_bol_db), limits.lin(design_db), route.symbol_rate_gbd, 1e-15, fecs=(SD_FEC,))
    return lane or {"format": "none", "fec": SD_FEC.name, "gbps": 0.0}


def options(route: Route, need: Need, a: Assumptions = Assumptions()) -> dict:
    """Price each transport in billions of update values per second per wavelength."""
    b = link_budget(route, a)
    eol = b["snr_eol_db"]
    m_carrier = drift_margin_db(a.drift_sigma_db, a.carrier_downtime)
    m_learn = drift_margin_db(a.drift_sigma_db, need.max_downtime)
    kbits = need.bits + SCALE_BITS_PER_VALUE
    safe, lean = _lane(route, b["snr_bol_db"], eol - m_carrier), _lane(route, b["snr_bol_db"], eol - m_learn)
    out = {
        "budget": b,
        "margin_carrier_db": m_carrier,
        "margin_learning_db": m_learn,
        "lane_carrier": safe,
        "lane_learning": lean,
        "gvals": {
            "bf16, error-free, five nines": safe["gbps"] / 16,
            f"{need.bits}-bit, error-free, five nines": safe["gbps"] / kbits,
            f"{need.bits}-bit, margin matched to training": lean["gbps"] / kbits,
            "Shannon limit at the needed fidelity": limits.shannon_values_per_symbol(eol, need.sdr_db) * route.symbol_rate_gbd,
        },
    }
    return out

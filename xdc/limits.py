"""Information-theoretic yardsticks for update transport.

How many weight-update values can one dual-polarisation coherent symbol carry
if the receiver only needs each value to a given signal-to-distortion ratio
(SDR)? Shannon capacity bounds the bits per symbol; the Gaussian
rate-distortion function bounds the bits per value. Their ratio is the limit
every practical scheme in this repo is measured against.
"""
from __future__ import annotations

import math


def db(x: float) -> float:
    return 10 * math.log10(x)


def lin(x_db: float) -> float:
    return 10 ** (x_db / 10)


def h2(p: float) -> float:
    """Binary entropy in bits."""
    if p <= 0 or p >= 1:
        return 0.0
    return -p * math.log2(p) - (1 - p) * math.log2(1 - p)


def capacity_bits_per_symbol(snr_db: float) -> float:
    """Shannon capacity of one dual-polarisation symbol on an AWGN channel."""
    return 2 * math.log2(1 + lin(snr_db))


def rate_bits_per_value(sdr_db: float) -> float:
    """Gaussian rate-distortion function: bits needed per value at a target SDR."""
    return max(0.0, 0.5 * math.log2(lin(sdr_db)))


def shannon_values_per_symbol(snr_db: float, sdr_db: float) -> float:
    """Upper bound on update values per dual-pol symbol (separation theorem)."""
    r = rate_bits_per_value(sdr_db)
    return math.inf if r == 0 else capacity_bits_per_symbol(snr_db) / r


def analog_values_per_symbol() -> float:
    """Uncoded amplitude mapping: one value per quadrature per polarisation."""
    return 4.0


def analog_sdr_db(snr_db: float) -> float:
    """SDR of uncoded linear (analog) transmission with an MMSE receiver.

    For a Gaussian source on a Gaussian channel with one value per real
    channel use this is exactly the Shannon optimum (Goblick, 1965).
    """
    return db(1 + lin(snr_db))


def ber_tolerance_gain_bound(fraction: float, ber: float) -> float:
    """Best possible throughput gain from letting `fraction` of the bits arrive
    with bit-error rate `ber` instead of error-free: 1 / (1 - f * H2(p))."""
    return 1 / (1 - fraction * h2(ber))

import math

import numpy as np
import pytest

from xdc.channels import Awgn, BlockQuant, Ideal, Legacy, flip_bits
from xdc.limits import (analog_sdr_db, ber_tolerance_gain_bound, capacity_bits_per_symbol, h2,
                        rate_bits_per_value, shannon_values_per_symbol)
from xdc.transport import BlockLinkErrors

# SDR of the optimum uniform quantizer on a Gaussian source (Max, 1960), in dB.
MAX_SDR_DB = {1: 4.40, 2: 9.25, 3: 14.27, 4: 19.38, 5: 24.57, 6: 29.83, 7: 35.13, 8: 40.34}


def gaussian(n=1 << 18, seed=0):
    return np.random.default_rng(seed).normal(0, 3e-4, n).astype(np.float32)


def test_ideal_is_lossless():
    ch = Ideal()
    x = gaussian(1000)
    assert np.array_equal(ch(x), x)
    assert ch.sdr_db == math.inf


@pytest.mark.parametrize("target", [-5.0, 0.0, 10.0, 25.0])
def test_awgn_hits_its_target(target):
    ch = Awgn(target, np.random.default_rng(1))
    ch(gaussian())
    assert ch.sdr_db == pytest.approx(target, abs=0.1)


@pytest.mark.parametrize("bits", range(1, 9))
def test_block_quant_matches_theory(bits):
    """Within 0.8 dB of the textbook optimum (the 8-bit scale and per-block RMS cost a little)."""
    ch = BlockQuant(bits)
    ch(gaussian())
    assert ch.sdr_db == pytest.approx(MAX_SDR_DB[bits], abs=0.8)


@pytest.mark.parametrize("bits", [1, 2, 4])
def test_stochastic_rounding_is_unbiased(bits):
    """Averaging many independent encodings of the same tensor recovers it (inside the clip range)."""
    rng = np.random.default_rng(0)
    x = np.clip(gaussian(4096), -5e-4, 5e-4)
    ch = BlockQuant(bits, rng, rounding="stochastic")
    mean = np.mean([ch(x) for _ in range(400)], axis=0)
    nearest = BlockQuant(bits)(x)
    assert np.mean((mean - x) ** 2) < 0.05 * np.mean((nearest - x) ** 2)


def test_block_quant_preserves_shape_and_handles_zeros():
    ch = BlockQuant(4)
    x = np.zeros((7, 5), np.float32)
    y = ch(x)
    assert y.shape == x.shape and np.all(np.isfinite(y)) and np.max(np.abs(y)) < 1e-8


def test_payload_errors_are_bounded():
    """Even at 50 % BER on every payload bit, no value leaves the quantizer range."""
    x = gaussian(1 << 14)
    clean = BlockQuant(4)(x)
    noisy = BlockQuant(4, np.random.default_rng(0), elem_ber=0.5)(x)
    assert np.max(np.abs(noisy)) <= np.max(np.abs(clean)) * 1.0001


def test_sign_flip_sdr():
    """Flipping only the sign at rate p adds error power 4 p E[y^2]: SDR ~ 1 / (4 p) at high resolution."""
    p = 0.01
    ch = BlockQuant(8, np.random.default_rng(0), elem_ber=(0,) * 7 + (p,))
    ch(gaussian())
    assert ch.sdr_db == pytest.approx(10 * math.log10(1 / (4 * p)), abs=0.5)


@pytest.mark.parametrize("ber", [1e-4, 1e-2, 0.3])
def test_flip_bits_rate(ber):
    codes = np.zeros(1 << 20, np.uint8)
    flip_bits(codes, 3, ber, np.random.default_rng(0))
    assert set(np.unique(codes)) <= {0, 8}
    assert np.mean(codes > 0) == pytest.approx(ber, rel=0.1)


def test_legacy_wrapper_measures_mx8():
    ch = Legacy(BlockLinkErrors(), np.random.default_rng(0), "mx8")
    ch(gaussian())
    assert 30 < ch.sdr_db < 45


def test_limits():
    assert h2(0.5) == pytest.approx(1.0)
    assert capacity_bits_per_symbol(0.0) == pytest.approx(2.0)
    assert rate_bits_per_value(6.0206) == pytest.approx(1.0, abs=1e-3)
    # matched Gaussian source and channel: analog transmission meets the Shannon bound
    snr = 14.0
    assert shannon_values_per_symbol(snr, analog_sdr_db(snr)) == pytest.approx(4.0)
    assert ber_tolerance_gain_bound(1.0, 0.11) == pytest.approx(2.0, rel=0.01)

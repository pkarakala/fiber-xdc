import numpy as np
import pytest

from xdc.channels import BlockQuant, MantissaQuant


def gauss(n=200_000, seed=0):
    return np.random.default_rng(seed).standard_normal(n).astype(np.float32)


def test_sign_and_exponent_are_exact():
    x = gauss() * np.float32(1e-3)
    for rounding in ("nearest", "stochastic"):
        y = MantissaQuant(0, np.random.default_rng(1), rounding)(x)
        assert np.all(np.sign(y) == np.sign(x))
        ratio = np.abs(y / x)
        assert ratio.min() > 0.5 and ratio.max() <= 2.0          # never off by more than one octave


def test_nearest_keeps_the_exponent_and_error_halves_per_bit():
    x = gauss()
    sdr = []
    for m in range(0, 7):
        ch = MantissaQuant(m)
        y = ch(x)
        assert np.all(np.frexp(y)[1] == np.frexp(x)[1])
        sdr.append(ch.sdr_db)
    steps = np.diff(sdr)
    assert np.all(steps > 5.5) and np.all(steps < 6.7)           # 6 dB per mantissa bit
    assert 11.5 < sdr[0] < 14.0                                  # sign + exponent alone: about 13 dB


def test_stochastic_rounding_is_unbiased():
    x = np.full(400_000, 1.3, np.float32)
    y = MantissaQuant(0, np.random.default_rng(2), "stochastic")(x)
    assert set(np.unique(y)) == {1.0, 2.0}
    assert abs(y.mean() - 1.3) < 0.005


def test_bits_per_value_counts_exponent_entropy():
    ch = MantissaQuant(2)
    ch(gauss())
    assert 1.5 < ch.exponent_entropy_bits < 3.0                  # a Gaussian spreads over a few octaves
    assert ch.bits_per_value == pytest.approx(3 + ch.exponent_entropy_bits)
    assert ch.raw_bits_per_value == 11


def test_mantissa_errors_are_bounded_and_zeros_survive():
    x = gauss()
    x[:100] = 0
    ch = MantissaQuant(4, np.random.default_rng(3), mant_ber=0.5)
    y = ch(x)
    assert np.all(y[:100] == 0)
    nz = x != 0
    assert np.all(np.sign(y[nz]) == np.sign(x[nz]))
    assert np.abs(y[nz] / x[nz]).max() < 2.0
    assert ch.sdr_db > 9                                         # garbage mantissa still leaves sign + exponent


def test_per_value_exponent_beats_block_scale_on_heavy_tails_at_equal_mantissa():
    rng = np.random.default_rng(4)
    x = (rng.standard_normal(200_000) * np.exp(2 * rng.standard_normal(200_000))).astype(np.float32)
    a, b = MantissaQuant(2), BlockQuant(3)
    a(x); b(x)
    assert a.sdr_db > b.sdr_db + 6

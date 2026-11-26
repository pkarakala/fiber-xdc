"""Burst error injection keeps the average error rate and clusters the errors."""
import numpy as np

from xdc.transport import Burst, _flip


def _errors(burst, ber, n=400_000, reps=40, seed=0):
    rng = np.random.default_rng(seed)
    z = np.zeros(n, np.uint16)
    flips, hit = 0, 0
    for _ in range(reps):
        o = _flip(z, 0xFF, ber, rng, burst)
        flips += int(np.unpackbits(o.view(np.uint8)).sum())
        hit += int((o > 0).sum())
    return flips / (n * 8 * reps), hit / (n * reps)


def test_average_ber_is_preserved():
    for burst in (None, Burst(8), Burst(1024), Burst(5440, 4e-3, geometric=False)):
        got, _ = _errors(burst, 1e-3, reps=400)
        assert abs(got / 1e-3 - 1) < 0.1, (burst, got)


def test_bursts_hit_fewer_values():
    _, scattered = _errors(None, 1e-3)
    _, bursty = _errors(Burst(1024), 1e-3)
    assert bursty < scattered / 3


def test_default_is_unchanged():
    z = np.zeros(1000, np.uint16)
    a = _flip(z, 0xFFFF, 1e-2, np.random.default_rng(1))
    b = _flip(z, 0xFFFF, 1e-2, np.random.default_rng(1), None)
    assert (a == b).all()

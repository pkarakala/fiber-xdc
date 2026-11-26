"""Update-transport channels with a measured signal-to-distortion ratio (SDR).

Every way an inter-site weight update can be distorted (quantization, bit
errors, additive noise) is modelled as a callable

    y = channel(x)

that also accumulates the signal and error power it has seen, so the SDR it
*actually delivered* can be read back afterwards. That one number lets very
different impairments be compared on a common axis.

`BlockQuant` generalises the repo's mx8 format to K bits per value. It is the
honest baseline for any error-tolerant link: if a bit can take a 10 % error
rate, the alternative is simply not to send it.
"""
from __future__ import annotations

import math

import numpy as np

# Step of the minimum-MSE uniform quantizer for a unit-variance Gaussian,
# by number of bits (Max, "Quantizing for minimum distortion", 1960).
GAUSS_STEP = {1: 1.5958, 2: 0.9957, 3: 0.5860, 4: 0.3352, 5: 0.1881, 6: 0.1041, 7: 0.0569, 8: 0.0308}
# Clip point (in block RMS) of the unbiased stochastic-rounding grid, by bits.
STOCHASTIC_CLIP = {1: 2.0, 2: 2.5, 3: 3.0, 4: 3.5, 5: 4.0, 6: 4.0, 7: 4.0, 8: 4.0}


class Channel:
    """Base class: subclasses implement `_send`; SDR bookkeeping lives here."""

    name = "channel"

    def __init__(self):
        self.signal_power = 0.0
        self.error_power = 0.0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        y = self._send(x).astype(np.float32, copy=False)
        self.signal_power += float(np.sum(np.square(x, dtype=np.float64)))
        with np.errstate(all="ignore"):
            self.error_power += float(np.sum(np.square(y.astype(np.float64) - x)))
        return y

    def _send(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @property
    def sdr_db(self) -> float:
        """Power-weighted SDR over everything sent so far (inf if lossless)."""
        if self.error_power <= 0 or not math.isfinite(self.error_power):
            return math.inf if self.error_power <= 0 else -math.inf
        return 10 * math.log10(self.signal_power / self.error_power)


class Ideal(Channel):
    name = "fp32"

    def _send(self, x):
        return x.copy()


class Awgn(Channel):
    """Additive white Gaussian noise at a fixed SDR relative to each tensor's power."""

    def __init__(self, sdr_db: float, rng: np.random.Generator):
        super().__init__()
        self.target_sdr_db = sdr_db
        self.rng = rng
        self.name = f"awgn {sdr_db:g} dB"

    def _send(self, x):
        sigma = math.sqrt(float(np.mean(np.square(x, dtype=np.float64))) / 10 ** (self.target_sdr_db / 10))
        return x + self.rng.normal(0.0, sigma, x.shape).astype(np.float32)


def flip_bits(codes: np.ndarray, bit: int, ber: float, rng: np.random.Generator) -> None:
    """Flip bit `bit` of each code independently with probability `ber`, in place."""
    if ber <= 0:
        return
    flat = codes.reshape(-1)
    if ber >= 1e-3:                       # dense: exact Bernoulli mask
        hit = rng.random(flat.size) < ber
        flat[hit] ^= flat.dtype.type(1 << bit)
    else:                                 # sparse: draw the error positions
        n = rng.binomial(flat.size, ber)
        if n:
            idx = rng.choice(flat.size, size=n, replace=False) if n < flat.size // 4 else rng.permutation(flat.size)[:n]
            flat[idx] ^= flat.dtype.type(1 << bit)


class BlockQuant(Channel):
    """K-bit block-scaled quantizer with optional bit errors.

    Values are grouped in blocks of `block`. Each block carries one 8-bit scale
    (its RMS, in quarter-octave steps). Each value is a sign bit plus K-1
    magnitude bits on the Gaussian-optimal uniform grid. A flipped payload bit
    can move a value by at most the full quantizer range, so payload errors are
    bounded; only the scale byte can do unbounded damage.

    elem_ber: one BER for every payload bit, or a length-K sequence indexed by
              bit position (0 = magnitude LSB ... K-1 = sign).
    rounding: "nearest" minimises the error power but is biased at low K (every
              small value is pushed out to the first level). "stochastic" rounds
              to a neighbouring level at random so the result is unbiased, at
              the price of more error power; its error averages out across
              sites and rounds the way link noise does.
    """

    SCALE_BITS = 8

    def __init__(self, bits: int, rng: np.random.Generator | None = None, elem_ber=0.0,
                 scale_ber: float = 0.0, block: int = 32, rounding: str = "nearest"):
        super().__init__()
        if bits not in GAUSS_STEP:
            raise ValueError(f"bits must be in 1..8, got {bits}")
        if rounding not in ("nearest", "stochastic"):
            raise ValueError(f"unknown rounding {rounding!r}")
        self.bits, self.block, self.rng, self.rounding = bits, block, rng, rounding
        levels = 1 << (bits - 1)
        self.step = GAUSS_STEP[bits] if rounding == "nearest" else STOCHASTIC_CLIP[bits] / (levels - 0.5)
        self.elem_ber = tuple(elem_ber) if np.ndim(elem_ber) else (float(elem_ber),) * bits
        if len(self.elem_ber) != bits:
            raise ValueError("elem_ber needs one entry per payload bit")
        self.scale_ber = scale_ber
        if (any(self.elem_ber) or scale_ber or rounding == "stochastic") and rng is None:
            raise ValueError("bit errors and stochastic rounding need an rng")
        self.name = f"bq{bits}" + ("s" if rounding == "stochastic" else "")

    @property
    def bits_per_value(self) -> float:
        return self.bits + self.SCALE_BITS / self.block

    def encode(self, x: np.ndarray):
        flat = x.reshape(-1)
        pad = (-flat.size) % self.block
        v = np.concatenate([flat, np.zeros(pad, np.float32)]).reshape(-1, self.block)
        rms = np.sqrt(np.mean(np.square(v, dtype=np.float64), axis=1))
        with np.errstate(divide="ignore"):
            e = np.where(rms > 0, np.rint(4 * np.log2(np.maximum(rms, 1e-300))), -128)
        scales = (np.clip(e, -128, 127) + 128).astype(np.uint8)
        step = self.step * self._scale_value(scales)[:, None]
        levels = 1 << (self.bits - 1)
        if self.rounding == "nearest":
            idx = np.clip(np.floor(np.abs(v) / step), 0, levels - 1).astype(np.uint8)
            codes = idx | np.where(v < 0, levels, 0).astype(np.uint8)
        else:
            # signed grid points sit at (k + 0.5) * step for k in [-levels, levels - 1]
            pos = np.clip(v / step - 0.5, -levels, levels - 1)
            low = np.floor(pos)
            k = (low + (self.rng.random(v.shape) < pos - low)).astype(np.int16)
            codes = np.where(k < 0, (-k - 1) | levels, k).astype(np.uint8)
        return scales, codes, flat.size

    @staticmethod
    def _scale_value(scales: np.ndarray) -> np.ndarray:
        return np.exp2((scales.astype(np.float64) - 128) / 4)

    def decode(self, scales, codes, n, shape):
        levels = 1 << (self.bits - 1)
        step = self.step * self._scale_value(scales)[:, None]
        mag = ((codes & (levels - 1)).astype(np.float64) + 0.5) * step
        v = np.where(codes & levels, -mag, mag)
        return v.reshape(-1)[:n].reshape(shape).astype(np.float32)

    def _send(self, x):
        scales, codes, n = self.encode(x)
        for j, p in enumerate(self.elem_ber):
            flip_bits(codes, j, p, self.rng)
        for j in range(self.SCALE_BITS if self.scale_ber else 0):
            flip_bits(scales, j, self.scale_ber, self.rng)
        return self.decode(scales, codes, n, x.shape)


class MantissaQuant(Channel):
    """Float-style code: sign and exponent of every value arrive exact, the mantissa is cut to M bits.

    x = sign * 2**e * (1 + f) with f in [0, 1). Only f is compressed (or exposed
    to bit errors), so no value can be wrong by more than a factor of two. This
    is the per-value version of `BlockQuant`, which shares one exponent per block.

    rounding: "nearest" reconstructs at the middle of the mantissa cell (M = 0
              sends 1.5 * 2**e). "stochastic" rounds to a neighbouring cell edge
              at random so the result is unbiased; rounding up from the top cell
              lands on the next exponent, which the code can still express.
    mant_ber: bit error rate on the mantissa bits only (nearest rounding).

    The exponent is assumed entropy coded: `bits_per_value` is 1 sign bit, M
    mantissa bits and the measured entropy of the exponents sent so far.
    `raw_bits_per_value` charges a plain 8-bit exponent instead.
    """

    EXP_BITS_RAW = 8

    def __init__(self, mant_bits: int, rng: np.random.Generator | None = None, rounding: str = "nearest",
                 mant_ber: float = 0.0):
        super().__init__()
        if not 0 <= mant_bits <= 23:
            raise ValueError("mant_bits must be in 0..23")
        if rounding not in ("nearest", "stochastic"):
            raise ValueError(f"unknown rounding {rounding!r}")
        if (rounding == "stochastic" or mant_ber) and rng is None:
            raise ValueError("bit errors and stochastic rounding need an rng")
        if mant_ber and rounding != "nearest":
            raise ValueError("mantissa bit errors are modelled for nearest rounding only")
        self.mant_bits, self.rng, self.rounding, self.mant_ber = mant_bits, rng, rounding, mant_ber
        self.name = f"mant{mant_bits}" + ("s" if rounding == "stochastic" else "")
        self._exp_counts = np.zeros(512, np.int64)       # histogram of exponents; bin 0 holds exact zeros

    @property
    def exponent_entropy_bits(self) -> float:
        n = self._exp_counts.sum()
        if n == 0:
            return 0.0
        p = self._exp_counts[self._exp_counts > 0] / n
        return float(-(p * np.log2(p)).sum())

    @property
    def bits_per_value(self) -> float:
        return 1 + self.mant_bits + self.exponent_entropy_bits

    @property
    def raw_bits_per_value(self) -> float:
        return 1 + self.mant_bits + self.EXP_BITS_RAW

    def _send(self, x):
        m, e = np.frexp(x.astype(np.float64))            # x = m * 2**e, |m| in [0.5, 1)
        f = 2 * np.abs(m) - 1                            # mantissa fraction in [0, 1)
        levels = 1 << self.mant_bits
        if self.rounding == "nearest":
            k = np.minimum(np.floor(f * levels), levels - 1).astype(np.uint32)
            for j in range(self.mant_bits if self.mant_ber else 0):
                flip_bits(k, j, self.mant_ber, self.rng)
            q = (k + 0.5) / levels
        else:
            pos = f * levels
            low = np.floor(pos)
            q = (low + (self.rng.random(x.shape) < pos - low)) / levels      # may reach 1.0: next exponent
        y = np.where(m == 0, 0.0, np.sign(m) * np.ldexp(1 + q, e - 1))
        sent = np.where(m == 0, 0, np.clip(e + 256, 1, 511))                 # the exponent symbol on the wire
        if self.rounding == "stochastic":
            sent = np.where((q >= 1) & (m != 0), np.minimum(sent + 1, 511), sent)
        self._exp_counts += np.bincount(sent.reshape(-1), minlength=512)
        return y


class Legacy(Channel):
    """Wrap one of the original link descriptions (mx8 tiers, bf16 lanes) so its SDR is measured."""

    def __init__(self, link, rng: np.random.Generator, name: str = "legacy"):
        super().__init__()
        from .diloco import make_sender
        self._fn = make_sender(link, rng)
        self.name = name

    def _send(self, x):
        return self._fn(x)

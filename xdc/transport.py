"""Significance-aware transport for training updates (bf16 bit-plane split).

A bf16 value is  [sign:1][exponent:8][mantissa:7].  A flipped exponent bit
can scale a value by up to 2^128 (catastrophic); a flipped low mantissa bit
changes it by < 1 %.  Today's optical links protect every bit equally.

`BitPlaneSplit` describes which bits ride the *protected* lane (robust format,
full SD-FEC, provisioned with margin) and which ride the *tolerant* lane
(aggressive format, light/no FEC, running inside the margin).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BF16_BITS = 16


@dataclass(frozen=True)
class BitPlaneSplit:
    protected_mantissa_bits: int = 2   # top-k mantissa bits kept on the protected lane

    @property
    def protected_bits(self) -> int:
        return 1 + 8 + self.protected_mantissa_bits

    @property
    def tolerant_bits(self) -> int:
        return BF16_BITS - self.protected_bits

    def tolerant_mask(self) -> np.uint16:
        return np.uint16((1 << self.tolerant_bits) - 1)

    @property
    def protected_fraction(self) -> float:
        return self.protected_bits / BF16_BITS


def to_bf16_bits(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    # round-to-nearest-even into the top 16 bits
    rounding = ((u >> 16) & 1) + 0x7FFF
    return ((u + rounding) >> 16).astype(np.uint16)


def from_bf16_bits(b: np.ndarray) -> np.ndarray:
    return (b.astype(np.uint32) << 16).view(np.float32)


@dataclass(frozen=True)
class Burst:
    """Error clustering on a lane, at a fixed long-run average BER.

    Errors arrive in bursts of `mean_bits` consecutive wire bits; inside a
    burst each bit is wrong with probability `density`. Between bursts the
    lane is clean. The burst rate is set so the average BER is unchanged, so
    a bursty lane and a scattered lane deliver the same number of bad bits and
    differ only in where they land.

      density 0.5    -> the receiver lost the signal (cycle slip, polarization
                        transient, loss of lock): the bits are random.
      density ~4e-3  -> an uncorrectable FEC codeword passed through as is
                        (e.g. >15 bad symbols in one 5440-bit RS(544,514) word).

    `geometric` draws burst lengths from a geometric distribution with that
    mean (a Gilbert-Elliott channel); otherwise every burst is exactly
    `mean_bits` long (a FEC frame).

    Wire order: a lane carries its bit positions value by value, so a burst
    lands on neighbouring values of the same tensor.
    """
    mean_bits: float = 1024.0
    density: float = 0.5
    geometric: bool = True


def _burst_indices(total: int, ber: float, burst: Burst, rng: np.random.Generator) -> np.ndarray:
    """Positions (0..total-1) of flipped bits on a bursty lane."""
    ber = min(ber, burst.density)
    n_bursts = rng.poisson(total * ber / (burst.mean_bits * burst.density))
    if n_bursts == 0:
        return np.empty(0, dtype=np.int64)
    if burst.geometric:
        lens = rng.geometric(1.0 / burst.mean_bits, size=n_bursts)
    else:
        lens = np.full(n_bursts, int(round(burst.mean_bits)), dtype=np.int64)
    starts = rng.integers(0, total, size=n_bursts)
    # the stream is treated as circular so every bit sees the same error rate
    pos = np.repeat(starts, lens) + (np.arange(int(lens.sum())) - np.repeat(np.cumsum(lens) - lens, lens))
    pos = pos[rng.random(pos.size) < burst.density] % total
    return np.unique(pos)


def _flip(bits: np.ndarray, mask: int, ber: float, rng: np.random.Generator,
          burst: Burst | None = None) -> np.ndarray:
    """Flip the bits selected by `mask` at average rate `ber`: independently
    (default), or clustered as described by `burst`."""
    if ber <= 0:
        return bits
    out = bits.copy()
    n_bits = bin(mask).count("1")
    positions = [i for i in range(16) if (mask >> i) & 1]
    total = bits.size * n_bits
    if burst is not None:
        idx = _burst_indices(total, ber, burst, rng)
        n_err = idx.size
    else:
        n_err = rng.binomial(total, min(ber, 0.5))
        idx = None
    if n_err == 0:
        return out
    if idx is None:
        idx = rng.integers(0, total, size=n_err)
    elem = idx // n_bits
    bitpos = np.array(positions, dtype=np.uint16)[idx % n_bits]
    flat = out.reshape(-1)
    np.bitwise_xor.at(flat, elem, (np.uint16(1) << bitpos).astype(np.uint16))
    return out


@dataclass
class LinkErrors:
    """Residual (post-FEC) bit-error rates each lane delivers to the application."""
    protected_ber: float = 0.0
    tolerant_ber: float = 0.0
    split: BitPlaneSplit | None = BitPlaneSplit()   # None -> one lane carries everything
    burst: Burst | None = None                      # None -> independent bit errors


def transmit(x: np.ndarray, errs: LinkErrors, rng: np.random.Generator) -> np.ndarray:
    """Send a float tensor as bf16 through the two-lane link; return what arrives."""
    bits = to_bf16_bits(x)
    if errs.split is None:
        bits = _flip(bits, 0xFFFF, errs.protected_ber, rng, errs.burst)
    else:
        tmask = int(errs.split.tolerant_mask())
        bits = _flip(bits, tmask, errs.tolerant_ber, rng, errs.burst)
        bits = _flip(bits, 0xFFFF & ~tmask, errs.protected_ber, rng, errs.burst)
    y = from_bf16_bits(bits).reshape(x.shape)
    return y


def sanitize(y: np.ndarray) -> np.ndarray:
    """Receiver guard for the *unprotected* baseline: zero NaN/Inf. (Even so,
    finite-but-huge values from exponent flips still get through.)"""
    return np.where(np.isfinite(y), y, 0.0).astype(np.float32)


# ----------------------------------------------------------------------------
# Block-scaled 8-bit format (MX-style): co-designed with the optical lanes.
#
# Values are grouped in blocks of B. Each block shares one 8-bit power-of-two
# scale (E8M0); each element is sign + 7-bit magnitude relative to that scale.
# Key property: once the *scale* is delivered correctly, ANY flip in an element
# changes that element by at most 2 x (block max). Every element bit is
# "bounded-error", so ~97 % of the payload can ride the tolerant lane.
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class BlockSplit:
    block: int = 32
    protected_elem_bits: int = 0   # top-k element bits (sign first) kept protected

    @property
    def bits_per_value(self) -> float:
        return 8 + 8 / self.block

    @property
    def protected_fraction(self) -> float:
        return (8 / self.block + self.protected_elem_bits) / self.bits_per_value


def block_encode(x: np.ndarray, block: int = 32):
    flat = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    pad = (-flat.size) % block
    v = np.concatenate([flat, np.zeros(pad, np.float32)]).reshape(-1, block)
    amax = np.abs(v).max(1)
    e = np.where(amax > 0, np.ceil(np.log2(np.maximum(amax, 1e-38) / 127.0)), -127)
    e = np.clip(e, -127, 127)
    q = np.clip(np.rint(v / np.exp2(e)[:, None]), -127, 127).astype(np.int16)
    elems = (np.where(q < 0, 0x80, 0) | np.abs(q)).astype(np.uint8)
    scales = (e + 127).astype(np.uint8)
    return scales, elems, flat.size


def block_decode(scales, elems, n, shape):
    e = scales.astype(np.float32) - 127
    mag = (elems & 0x7F).astype(np.float32)
    sgn = np.where(elems & 0x80, -1.0, 1.0)
    v = (sgn * mag) * np.exp2(e)[:, None]
    return v.reshape(-1)[:n].reshape(shape).astype(np.float32)


def _flip8(bits: np.ndarray, mask: int, ber: float, rng, burst: Burst | None = None) -> np.ndarray:
    if ber <= 0 or mask == 0:
        return bits
    b16 = bits.astype(np.uint16)
    return _flip(b16, mask, ber, rng, burst).astype(np.uint8)


@dataclass
class BlockLinkErrors:
    protected_ber: float = 0.0
    tolerant_ber: float = 0.0
    split: BlockSplit = BlockSplit()
    burst: Burst | None = None


def transmit_block(x: np.ndarray, errs: BlockLinkErrors, rng) -> np.ndarray:
    scales, elems, n = block_encode(x, errs.split.block)
    k = errs.split.protected_elem_bits
    prot_mask = (0xFF << (8 - k)) & 0xFF if k else 0
    tol_mask = 0xFF & ~prot_mask
    scales = _flip8(scales, 0xFF, errs.protected_ber, rng, errs.burst)
    elems = _flip8(elems, tol_mask, errs.tolerant_ber, rng, errs.burst)
    elems = _flip8(elems, prot_mask, errs.protected_ber, rng, errs.burst)
    return block_decode(scales, elems, n, x.shape)


@dataclass
class TieredBlockLink:
    """mx8 payload with a delivered BER per bit position (the output of
    significance-aware bit loading). elem_ber[j] is the BER seen by element
    bit j (0 = LSB of magnitude, 6 = MSB, 7 = sign)."""
    scale_ber: float = 0.0
    elem_ber: tuple = (0.0,) * 8
    block: int = 32
    burst: Burst | None = None


def transmit_tiered(x: np.ndarray, link: TieredBlockLink, rng) -> np.ndarray:
    scales, elems, n = block_encode(x, link.block)
    scales = _flip8(scales, 0xFF, link.scale_ber, rng, link.burst)
    by_ber = {}
    for j, b in enumerate(link.elem_ber):
        by_ber[b] = by_ber.get(b, 0) | (1 << j)
    for b, mask in by_ber.items():
        elems = _flip8(elems, mask, b, rng, link.burst)
    return block_decode(scales, elems, n, x.shape)

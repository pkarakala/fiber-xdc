"""Turn link physics + error tolerance into effective training bandwidth,
then into wall-clock for cross-datacenter DiLoCo-style training."""
from __future__ import annotations

import math
from dataclasses import dataclass

from .optics import (FORMATS, HD_FEC, NO_FEC, SD_FEC, LineSystem, best_reliable_channel,
                     channel_for, optimum_snr)
from .transport import BitPlaneSplit


@dataclass
class LaneDesign:
    distance_km: float
    snr_db: float
    conventional_fmt: str
    conventional_gbps: float
    tolerant_fmt: str
    tolerant_fec: str
    tolerant_gbps: float
    tolerant_ber_bol: float      # beginning of life (margin unused)
    tolerant_ber_eol: float      # end of life (full margin consumed)
    effective_gbps: float        # per wavelength, protected+tolerant mix
    gain: float


def design_lanes(ls: LineSystem, margin_db: float = 3.0, split: BitPlaneSplit = BitPlaneSplit(0),
                 tolerated_ber: float = 1e-2) -> LaneDesign:
    conv = best_reliable_channel(ls, margin_db, SD_FEC)
    best = None
    for fec in (SD_FEC, HD_FEC, NO_FEC):
        for fmt in FORMATS:
            eol = channel_for(ls, fmt, fec, snr_penalty_db=margin_db)
            if eol.post_ber > tolerated_ber:
                continue
            bol = channel_for(ls, fmt, fec)
            if best is None or bol.net_gbps > best[0].net_gbps:
                best = (bol, eol)
    bol, eol = best
    fp = split.protected_fraction
    eff = 1 / (fp / conv.net_gbps + (1 - fp) / bol.net_gbps)
    return LaneDesign(ls.distance_km, conv.snr_db, conv.fmt, conv.net_gbps, bol.fmt, bol.fec.name,
                      bol.net_gbps, bol.post_ber, eol.post_ber, eff, eff / conv.net_gbps)


@dataclass
class Workload:
    params_b: float = 400.0         # model size, billions of parameters
    bytes_per_param: float = 2.0    # bf16 pseudo-gradients
    step_time_s: float = 6.0        # per-site compute time for one inner step
    inner_steps: int = 100          # H (sync every H steps)
    n_sites: int = 4
    streaming_fragments: int = 1    # >1 = Streaming DiLoCo overlap
    sync_fraction: float = 1.0      # fraction of the model sent per sync (sparsification)


def sync_time_s(w: Workload, link_tbps: float, rtt_ms: float) -> float:
    """Ring all-reduce over the inter-site ring: 2(n-1)/n of the payload crosses
    each link, plus 2(n-1) latency hops."""
    payload_bits = w.params_b * 1e9 * w.bytes_per_param * 8 * w.sync_fraction
    n = w.n_sites
    t_bw = 2 * (n - 1) / n * payload_bits / (link_tbps * 1e12)
    return t_bw + 2 * (n - 1) * rtt_ms / 2e3


def compute_utilization(w: Workload, link_tbps: float, rtt_ms: float) -> float:
    """Fraction of wall-clock the accelerators spend computing."""
    t_comp = w.inner_steps * w.step_time_s
    t_sync = sync_time_s(w, link_tbps, rtt_ms)
    if w.streaming_fragments > 1:
        # fragments are synced while the next ones compute; only overflow stalls
        stall = max(0.0, t_sync - t_comp * (1 - 1 / w.streaming_fragments))
    else:
        stall = t_sync
    return t_comp / (t_comp + stall)


# ------------------------------------------- significance-aware bit loading
# Tiers for the mx8 payload: (name, bits per value, tolerated BER).
# Tolerances come from the per-bit sweep (experiments/tiered_lanes.py, exp0).
MX8_TIERS = (
    ("scale", 8 / 32, 0.0),            # shared block exponent: must be exact
    ("sign+MSB", 2, 1e-3),             # element bits 7 and 6
    ("mid", 1, 1e-2),                  # bit 5
    ("LSBs", 5, 3e-2),                 # bits 0-4 (tolerate 1e-1; capped for DSP realism)
)


def design_tiers(ls: LineSystem, tiers=MX8_TIERS, margin_db: float = 3.0, max_bits: int = 8,
                 critical_extra_margin_db: float = 6.0):
    """Assign each significance tier to its own lane (wavelength or subcarrier
    group). The tiny exact-only tier (block scales, ~3 % of bits) is
    over-protected with extra margin so the system never hits a cliff on it."""
    from .optics import best_lane
    conv = best_lane(ls, 1e-15, margin_db, max_bits=max_bits)      # error-free lane, full margin
    total = sum(t[1] for t in tiers)
    lanes, t_codesign = [], 0.0
    for name, bits, tol in tiers:
        if tol == 0:
            extra = critical_extra_margin_db
            lane = None
            while lane is None and extra >= 0:
                lane = best_lane(ls, 1e-15, margin_db + extra, max_bits=max_bits)
                extra -= 1.0
        else:
            lane = best_lane(ls, tol, margin_db, max_bits=max_bits)
        lanes.append({"tier": name, "bits_per_value": bits, "tolerated_ber": tol, **lane})
        t_codesign += (bits / total) / lane["gbps"]
    eff = 1 / t_codesign
    return {"conventional": conv, "lanes": lanes, "effective_gbps": eff, "gain": eff / conv["gbps"]}

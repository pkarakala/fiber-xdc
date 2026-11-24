import numpy as np

from xdc.channels import BlockQuant, Ideal
from xdc.diloco import DilocoConfig, Task, run_diloco

CFG = DilocoConfig(seed=0, outer_rounds=3, inner_steps=10)


def run(link=None, **kw):
    return run_diloco(CFG, link, Task(CFG.k_sites, seed=0), **kw)


def test_ideal_channel_matches_no_link():
    assert run(Ideal()).loss_curve == run(None).loss_curve


def test_training_reduces_loss():
    r = run(None)
    assert r.loss_curve[-1] < r.loss_curve[0] and not r.diverged


def test_untracked_quantized_downlink_drifts():
    assert run(BlockQuant(4)).drift[-1] > 1e-3


def test_tracked_downlink_has_no_drift():
    r = run(BlockQuant(4), track_downlink=True)
    assert max(r.drift) == 0.0 and np.isfinite(r.loss_curve[-1])


def test_resync_clears_drift():
    r = run(BlockQuant(4), resync_every=3)
    assert r.drift[-1] == 0.0

import numpy as np

from xdc.diloco import DilocoConfig, run_diloco
from xdc.optics import SSMF, LineSystem
from xdc.weather import Schedule, Weather, outage_mask, snr_penalty_db, threshold_lane


def test_drift_has_requested_spread():
    p = snr_penalty_db(Weather(drift_sigma_db=0.7, drift_tau_rounds=5), 200_000, np.random.default_rng(0))
    assert abs(p.std() - 0.7) < 0.03 and abs(p.mean()) < 0.03


def test_outage_fraction_and_length():
    m = outage_mask(Weather(unavailability=0.1, outage_mean_rounds=5), 400_000, np.random.default_rng(0))
    assert abs(m.mean() - 0.1) < 0.01
    starts = int((m[1:] & ~m[:-1]).sum())
    assert abs(m.sum() / starts - 5) < 0.4


def test_less_margin_buys_rate():
    ls = LineSystem(fiber=SSMF, distance_km=1000)
    tight, safe = threshold_lane(ls, 0.0), threshold_lane(ls, 3.0)
    assert tight.gbps > safe.gbps
    assert 0 <= tight.true_margin_db < safe.true_margin_db and safe.true_margin_db >= 3.0


def test_schedule_always_up_matches_plain_run():
    cfg = DilocoConfig(outer_rounds=3, inner_steps=5)
    a = run_diloco(cfg, None)
    b = run_diloco(cfg, Schedule(np.ones((3, cfg.k_sites), bool)))
    assert a.loss_curve == b.loss_curve and b.resyncs == 0


def test_site_dropout_is_survivable():
    cfg = DilocoConfig(outer_rounds=4, inner_steps=5)
    up = np.ones((4, cfg.k_sites), bool)
    up[1:3, 0] = False
    r = run_diloco(cfg, Schedule(up))
    assert r.rounds_missed == 2 and r.resyncs == 1 and np.isfinite(r.final_loss)

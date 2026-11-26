import math

from xdc.budget import Assumptions, Need, drift_margin_db, link_budget, options
from xdc.optics import HCF, SSMF, LineSystem, optimum_snr
from xdc.spans import aged, closed_form_gap_db, gsnr, optimum, uneven_route, uniform_route

LS = LineSystem(fiber=SSMF, distance_km=1000)
NEED = Need(sdr_db=17.0, bits=5, max_downtime=0.02)


def test_optimum_is_a_maximum_and_ase_is_twice_nli():
    r = uniform_route(LS)
    o = optimum(r)
    assert abs(o.ase_w / o.nli_w - 2) < 1e-6
    assert o.snr_db > gsnr(r, o.p_dbm - 0.5).snr_db and o.snr_db > gsnr(r, o.p_dbm + 0.5).snr_db


def test_spans_model_close_to_closed_form():
    for fib in (SSMF, HCF):
        g = closed_form_gap_db(LineSystem(fiber=fib, distance_km=1000))
        assert 0 <= g["spans_db"] - g["optics_db"] < 1.0      # optics.py is the pessimistic one
        assert 0.02 < g["eps"] < 0.1


def test_snr_falls_about_3db_per_doubling_in_the_linear_regime():
    a = gsnr(uniform_route(LineSystem(distance_km=800)), -6).snr_ase_db
    b = gsnr(uniform_route(LineSystem(distance_km=1600)), -6).snr_ase_db
    assert abs((a - b) - 10 * math.log10(2)) < 1e-6


def test_uneven_and_aged_routes_are_worse():
    even = optimum(uniform_route(LS)).snr_db
    rough = uneven_route(1000, seed=1)
    assert abs(rough.distance_km - 1000) < 1e-6
    assert optimum(rough).snr_db < even
    assert optimum(aged(uniform_route(LS))).snr_db < even


def test_drift_margin():
    assert abs(drift_margin_db(1.0, 0.5)) < 1e-9
    assert drift_margin_db(0.5, 1e-5) > drift_margin_db(0.5, 0.02) > 0


def test_budget_rows_add_up():
    b = link_budget(uniform_route(LS))
    rows = dict(b["rows"])
    parts = [v for k, v in b["rows"][1:4]]
    assert abs(sum(parts) - rows["SNR at beginning of life (dB)"]) < 1e-9
    assert rows["SNR at end of life (dB)"] < rows["SNR at beginning of life (dB)"]


def test_options_are_ordered():
    g = list(options(uniform_route(LS), NEED)["gvals"].values())
    assert g[0] < g[1] <= g[2] < g[3]      # bf16 < K-bit < K-bit lean margin < Shannon

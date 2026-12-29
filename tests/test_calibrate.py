"""Tests for the real-data calibration (src/calibrate.py). Run: pytest"""
import numpy as np
import pytest

import calibrate as C
import f1sim as F


@pytest.fixture(scope="module")
def data():
    return C.load_all()


@pytest.fixture(scope="module")
def cal(data):
    return C.calibrate(data)


def test_2017_wet_to_dry_race_has_three_safety_cars(cal):
    runs = [(a, b, k) for a, b, k, _ in cal["status"][2017]["runs"]]
    assert [k for _, _, k in runs] == [C.SC, C.SC, C.SC]
    assert runs[2][0] == 38                       # Ericsson's SC: one SC, not two VSCs


def test_status_matches_race_control_2023(cal):
    rc = {(y, l): st for y, l, _, st in cal["race_control"]}
    assert rc[(2023, 20)] == C.SC and rc[(2023, 22)] == C.SC and rc[(2023, 44)] == C.VSC


def test_threshold_sensitivity_is_reported(cal):
    ts = cal["threshold_sensitivity"]
    assert len(ts) >= 3 and all(0 < r["p_gs"] < 0.05 for r in ts)


def test_joint_fit_recovers_known_parameters():
    """Parameter recovery: synthetic stints with known lap trend and wear rates."""
    rng = np.random.default_rng(0)
    f_true, w_true = -0.05, {"SOFT": 0.09, "MEDIUM": 0.05, "HARD": 0.03}
    d_true = {"SOFT": -0.4, "MEDIUM": 0.0, "HARD": 0.3}
    rows = []
    for race in range(40):
        for drv in range(10):
            a = rng.integers(15, 35)
            comps = rng.choice(["SOFT", "MEDIUM", "HARD"], 2, replace=False)
            base = 100 + rng.normal(0, 1)
            for sn, (l0, l1, c) in enumerate(((3, a, comps[0]), (a + 2, 60, comps[1]))):
                for lap in range(l0, l1):
                    age = lap - l0 + 1
                    t = base + f_true * lap + w_true[c] * age + d_true[c] + rng.normal(0, 0.3)
                    rows.append((2000 + race, "%d-%d-%d" % (2000 + race, drv, sn + 1), c, age, lap, t))
    fit = C.fit_fuel_wear(rows)
    assert fit["lap_slope"] == pytest.approx(f_true, abs=0.003)
    for c, w in w_true.items():
        assert fit["wear"][c][0] == pytest.approx(w, abs=0.004)
    # the old approach (stint fixed effects + an assumed fuel slope) returns raw slope + assumption
    old = C.fit_wear(rows, 0.0)
    assert old["MEDIUM"][0] == pytest.approx(w_true["MEDIUM"] + f_true, abs=0.004)


def test_wear_is_identified_and_lap_trend_is_plausible(cal):
    fw = cal["fuel_wear"]
    assert -0.08 < fw["lap_slope"] < -0.02
    for c in ("MEDIUM", "HARD"):
        b, se, _, n_stints = fw["wear"][c]
        assert n_stints >= C.MIN_STINTS and b > 2 * se
    assert "SOFT" in cal["wear_assumed"]


def test_heldout_in_raw_lap_time_space(cal):
    V = cal["validation"]
    within, across = V["heldout_within_stint_rmse_s"], V["heldout_across_stop_rmse_s"]
    # across a stop (what strategy depends on) the full model beats both baselines
    assert across["fuel+wear"] < across["flat"] and across["fuel+wear"] < across["fuel"]
    for h in V["heldout_loyo"].values():
        assert h["across"]["fuel+wear"] < h["across"]["flat"]
    # within a stint fuel gain and wear cancel: flat is competitive, the model must stay close
    assert within["fuel+wear"] < 1.2 * within["flat"]


def test_pit_geometry_is_physical(cal):
    assert 15 < cal["t_pit"] < 30 and 0 <= cal["t_bypass"] < cal["t_pit"]
    assert abs(cal["t_lane"] - 24.1) < 0.5
    P = cal["params"]
    assert P["t_pit_s"] - P["t_bypass_s"] == pytest.approx(cal["dT_G"])


def test_alpha_sc_is_empirical_and_bounded(cal):
    used = [x for x in cal["sc_stop_years"] if x["used"]]
    assert used and all(0 <= x["alpha_sc"] <= 1 for x in used)
    assert all(x["year"] not in C.WET_RACES for x in used)
    lo, hi = cal["alpha_sc_ci"]
    assert 0 <= lo <= cal["alpha_sc"] <= hi <= 1
    assert 0 <= cal["alpha_vsc"] <= cal["alpha_sc"]


def test_alpha_sc_uses_cars_that_stayed_out(cal):
    """Regression: against the all-car median the discount came out as 0.71."""
    assert cal["alpha_sc"] == pytest.approx(0.454, abs=0.005)
    assert sum(x["used"] for x in cal["sc_stop_years"]) == 7


def test_calibrated_params_load_into_the_simulator(cal):
    pc = F.with_params(F.default_params(), **cal["params"])
    assert pc["alpha_mode"] == "fixed"
    assert pc["alpha_sc"] == pytest.approx(cal["alpha_sc"])
    assert pc["dT_green_s"] == pytest.approx(cal["dT_G"])

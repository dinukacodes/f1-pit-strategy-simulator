"""Unit tests for the simulator engine (src/f1sim.py). Run: pytest"""
import math

import numpy as np
import pytest

import f1sim as F


@pytest.fixture
def p():
    return F.default_params()


@pytest.fixture
def pdet(p):
    """Deterministic race: no randomness, no neutralisations, linear wear."""
    q = F.linear_params(p)
    q.update(random=False, p_gv=0.0, p_gs=0.0, p_lap1_sc=0.0)
    return q


# ---------------------------------------------------------------- strategy validation contract

ILLEGAL = [
    F.strategy([26], ["HARD", "HARD"]),                                        # one compound
    F.strategy([70], ["SOFT", "HARD"]),                                        # outside the race
    F.strategy([62], ["SOFT", "HARD"]),                                        # stop on the last lap
    F.strategy([0], ["SOFT", "HARD"]),
    F.strategy([], ["HARD"]),                                                  # zero stops
    F.strategy([10, 20, 30, 40], ["SOFT", "MEDIUM", "HARD", "MEDIUM", "HARD"]),  # more than MAX_STOPS
    F.strategy([30, 20], ["SOFT", "MEDIUM", "HARD"]),                          # not increasing
    F.strategy([30], ["SOFT", "MEDIUM", "HARD"]),                              # compounds != stints
    F.strategy([30], ["SOFT", "INTER"]),
    F.strategy([30], ["SOFT", "HARD"], reactive_window=(10, 31)),              # window past the stop
    F.strategy([30.5], ["SOFT", "HARD"]),
]


@pytest.mark.parametrize("s", ILLEGAL, ids=lambda s: s["name"])
def test_illegal_strategies_are_rejected_everywhere(s, p):
    assert not F.validate_strategy(s, p)
    assert F.strategy_error(s, p)
    scen = F.draw_scenarios(5, p, 1)
    with pytest.raises(ValueError):
        F.simulate_scenarios(s, p, scen)
    with pytest.raises(ValueError):
        F.run_paired([s], p, 5, 1)
    with pytest.raises(ValueError):
        F.screen([s], p, 5, 1)
    with pytest.raises(ValueError):
        F.simulate_race_loop(s, p, scen, 0)


def test_valid_strategies_run(p):
    plans = [F.strategy([15, 30, 45], ["SOFT", "MEDIUM", "HARD", "MEDIUM"]),     # MAX_STOPS stops
             F.strategy([61], ["SOFT", "HARD"]),
             F.strategy([30], ["SOFT", "HARD"], reactive_window=(10, 30))]
    for s in plans:
        assert F.validate_strategy(s, p), F.strategy_error(s, p)
    X = F.run_paired(plans, p, 50, 3)
    assert X.shape == (50, 3) and np.isfinite(X).all()


# ---------------------------------------------------------------- parameters

def test_with_params_rejects_typos_and_derived_keys(p):
    with pytest.raises(KeyError):
        F.with_params(p, p_gss=0.1)
    with pytest.raises(KeyError):
        F.with_params(p, dT_green_s=10.0)


def test_with_params_rederives_dT_even_when_alpha_given(p):
    q = F.with_params(p, alpha_sc=0.86, t_pit_s=30.0)
    assert q["dT_green_s"] == pytest.approx(30.0 - p["t_bypass_s"])
    assert q["alpha_sc"] == 0.86 and q["alpha_mode"] == "fixed"
    # fixed alphas survive later changes; geometry alphas follow the geometry
    assert F.with_params(q, t_bypass_s=10.0)["alpha_sc"] == 0.86
    g = F.with_params(p, t_bypass_s=10.0)
    assert g["alpha_sc"] == pytest.approx((p["k_sc"] - 1) * 10.0 / (p["t_pit_s"] - 10.0))


@pytest.mark.parametrize("bad", [dict(t_bypass_s=30.0), dict(t_bypass_s=40.0), dict(alpha_sc=1.2), dict(alpha_vsc=-0.1)])
def test_impossible_pit_geometry_or_alpha_raises(p, bad):
    with pytest.raises(ValueError):
        F.with_params(p, **bad)


def test_pit_loss_never_below_crew_time(p):
    for st in (F.GREEN, F.VSC, F.SC):
        assert F.pit_loss(st, 2.5, p) >= 2.5


def test_mean_ci_respects_level():
    x = np.random.default_rng(0).normal(size=1000)
    m, lo95, hi95 = F.mean_ci(x)
    _, lo90, hi90 = F.mean_ci(x, level=0.90)
    se = x.std(ddof=1) / math.sqrt(len(x))
    assert (hi95 - m) / se == pytest.approx(1.959964, rel=1e-5)
    assert (hi90 - m) / se == pytest.approx(1.644854, rel=1e-5)
    assert F.mean_ci(x, z=3.0)[2] - m == pytest.approx(3 * se)


# ---------------------------------------------------------------- numerics and analytic oracles

def test_rk4_matches_closed_form(p):
    q = F.with_params(p, eta_per_s=0.08)
    exact = F.wear_closed_form(q, "SOFT", 1, 30)
    w = F.rk4_solve(F.wear_rhs(q, "SOFT", 1, 1.0), 0.0, 0.0, 30.0, 30)
    assert abs(w - exact) < 1e-8


def test_deterministic_optimum_matches_L_star(pdet):
    totals = {L: F.simulate_race(F.strategy([L], ["MEDIUM", "HARD"]), pdet, 0)["total_time"] for L in range(8, 55)}
    best = min(totals, key=totals.get)
    L_star = F.optimal_one_stop_lap("MEDIUM", "HARD", pdet)
    assert best in (math.floor(L_star), math.ceil(L_star))


def test_monte_carlo_matches_exact_expectation(p):
    q = F.linear_params(p)
    s = F.strategy([26], ["MEDIUM", "HARD"])
    X = F.run_paired([s], q, 20_000, 11)[:, 0]
    assert abs(X.mean() - F.exact_expected_total(s, q)) < 3 * X.std(ddof=1) / math.sqrt(len(X))


def test_loop_equals_vectorised_including_reactive(p):
    scen = F.draw_scenarios(200, p, 5)
    for d in (0, 1, 2):
        q = F.with_params(p, react_delay_laps=d)
        for s in (F.strategy([30], ["MEDIUM", "HARD"], reactive_window=(14, 30)),
                  F.strategy([19, 46], ["MEDIUM", "HARD", "SOFT"])):
            a = F.simulate_scenarios(s, q, scen)
            b = [F.simulate_race_loop(s, q, scen, i) for i in range(200)]
            assert np.max(np.abs(a - b)) < 1e-9


def test_crn_identical_strategies_differ_by_zero(p):
    s = F.strategy([26], ["MEDIUM", "HARD"])
    X = F.run_paired([s, s], p, 300, 2)
    assert np.max(np.abs(X[:, 0] - X[:, 1])) == 0


# ---------------------------------------------------------------- reactive rule with reaction delay

def _status(N, runs):
    st = np.zeros((1, N), dtype=np.int8)
    for a, b, k in runs:
        st[0, a - 1:b] = k
    return st


@pytest.mark.parametrize("runs,delay,expected", [
    ([(20, 22, F.SC)], 0, 20),
    ([(20, 22, F.SC)], 1, 21),
    ([(20, 22, F.SC)], 2, 22),
    ([(20, 22, F.SC)], 3, 30),          # neutralisation over before the delayed call: keep the plan
    ([(15, 15, F.VSC)], 1, 30),         # a one-lap VSC is gone by the time the car can react
    ([(15, 15, F.VSC), (24, 25, F.SC)], 1, 25),
    ([(5, 8, F.SC)], 1, 30),            # before the window
    ([(30, 31, F.SC)], 1, 30),          # starts on the planned lap: the planned stop wins
    ([(29, 31, F.SC)], 1, 30),          # one lap before the plan: react on lap 30
])
def test_reactive_stop_lap(runs, delay, expected):
    assert F.reactive_stop_laps(_status(62, runs), (12, 30), 30, delay)[0] == expected


def test_reaction_delay_vectorised_matches_rule(p):
    s = F.strategy([28], ["MEDIUM", "HARD"], reactive_window=(12, 28))
    scen = F.draw_scenarios(500, p, 21)
    for d in (0, 1, 2):
        q = F.with_params(p, react_delay_laps=d)
        d_ = F.simulate_scenarios(s, q, scen, return_details=True)
        first = [lst[0] for lst in d_["pit_laps"]]
        assert first == list(F.reactive_stop_laps(scen["status"], (12, 28), 28, d))


# ---------------------------------------------------------------- two-car team model

def _sc_team(pdet, laps=(20, 25)):
    a, b = F.draw_team_scenarios(1, pdet, 0)
    a["status"] = a["status"].copy()
    a["status"][0, laps[0] - 1:laps[1]] = F.SC
    b["status"] = a["status"]
    return a, b


def _gaps(log):
    A = {l: t for t, n, l in log if n == "A"}
    B = {l: t for t, n, l in log if n == "B"}
    return {l: B[l] - A[l] for l in A}


def test_team_reduces_to_single_car_without_interaction(p):
    s = F.strategy([26], ["MEDIUM", "HARD"])
    a, b = F.draw_team_scenarios(50, p, 4)
    q = F.team_params(p, interact=False)
    TA = [F.simulate_team_race(s, s, q, a, b, i)["total_a"] for i in range(50)]
    TB = [F.simulate_team_race(s, s, q, a, b, i)["total_b"] for i in range(50)]
    assert np.max(np.abs(np.array(TA) - F.simulate_scenarios(s, p, a))) < 1e-9
    assert np.max(np.abs(np.array(TB) - F.simulate_scenarios(s, p, b))) < 1e-9


def test_safety_car_bunching_closes_the_gap(pdet):
    """Regression: the bunching branch used to be dead code (gap stayed at the grid value)."""
    a, b = _sc_team(pdet)
    s = F.strategy([40], ["MEDIUM", "HARD"])
    log = []
    r = F.simulate_team_race(s, s, F.team_params(pdet, grid_gap_s=10.0), a, b, 0, log)
    g = _gaps(log)
    assert g[19] == pytest.approx(10.0)
    assert g[20] == pytest.approx(0.8) and g[25] == pytest.approx(0.8) and g[30] == pytest.approx(0.8)
    assert r["sc_closeup_b"] == pytest.approx(9.2)
    assert r["total_b"] < r["total_a"]                   # B gained 9.2 s on the field-relative clock


def test_no_bunching_credit_for_a_stop_under_the_same_safety_car(pdet):
    """A car that pits under the SC keeps its (alpha-discounted) pit loss: no double counting."""
    a, b = _sc_team(pdet)
    q = F.team_params(pdet, grid_gap_s=0.8)
    r = F.simulate_team_race(F.strategy([21], ["MEDIUM", "HARD"]), F.strategy([40], ["MEDIUM", "HARD"]), q, a, b, 0)
    assert r["sc_closeup_a"] == 0.0


def test_same_lap_double_stack_wait(pdet):
    s = F.strategy([26], ["MEDIUM", "HARD"])
    r = F.simulate_two_car_race(s, s, pdet, 0)
    q = F.team_params(pdet)
    assert r["stack_delay_b"] == pytest.approx(q["crew_shift_s"] + math.exp(q["crew_mu"]) + q["box_turn_s"] - q["grid_gap_s"])


def test_team_rejects_illegal_strategy(p):
    with pytest.raises(ValueError):
        F.simulate_two_car_race(F.strategy([26], ["HARD", "HARD"]), F.strategy([26], ["SOFT", "HARD"]), p, 0)

"""Tests for the backtest (src/backtest.py). Run: pytest"""
import numpy as np
import pytest

import backtest as B
import calibrate as C

CREW = 3.72


def test_sign_flip_is_exact():
    assert B.sign_flip_p([1, 1, 1, 1]) == pytest.approx(2 / 16)
    assert B.sign_flip_p([1, -1]) == 1.0


def _race(pits):
    """Six cars, 30 laps of 100 s, car k starting k seconds back."""
    T = np.full((30, 6), 100.0)
    T[0] += np.arange(6)
    names = list("abcdef")
    return dict(cum=np.cumsum(T, 0), pos=np.tile(np.arange(1.0, 7), (30, 1)), drivers=names,
                pits={d: set(pits.get(d, ())) for d in names}, finish={d: i + 1 for i, d in enumerate(names)})


def test_groups_split_waited_from_early():
    r = _race({"a": [21], "b": [15], "c": [15, 21], "d": [5], "e": [9]})
    w, e, r0 = B.groups(r, 20, 22)
    assert (w, e, r0) == ([0], [1], 9)            # c stopped twice; d and e stopped before the window


def test_places_counts_net_gain():
    r = _race({"a": [21], "b": [15]})
    r["pos"][22, [0, 1]] = [1, 4]                 # b loses two places by lap b+1
    assert B.places(r, 20, 22)[0] == 2


def test_sc_stop_cost_is_measured_against_cars_that_stayed_out():
    """2013: 12 cars stopped, so the all-car median hides most of the cost."""
    d = B.load("singapore")
    st = C.all_status(d)
    assert np.median(C.stop_losses(d, st, 2013)["sc"]) < 5
    assert np.median(B.sc_costs_vs_stayers(d, st, 2013)) > 15


def test_published_numbers():
    s = B.summary(B.run("singapore", CREW))
    assert (s["pairs"]["contested_right"], s["pairs"]["contested"]) == (21, 42)
    d = B.load("singapore")
    st = C.all_status(d)
    a = B.discount(B.stop_costs(d, st, sorted(st), "singapore", True), CREW)
    assert a == pytest.approx(0.454, abs=0.005)
    for c, want in (("melbourne", (7, 13)), ("montreal", (10, 11))):
        q = B.summary(B.run(c, CREW, a, stayers=True))["pairs"]
        assert (q["contested_right"], q["contested"]) == want

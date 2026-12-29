"""
backtest.py - test the Safety-Car stop advantage against real race results.

The protocol, fixed before the results were computed, is in BACKTEST.md.
Run: python src/backtest.py
Reads data/<circuit>_{laps,pit_stops,races,results}.csv (Jolpica-F1 format).
"""
import itertools

import numpy as np

import calibrate as C

WINDOW = 10            # laps before the SC in which a Green stop counts as "stopped early"
WET_RANGE = 1.08       # local Green pace varying by more than this -> wet race
GEOMETRY_ALPHA = 0.43


def load(circuit, data_dir=None):
    """One circuit's tables under the names calibrate.py expects."""
    return {"singapore_" + n: C.read_csv("%s_%s.csv" % (circuit, n), data_dir)
            for n in ("laps", "pit_stops", "races", "results")}


def is_wet(status, year, circuit):
    if circuit == "singapore" and year in C.WET_RACES:
        return True
    ref = status["ref_s"][4:-3]
    return bool(ref.max() / ref.min() > WET_RANGE)


def race(data, year):
    """Cumulative times, positions (laps x drivers) and in-laps per driver."""
    L, ps, rs = data["singapore_laps"], data["singapore_pit_stops"], data["singapore_results"]
    T, drivers = C.race_matrix(L, year)
    pos = np.full(T.shape, np.nan)
    col = {d: j for j, d in enumerate(drivers)}
    m = L["year"] == year
    for l, d, p in zip(L["lap"][m], L["driver"][m], L["position"][m]):
        pos[int(l) - 1, col[d]] = p
    pits = {d: set() for d in drivers}
    m = ps["year"] == year
    for d, l in zip(ps["driver"][m], ps["lap"][m]):
        pits.setdefault(d, set()).add(int(l))
    m = rs["year"] == year
    finish = dict(zip(rs["driver"][m], rs["position"][m]))
    return dict(cum=np.cumsum(T, axis=0), pos=pos, drivers=drivers, pits=pits, finish=finish)


def groups(r, a, b):
    """(waited, early) driver columns for an SC on laps a..b, and the reference lap r0."""
    r0 = max(a - WINDOW - 1, 1)
    lead = np.nanmin(r["cum"][r0 - 1])
    lap = lead / r0
    waited, early = [], []
    for j, d in enumerate(r["drivers"]):
        if not (np.isfinite(r["pos"][b, j]) and r["cum"][r0 - 1, j] - lead < lap):
            continue
        before = any(r0 < l < a for l in r["pits"][d])
        during = any(a <= l <= b for l in r["pits"][d])
        if during and not before:
            waited.append(j)
        elif before and not during:
            early.append(j)
    return waited, early, r0


def places(r, a, b):
    """Mean places gained, waited minus early: (to lap b+1, to the finish), or None."""
    w, e, r0 = groups(r, a, b)
    if not w or not e:
        return None
    start = r["pos"][r0 - 1]
    fin = np.array([float(r["finish"].get(d, np.nan)) for d in r["drivers"]])
    out = []
    for end in (r["pos"][b], fin):
        g = start - end
        out.append(float(np.nanmean(g[w]) - np.nanmean(g[e])))
    return out[0], out[1], len(w), len(e)


def sign_flip_p(x):
    """Exact two-sided sign-flip p-value for mean(x) = 0."""
    x = np.asarray(x, float)
    if len(x) > 18:
        s = np.random.default_rng(0).choice([-1, 1], (200_000, len(x)))
    else:
        s = np.array(list(itertools.product((-1, 1), repeat=len(x))))
    return float((np.abs(s @ x) >= abs(x.sum()) - 1e-9).mean())


def sc_costs_vs_stayers(data, status, year, min_stayers=3):
    """SC stop costs [s]: in-lap + out-lap minus the median of the same two laps over cars that
    did NOT stop around them. (calibrate.stop_losses compares with the median of all cars, which
    is itself made of stopping cars when most of the field stops under the SC.)"""
    T, drivers = C.race_matrix(data["singapore_laps"], year)
    st, r = status[year]["status"], race(data, year)
    out = []
    for j, d in enumerate(drivers):
        for l in r["pits"][d]:
            if l < 2 or l + 1 > len(T) or st[l - 1] != C.SC or st[l] != C.SC:
                continue
            two = T[l - 1] + T[l]
            stay = [two[k] for k, q in enumerate(drivers)
                    if not r["pits"][q] & {l - 1, l, l + 1} and np.isfinite(two[k])]
            if np.isfinite(two[j]) and len(stay) >= min_stayers:
                loss = two[j] - np.median(stay)
                if -10 < loss < 60:
                    out.append(loss)
    return np.array(out)


def stop_costs(data, status, years, circuit, stayers=False):
    """{year: (median Green cost, median SC cost, n_green, n_sc)} for dry races."""
    out = {}
    for y in years:
        if y >= 2011 and not is_wet(status[y], y, circuit):
            s = C.stop_losses(data, status, y)
            if stayers:
                s["sc"] = sc_costs_vs_stayers(data, status, y)
            if len(s["green"]) >= 3:
                sc = float(np.median(s["sc"])) if len(s["sc"]) >= 3 else np.nan
                out[y] = (float(np.median(s["green"])), sc, len(s["green"]), len(s["sc"]))
    return out


def discount(costs, crew, leave_out=None):
    """Median alpha_SC over races with values in [0, 1] (calibrate.py's rule), without one race."""
    a = [(g - s) / (g - crew) for y, (g, s, _, _) in costs.items() if y != leave_out and np.isfinite(s)]
    return float(np.median([v for v in a if 0 <= v <= 1]))


def run(circuit="singapore", crew=None, alpha=None, data_dir=None, stayers=False):
    """All tests for one circuit. alpha=None: leave-one-race-out discount from this circuit.
    stayers=True measures SC stops against cars that stayed out (Amendment 1)."""
    data = load(circuit, data_dir)
    status = C.all_status(data)
    years = [y for y in sorted(status) if y >= 2011]
    costs = stop_costs(data, status, years, circuit, stayers)
    a_for = (lambda y: alpha) if alpha is not None else (lambda y: discount(costs, crew, y))
    cost = lambda y, al: costs[y][0] - al * (costs[y][0] - crew)
    res = dict(circuit=circuit, wet=[y for y in years if is_wet(status[y], y, circuit)], stop=[], pairs=[],
               places=[], placebo=[])
    for y in costs:
        if np.isfinite(costs[y][1]):
            res["stop"].append(dict(year=y, green=costs[y][0], sc=costs[y][1], model=cost(y, a_for(y)),
                                    geometry=cost(y, GEOMETRY_ALPHA)))
    for y in years:
        if is_wet(status[y], y, circuit):
            continue
        r, n = race(data, y), len(status[y]["status"])
        for a, b, kind, _ in status[y]["runs"]:
            if kind != C.SC or a < 5 or b > n - 5:
                continue
            g = places(r, a, b)
            if g:
                res["places"].append(dict(year=y, a=a, b=b, soon=g[0], finish=g[1], n_waited=g[2], n_early=g[3]))
            if y not in costs:
                continue
            w, e, _ = groups(r, a, b)
            for i, j in itertools.product(w, e):
                lead = r["cum"][a - 2, j] - r["cum"][a - 2, i]
                res["pairs"].append(dict(year=y, a=a, lead=float(lead), model=bool(lead > cost(y, a_for(y))),
                                         green=bool(lead > costs[y][0]), ahead=bool(r["pos"][b, i] < r["pos"][b, j])))
        green = status[y]["status"] == C.GREEN
        for a in range(15, n - 8, 3):                    # imaginary three-lap SCs in all-Green stretches
            if green[a - WINDOW - 2:a + 4].all():
                g = places(r, a, a + 2)
                if g:
                    res["placebo"].append(dict(year=y, soon=g[0], finish=g[1]))
    return res


def summary(res):
    out = {}
    s = res["stop"]
    if s:
        mae = lambda k: float(np.mean([abs(x["sc"] - x[k]) for x in s]))
        out["stop"] = dict(n=len(s), model=mae("model"), none=mae("green"), geometry=mae("geometry"))
    p = res["pairs"]
    if p:
        c = [x for x in p if x["model"] != x["green"]]
        ok = lambda q, k: sum(x[k] == x["ahead"] for x in q)
        out["pairs"] = dict(n=len(p), model=ok(p, "model"), green=ok(p, "green"), contested=len(c),
                            contested_right=ok(c, "model"), contested_periods=len({(x["year"], x["a"]) for x in c}))
    for k in ("soon", "finish"):
        x = [q[k] for q in res["places"]]
        yrs = sorted({q["year"] for q in res["placebo"]})
        z = [np.mean([q[k] for q in res["placebo"] if q["year"] == y]) for y in yrs]
        if x:
            out[k] = dict(n=len(x), mean=float(np.mean(x)), p=sign_flip_p(x),
                          placebo=float(np.mean(z)) if z else np.nan, placebo_races=len(z))
    return out


def show(title, res):
    print("==", title, "| wet races excluded:", res["wet"])
    for k in ("stop", "places"):
        for x in res[k]:
            print("  ", k, {a: round(b, 2) if isinstance(b, float) else b for a, b in x.items()})
    for (y, a), q in itertools.groupby(res["pairs"], lambda x: (x["year"], x["a"])):
        q = [x for x in q if x["model"] != x["green"]]
        print("   contested pairs %d lap %d: %d, model right on %d" % (y, a, len(q), sum(x["ahead"] == x["model"] for x in q)))
    for k, v in summary(res).items():
        print("  ", k.upper(), {a: round(b, 3) if isinstance(b, float) else b for a, b in v.items()})


def main():
    import f1sim as F
    cal = C.calibrate(C.load_all(), F.default_params())
    crew, old = cal["crew"]["mean"], cal["alpha_sc"]
    d = load("singapore")
    st = C.all_status(d)
    new = discount(stop_costs(d, st, sorted(st), "singapore", True), crew)
    print("Singapore SC discount: %.2f against all cars (as calibrated), %.2f against cars that stayed out" % (old, new))
    show("singapore, as calibrated", run("singapore", crew))
    show("singapore, SC cost against cars that stayed out", run("singapore", crew, stayers=True))
    for c in ("melbourne", "montreal"):
        for a in (old, new):
            show("%s, Singapore discount %.2f" % (c, a), run(c, crew, a, stayers=True))


if __name__ == "__main__":
    main()

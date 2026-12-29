"""
calibrate.py - ground the simulator in real Singapore Grand Prix data.

Inputs (small CSV files in data/, see data/README.md):
  singapore_laps.csv, singapore_pit_stops.csv, singapore_races.csv   (Jolpica-F1, 2008-2025)
  openf1_stints.csv, openf1_laps.csv, openf1_pit.csv, openf1_race_control.csv   (OpenF1, 2023-2025)

What it estimates:
  * per-lap track status (Green / VSC / SC) inferred from the field's lap times
    relative to a rolling local Green pace (robust to wet-to-dry races),
    validated against OpenF1 race-control messages, with the sensitivity of
    P_GS to the classification threshold;
  * the Markov chain by maximum likelihood (transition counts), a Beta posterior
    for P_GS, the lap-1 SC probability and the phase-type SC duration law;
  * neutralised pace ratios k_VSC, k_SC;
  * the Green net pit-transit loss, the stationary-time distribution and the
    measured pit-lane traversal time (2025, 80 km/h pit lane), and the
    empirical Safety-Car pit-loss discount alpha_SC (dry races, physically
    possible values only, bootstrap CI);
  * the race-lap trend (fuel burn + track evolution) and per-compound tyre
    wear rates, identified jointly from 2023-2025 stints with driver x race
    fixed effects (tyre age resets at a stop, race lap does not), with
    driver x race clustered standard errors;
  * held-out validation in raw lap-time space (within a stint and across a
    pit stop, against flat and fuel-only baselines), SC durations and onsets.

Only numpy and the standard library are required.
"""

import csv
import io
import math
import os
import urllib.request

import numpy as np

GREEN, VSC, SC = 0, 1, 2
RAW_URL = "https://raw.githubusercontent.com/dinukacodes/f1-pit-strategy-simulator/main/data/"
SOURCE = ("Jolpica-F1 (Ergast successor) https://github.com/jolpica/jolpica-f1 and OpenF1 https://openf1.org, "
          "Singapore Grand Prix 2008-2025, CC BY-NC-SA 4.0")
NEUTRAL_RATIO = 1.18     # lap slower than 118% of local Green pace -> neutralised (lap >= 2)
REF_HALF_WINDOW = 7      # [laps] local Green pace = lower quartile of field medians within +/- 7 laps
REF_QUANTILE = 25        # [%]   a 15-lap window tolerates a neutralised period of up to ~3 laps per side
WET_RACES = {2017: "wet start", 2022: "wet start, delayed"}   # excluded from the SC pit-loss discount
LAP1_RATIO = 1.25        # a standing start is slow anyway, so lap 1 needs a higher bar
MIN_STAYERS = 3          # an SC stop needs >= 3 cars that stayed out to be measured against
MIN_STINTS = 30         # a compound needs >= 30 clean stints for its own wear estimate
SC_GAP_S = 1.5           # field closed up to < 1.5 s median gap -> Safety Car (bunching)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _find_data_dir():
    here = os.path.dirname(os.path.abspath(globals().get("__file__", "x")))
    for d in ("data", "../data", os.path.join(here, "..", "data")):
        if os.path.exists(os.path.join(d, "singapore_laps.csv")):
            return d
    return None


def read_csv(name, data_dir=None):
    """Read data/<name> as a dict of numpy arrays (numbers converted where possible).

    Falls back to the copy on GitHub when the file is not available locally (Colab)."""
    d = data_dir or _find_data_dir()
    if d is not None and os.path.exists(os.path.join(d, name)):
        text = open(os.path.join(d, name), encoding="utf-8").read()
    else:
        with urllib.request.urlopen(RAW_URL + name, timeout=60) as r:
            text = r.read().decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(text)))
    out = {}
    for k in rows[0]:
        col = [r[k] for r in rows]
        try:
            out[k] = np.array([float(v) if v != "" else np.nan for v in col])
        except ValueError:
            out[k] = np.array(col)
    return out


def load_all(data_dir=None):
    names = ["singapore_laps", "singapore_pit_stops", "singapore_races", "openf1_stints",
             "openf1_laps", "openf1_pit", "openf1_race_control"]
    return {n: read_csv(n + ".csv", data_dir) for n in names}


# ---------------------------------------------------------------------------
# Track status from lap times
# ---------------------------------------------------------------------------

def _runs(mask):
    """[(start, end)] index runs where mask is True (inclusive)."""
    out, start = [], None
    for i, v in enumerate(list(mask) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i - 1))
            start = None
    return out


def race_matrix(laps, year):
    """(n_laps, n_drivers) lap-time matrix [s] for one race, NaN where a car did not run."""
    m = laps["year"] == year
    drivers = sorted(set(laps["driver"][m]))
    n = int(laps["lap"][m].max())
    T = np.full((n, len(drivers)), np.nan)
    col = {d: j for j, d in enumerate(drivers)}
    for l, d, t in zip(laps["lap"][m], laps["driver"][m], laps["time_s"][m]):
        T[int(l) - 1, col[d]] = t
    return T, drivers


def local_reference(med, half=REF_HALF_WINDOW, q=REF_QUANTILE):
    """Rolling local Green pace [s] per lap: the q-th percentile of the field-median
    lap times within +/- half laps (lap 1 excluded). A race-wide median fails in
    wet-to-dry races (2017: dry laps are ~15% faster than wet ones)."""
    n = len(med)
    ref = np.empty(n)
    for l in range(n):
        lo, hi = max(1, l - half), min(n, l + half + 1)
        ref[l] = np.nanpercentile(med[lo:hi], q)
    return ref


def infer_status(laps, year, neutral_ratio=None):
    """Infer Green / VSC / SC for every lap of one race.

    A lap is neutralised when the field's median lap time exceeds neutral_ratio
    (default NEUTRAL_RATIO) times the local Green pace (local_reference). A
    neutralised period is a Safety Car when the field has closed up behind it
    (median gap among the top ten < SC_GAP_S at its end), otherwise a VSC
    (which keeps the gaps). Returns dict(status, ratio, ref_s, runs) with
    runs = [(first_lap, last_lap, kind, end_gap_s)] and ref_s the per-lap
    local reference.
    """
    T, _ = race_matrix(laps, year)
    med = np.nanmedian(T, axis=1)
    ref = local_reference(med)
    ratio = med / ref
    neutral = ratio > (NEUTRAL_RATIO if neutral_ratio is None else neutral_ratio)
    neutral[0] = ratio[0] > LAP1_RATIO
    cum = np.cumsum(np.nan_to_num(T, nan=0.0), axis=0)
    cum[~np.isfinite(T)] = np.nan
    status = np.zeros(len(med), dtype=int)
    runs = []
    for a, b in _runs(neutral):
        row = np.sort(cum[b][np.isfinite(cum[b])])[:10]
        end_gap = float(np.median(np.diff(row))) if len(row) > 2 else np.nan
        if year < 2015:
            kind = SC                                   # the VSC exists from 2015
        elif b == a:
            kind = VSC                                  # an SC takes at least two laps (deploy + in)
        else:
            kind = SC if end_gap < SC_GAP_S else VSC
        status[a:b + 1] = kind
        runs.append((a + 1, b + 1, kind, end_gap))
    return dict(status=status, ratio=ratio, ref_s=ref, runs=runs)


def all_status(data, neutral_ratio=None):
    years = [int(y) for y in data["singapore_races"]["year"]]
    return {y: infer_status(data["singapore_laps"], y, neutral_ratio) for y in years}


def threshold_sensitivity(data, ratios=(1.10, 1.14, 1.18, 1.22, 1.26)):
    """P_GS, minimum SC length and number of SC / VSC periods for each classification threshold."""
    out = []
    for r in ratios:
        st = all_status(data, r)
        seqs = [st[y]["status"] for y in sorted(st)]
        k, n = onset_counts(seqs, SC)
        D = durations(seqs, SC)
        out.append(dict(neutral_ratio=r, p_gs=k / n, sc_onsets=k, sc_min_laps=int(D.min()) if len(D) else 0,
                        n_vsc=int(sum(1 for y in st for a, b, kind, _ in st[y]["runs"] if kind == VSC))))
    return out


def race_control_check(data, status):
    """OpenF1 race-control Safety-Car / VSC messages next to the inferred status of that lap."""
    rc = data["openf1_race_control"]
    out = []
    for y, l, msg in zip(rc["year"], rc["lap"], rc["message"]):
        y, l = int(y), int(l)
        if "SAFETY CAR" in msg and "INFRINGEMENT" not in msg and y in status:
            out.append((y, l, msg, int(status[y]["status"][l - 1])))
    return out


# ---------------------------------------------------------------------------
# Markov chain estimation
# ---------------------------------------------------------------------------

def transition_counts(seqs):
    """3x3 lap-to-lap transition counts n_ij over all races."""
    C = np.zeros((3, 3), dtype=int)
    for s in seqs:
        for a, b in zip(s[:-1], s[1:]):
            C[a, b] += 1
    return C


def mle_matrix(C):
    """Maximum-likelihood transition matrix P_ij = n_ij / sum_k n_ik."""
    C = np.asarray(C, float)
    return C / np.maximum(C.sum(1, keepdims=True), 1)


def durations(seqs, state):
    out = []
    for s in seqs:
        for a, b in _runs(np.asarray(s) == state):
            out.append(b - a + 1)
    return np.array(out)


def onset_counts(seqs, state):
    """Green -> state onsets (laps >= 2) and the number of Green origins."""
    n_on, n_g = 0, 0
    for s in seqs:
        for l in range(1, len(s)):
            if s[l - 1] == GREEN:
                n_g += 1
                n_on += int(s[l] == state)
    return n_on, n_g


def beta_ci(k, n, level=0.95, prior=(1.0, 1.0), seed=0):
    """Posterior mean and equal-tailed credible interval for a Bernoulli probability."""
    rng = np.random.default_rng(seed)
    a, b = prior[0] + k, prior[1] + n - k
    d = rng.beta(a, b, 400_000)
    return a / (a + b), float(np.quantile(d, (1 - level) / 2)), float(np.quantile(d, (1 + level) / 2))


def phase_type_fit(D):
    """m = min duration, p_SS = sum(D - m) / sum(D - m + 1) (maximum likelihood)."""
    D = np.asarray(D, float)
    m = int(D.min())
    return m, float((D - m).sum() / (D - m + 1).sum())


def phase_type_cdf(x, m, pss):
    x = np.floor(np.asarray(x, float))
    return np.where(x < m, 0.0, 1.0 - pss ** (x - m + 1))


def ks_discrete(D, m, pss):
    """KS distance between the empirical law of D and the phase-type law."""
    D = np.sort(np.asarray(D, float))
    xs = np.arange(1, D.max() + 2)
    emp = np.array([(D <= x).mean() for x in xs])
    return float(np.max(np.abs(emp - phase_type_cdf(xs, m, pss))))


def ks_pvalue_bootstrap(D, m, pss, n_boot=4000, seed=1):
    """Parametric-bootstrap p-value of the KS distance for a fixed (held-out) law."""
    rng = np.random.default_rng(seed)
    d0 = ks_discrete(D, m, pss)
    sims = m + rng.geometric(1 - pss, size=(n_boot, len(D))) - 1 if pss > 0 else np.full((n_boot, len(D)), m)
    ds = np.array([ks_discrete(s, m, pss) for s in sims])
    return d0, float((ds >= d0 - 1e-12).mean())


def poisson_two_sided_p(k, lam):
    pmf = lambda j: math.exp(-lam + j * math.log(lam) - math.lgamma(j + 1))
    pk = pmf(k)
    return min(1.0, sum(pmf(j) for j in range(0, int(lam * 4 + 30)) if pmf(j) <= pk * (1 + 1e-9)))


# ---------------------------------------------------------------------------
# Neutralised pace and pit loss
# ---------------------------------------------------------------------------

def neutral_ratios(status):
    """Median lap-time ratio on the interior laps of SC and VSC periods (edge laps are partial)."""
    out = {}
    for kind in (SC, VSC):
        r = []
        for y, s in status.items():
            for a, b, k, _ in s["runs"]:
                if k == kind:
                    inner = range(a + 1, b) if b - a >= 2 else range(a, b + 1)
                    r += [s["ratio"][l - 1] for l in inner if l > 1]
        out[kind] = (float(np.median(r)), len(r)) if r else (np.nan, 0)
    return out


def stop_losses(data, status, year):
    """Net pit losses [s] of one race: in-lap + out-lap minus two reference laps.

    Green stops use the driver's median clean Green lap; stops whose in-lap and
    out-lap are both under SC are compared with the cars that did NOT stop around
    those laps (at least MIN_STAYERS of them). The median of all cars must not be
    used: when most of the field stops under the SC it is itself the time of a
    stopping car, and the stop looks almost free (see BACKTEST.md)."""
    T, drivers = race_matrix(data["singapore_laps"], year)
    col = {d: j for j, d in enumerate(drivers)}
    ps = data["singapore_pit_stops"]
    m = ps["year"] == year
    st = status[year]["status"]
    pit_laps, pit_in = {}, {}
    for d, l in zip(ps["driver"][m], ps["lap"][m]):
        pit_laps.setdefault(d, set()).update({int(l), int(l) + 1})
        pit_in.setdefault(d, set()).add(int(l))
    green, under_sc = [], []
    for d, l in zip(ps["driver"][m], ps["lap"][m]):
        l, j = int(l), col.get(d)
        if j is None or l + 1 > T.shape[0] or l < 2:
            continue
        tin, tout = T[l - 1, j], T[l, j]
        if not (np.isfinite(tin) and np.isfinite(tout)):
            continue
        if st[l - 1] == GREEN and st[l] == GREEN:
            clean = [T[k, j] for k in range(1, T.shape[0])
                     if st[k] == GREEN and (k + 1) not in pit_laps.get(d, ()) and np.isfinite(T[k, j])]
            if len(clean) >= 10:
                loss = tin + tout - 2 * np.median(clean)
                if 0 < loss < 60:
                    green.append(loss)
        elif st[l - 1] == SC and st[l] == SC:
            two = T[l - 1] + T[l]
            stay = [two[k] for k, q in enumerate(drivers)
                    if not pit_in.get(q, set()) & {l - 1, l, l + 1} and np.isfinite(two[k])]
            if len(stay) < MIN_STAYERS:
                continue
            loss = tin + tout - np.median(stay)
            if -10 < loss < 60:
                under_sc.append(loss)
    return dict(green=np.array(green), sc=np.array(under_sc))


def fit_shifted_lognormal(x, shift):
    y = np.log(np.asarray(x) - shift)
    return float(y.mean()), float(y.std(ddof=1))


# ---------------------------------------------------------------------------
# Tyre wear from stints
# ---------------------------------------------------------------------------

def clean_stint_laps(data, status, years):
    """Clean Green laps with compound and tyre age: list of (year, stint_key, compound, age, lap, t)."""
    S, L = data["openf1_stints"], data["openf1_laps"]
    lap_t = {(int(y), int(dn), int(l)): (t, int(po)) for y, dn, l, t, po in
             zip(L["year"], L["driver_number"], L["lap"], L["lap_s"], L["pit_out_lap"])}
    rows = []
    for y, dn, sn, c, a, b, age0 in zip(S["year"], S["driver_number"], S["stint"], S["compound"],
                                        S["lap_start"], S["lap_end"], S["tyre_age_at_start"]):
        y, dn, a, b = int(y), int(dn), int(a), int(b)
        if y not in years or c not in ("SOFT", "MEDIUM", "HARD") or y not in status:
            continue
        st = status[y]["status"]
        pts = []
        for l in range(a + 1, b):                       # drop the out-lap (a) and the in-lap (b)
            t, po = lap_t.get((y, dn, l), (np.nan, 1))
            if l >= 3 and np.isfinite(t) and not po and l <= len(st) and st[l - 1] == GREEN \
                    and st[l - 2] == GREEN:             # also drop the restart lap after a neutralisation
                pts.append((l, (age0 if age0 == age0 else 0) + (l - a), t))
        if len(pts) >= 6:
            ts = np.array([q[2] for q in pts])
            keep = ts < 1.03 * np.median(ts)            # traffic, mistakes, blue flags
            rows += [(y, "%d-%d-%d" % (y, dn, int(sn)), c, age, l, t) for (l, age, t), k in zip(pts, keep) if k]
    return rows


def _driver_race(stint_key):
    """'2024-16-2' (year-driver-stint) -> '2024-16' (one driver in one race)."""
    return stint_key.rsplit("-", 1)[0]


def _cluster_ols(X, y, groups):
    """OLS of y on X with cluster-robust (CR1) standard errors. Returns (beta, se)."""
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    bread = np.linalg.pinv(X.T @ X)
    ug = np.unique(groups)
    meat = np.zeros((X.shape[1], X.shape[1]))
    for g in ug:
        m = groups == g
        sg = X[m].T @ e[m]
        meat += np.outer(sg, sg)
    G, (n, k) = len(ug), X.shape
    V = bread @ meat @ bread * (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
    return b, np.sqrt(np.maximum(np.diag(V), 0))


def fit_fuel_wear(rows):
    """Joint fit of the race-lap trend and per-compound wear with driver x race fixed effects.

    Model: t = a_{driver,race} + f * lap + sum_c (w_c * age + d_c) * [compound = c],
    MEDIUM is the reference compound for the offsets d_c. Within one stint, age
    and lap move together, so a stint fixed effect cannot separate wear from
    fuel; within one driver's race the tyre age resets at the stop while the
    lap does not, which identifies both. Only driver-races with >= 2 clean
    stints are used. Standard errors are clustered by driver-race (laps of one
    race share traffic, weather and car set-up).

    f is the lap-time change per race lap from fuel burn and track evolution
    together (negative: the car gets faster). Returns dict(lap_slope,
    lap_slope_se, wear={c: (slope, se, n_laps, n_stints)}, offset={c: (d, se)},
    n_laps, n_groups).
    """
    comps = ("SOFT", "MEDIUM", "HARD")
    by_group = {}
    for x in rows:
        by_group.setdefault(_driver_race(x[1]), set()).add(x[1])
    r = [x for x in rows if len(by_group[_driver_race(x[1])]) >= 2]
    g = np.array([_driver_race(x[1]) for x in r])
    c = np.array([x[2] for x in r])
    age = np.array([x[3] for x in r], float)
    lap = np.array([x[4] for x in r], float)
    t = np.array([x[5] for x in r], float)
    cols = [lap] + [age * (c == k) for k in comps] + [(c == k).astype(float) for k in ("SOFT", "HARD")]
    X, y = np.column_stack(cols), t.copy()
    for gg in np.unique(g):                                 # within (fixed-effects) transformation
        m = g == gg
        X[m] -= X[m].mean(0)
        y[m] -= y[m].mean()
    keep = np.abs(X).sum(0) > 0                             # drop a compound absent from the sample
    b_, se_ = _cluster_ols(X[:, keep], y, g)
    b, se = np.full(X.shape[1], np.nan), np.full(X.shape[1], np.nan)
    b[keep], se[keep] = b_, se_
    wear = {}
    for i, k in enumerate(comps):
        m = c == k
        if keep[1 + i]:
            wear[k] = (float(b[1 + i]), float(se[1 + i]), int(m.sum()), len(set(x[1] for x in r if x[2] == k)))
    offset = {"MEDIUM": (0.0, 0.0), "SOFT": (float(b[4]), float(se[4])), "HARD": (float(b[5]), float(se[5]))}
    return dict(lap_slope=float(b[0]), lap_slope_se=float(se[0]), wear=wear, offset=offset,
                n_laps=len(r), n_groups=len(np.unique(g)))


def fit_wear(rows, fuel_slope_s_per_lap):
    """Per-compound wear slope GIVEN an assumed fuel slope (stint fixed effects).

    Kept as a diagnostic only: within a stint, age and race lap are collinear,
    so the slope it returns equals the raw within-stint slope plus the assumed
    fuel slope (the earlier calibration's flaw). fit_fuel_wear identifies both.
    Returns {compound: (slope, stint-clustered se, n_laps, n_stints)}."""
    out = {}
    for c in ("SOFT", "MEDIUM", "HARD"):
        r = [x for x in rows if x[2] == c]
        keys = sorted(set(x[1] for x in r))
        if len(keys) < 2:
            continue
        xs, ys, gs = [], [], []
        for k in keys:
            rr = [x for x in r if x[1] == k]
            a = np.array([x[3] for x in rr], float)
            t = np.array([x[5] + fuel_slope_s_per_lap * (x[4] - 1) for x in rr])
            xs.append(a - a.mean())
            ys.append(t - t.mean())
            gs += [k] * len(rr)
        x, y = np.concatenate(xs), np.concatenate(ys)
        b, se = _cluster_ols(x[:, None], y, np.array(gs))
        out[c] = (float(b[0]), float(se[0]), len(x), len(keys))
    return out


def _trend(rows, fit, kind):
    """Model lap-time trend for each row: flat, fuel (race-lap trend) or fuel+wear."""
    out = np.zeros(len(rows))
    if kind == "flat":
        return out
    f = fit["lap_slope"]
    for i, x in enumerate(rows):
        out[i] = f * x[4]
        if kind == "fuel+wear":
            out[i] += fit["wear"].get(x[2], (0.0,))[0] * x[3] + fit["offset"][x[2]][0]
    return out


def heldout_wear_tests(test_rows, fit, n_anchor=3, n_cross=5):
    """Held-out tests of the lap-time model in RAW lap-time space (no assumed correction).

    within: each test stint is anchored on its first n_anchor clean laps and the
            rest of the stint is predicted (fuel gain and tyre wear largely cancel
            here, so a flat line is a strong baseline);
    across: the first n_cross clean laps after a pit stop are predicted from the
            last n_cross clean laps before it (same driver, same race). This is the
            jump that pit strategy depends on: fresh tyres vs fuel burnt.
    Models: flat (no trend), fuel (race-lap trend only), fuel+wear (full model).
    Returns {"within": {model: rmse}, "across": {model: rmse}, "n_within", "n_across"}.
    """
    models = ("flat", "fuel", "fuel+wear")
    by = {}
    for x in test_rows:
        by.setdefault(x[1], []).append(x)
    for k in by:
        by[k].sort(key=lambda x: x[4])
    ew = {m: [] for m in models}
    ea = {m: [] for m in models}
    for k, rr in sorted(by.items()):
        t = np.array([x[5] for x in rr])
        if len(rr) > n_anchor + 2:
            for m in models:
                tr = _trend(rr, fit, m)
                c0 = np.mean(t[:n_anchor] - tr[:n_anchor])
                ew[m] += list(t[n_anchor:] - c0 - tr[n_anchor:])
        y, dn, sn = k.rsplit("-", 2)
        k2 = "%s-%s-%d" % (y, dn, int(sn) + 1)
        if k2 in by:
            A, B = rr[-n_cross:], by[k2][:n_cross]
            tA, tB = np.array([x[5] for x in A]), np.array([x[5] for x in B])
            for m in models:
                c0 = np.mean(tA - _trend(A, fit, m))
                ea[m] += list(tB - c0 - _trend(B, fit, m))
    rmse = lambda e: float(np.sqrt(np.mean(np.square(e)))) if len(e) else np.nan
    return dict(within={m: rmse(ew[m]) for m in models}, across={m: rmse(ea[m]) for m in models},
                n_within=len(ew["flat"]), n_across=len(ea["flat"]))


# ---------------------------------------------------------------------------
# Everything together
# ---------------------------------------------------------------------------

def calibrate(data=None, p=None):
    """Run the full calibration.

    Returns a dict with the inferred status, the Markov-chain estimates, the pit
    and tyre fits, 'params' (changes to apply with f1sim.with_params) and
    'validation' (held-out metrics)."""
    import f1sim as F
    data = data or load_all()
    p = p or F.default_params()
    status = all_status(data)
    years = sorted(status)
    seqs = [status[y]["status"] for y in years]
    C = transition_counts(seqs)
    P = mle_matrix(C)
    lap1_sc = sum(int(s[0] == SC) for s in seqs)
    n_gs, n_g = onset_counts(seqs, SC)
    vsc_seqs = [status[y]["status"] for y in years if y >= 2015]
    n_gv, n_gv_g = onset_counts(vsc_seqs, VSC)
    D_sc = durations(seqs, SC)
    D_v = durations(vsc_seqs, VSC)
    m_sc, pss = phase_type_fit(D_sc)
    ratios = neutral_ratios(status)
    k_sc = ratios[SC][0]

    # crew time and Green pit loss (2025, 80 km/h pit lane)
    of = data["openf1_pit"]
    m25 = of["year"] == 2025
    stop25 = of["stop_s"][m25 & np.isfinite(of["stop_s"])]
    shift = float(np.floor((stop25.min() - 0.1) * 10) / 10)
    mu, sg = fit_shifted_lognormal(stop25, shift)
    mean_crew = shift + math.exp(mu + sg ** 2 / 2)
    L25 = stop_losses(data, status, 2025)
    dT_G = float(np.median(L25["green"]) - np.median(stop25))
    # pit-lane geometry, MEASURED (2025): OpenF1 lane_s is pit entry -> pit exit
    # including the stop; lane_s - stop_s is the drive-through time T_pit. The
    # bypassed track section then follows from dT_G = T_pit - T_bypass.
    both = m25 & np.isfinite(of["lane_s"]) & np.isfinite(of["stop_s"])
    t_lane = float(np.median(of["lane_s"][m25 & np.isfinite(of["lane_s"])]))
    t_pit = float(np.median(of["lane_s"][both] - of["stop_s"][both]))
    t_bypass = t_pit - dT_G
    alpha_sc_geom = (k_sc - 1) * t_bypass / dT_G

    # SC discount on the pit loss, measured: in a race with both Green and SC stops the
    # crew time cancels in median(Green loss) - median(SC loss) = alpha_SC * dT_G(year),
    # with dT_G(year) = median(Green loss) - E[C]. The geometry above predicts only
    # alpha_sc_geom (a few %), so alpha_SC is used as an EMPIRICAL quantity: wet races
    # are dropped and a race-level value outside [0, 1] (an SC stop cheaper than the
    # stationary time, or dearer than a Green stop) is reported but not used.
    def _alpha(g, s_):
        return float((np.median(g) - np.median(s_)) / (np.median(g) - mean_crew))
    tb = []
    for y in years:
        if y >= 2011:
            Ly = stop_losses(data, status, y)
            if len(Ly["sc"]) >= 3 and len(Ly["green"]) >= 3:
                a_ = _alpha(Ly["green"], Ly["sc"])
                reason = "wet race (%s)" % WET_RACES[y] if y in WET_RACES else \
                    ("alpha outside [0, 1]" if not 0 <= a_ <= 1 else "")
                tb.append(dict(year=y, n_sc=len(Ly["sc"]), n_green=len(Ly["green"]), green_s=float(np.median(Ly["green"])),
                               sc_s=float(np.median(Ly["sc"])), alpha_sc=a_, used=not reason, excluded=reason,
                               green=Ly["green"], sc=Ly["sc"]))
    used = [x for x in tb if x["used"]]
    alpha_sc = float(np.median([x["alpha_sc"] for x in used])) if used else p["alpha_sc"]
    rng = np.random.default_rng(7)
    boot = []
    for _ in range(2000):                                 # resample stops within each race
        v = [_alpha(rng.choice(x["green"], len(x["green"])), rng.choice(x["sc"], len(x["sc"]))) for x in used]
        boot.append(np.median(np.clip(v, 0, 1)))
    alpha_sc_ci = (float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975)))
    k_vsc = ratios[VSC][0] if ratios[VSC][1] else p["k_vsc"]
    # no usable VSC stops in the data: assume the discount scales with the slowdown, as in the geometry
    alpha_vsc = float(np.clip(alpha_sc * (k_vsc - 1) / (k_sc - 1), 0, 1))

    # tyre wear and race-lap trend, identified jointly (driver x race fixed effects):
    # fit on 2023-2024, test on 2025; the final fit uses all three seasons
    tr = clean_stint_laps(data, status, {2023, 2024})
    te = clean_stint_laps(data, status, {2025})
    allr = clean_stint_laps(data, status, {2023, 2024, 2025})
    fw_tr, fw_all = fit_fuel_wear(tr), fit_fuel_wear(allr)
    held = heldout_wear_tests(te, fw_tr)
    loyo = {}
    for y in (2023, 2024, 2025):                          # leave-one-season-out
        loyo[y] = heldout_wear_tests(clean_stint_laps(data, status, {y}),
                                     fit_fuel_wear(clean_stint_laps(data, status, {2023, 2024, 2025} - {y})))
    # diagnostics of the old approach: wear given an ASSUMED fuel slope, and with none
    fuel_assumed = p["gamma_s_per_kg"] * p["burn_kg_per_lap"]
    wear_if_fuel_assumed, wear_if_no_fuel = fit_wear(allr, fuel_assumed), fit_wear(allr, 0.0)
    gamma_fit = -fw_all["lap_slope"] / p["burn_kg_per_lap"]
    # the model's average wear growth per lap is ~ k_c * (1 + beta * m_mid) (eta is small)
    m_mid = p["m0_kg"] - p["burn_kg_per_lap"] * (p["n_laps"] / 2)
    k_fit = dict(p["k_s_per_lap"])
    wear_assumed = []
    for c, v in fw_all["wear"].items():
        if v[3] >= MIN_STINTS:
            k_fit[c] = max(v[0], 0.005) / (1 + p["beta_per_kg"] * m_mid)
    for c in ("SOFT", "MEDIUM", "HARD"):            # thinly observed compounds keep the assumed ratio to MEDIUM
        if c not in fw_all["wear"] or fw_all["wear"][c][3] < MIN_STINTS:
            k_fit[c] = k_fit["MEDIUM"] * p["k_s_per_lap"][c] / p["k_s_per_lap"]["MEDIUM"]
            wear_assumed.append(c)

    # held-out Markov-chain tests: fit on 2008-2017, test on 2018-2025
    old = [status[y]["status"] for y in years if y <= 2017]
    new = [status[y]["status"] for y in years if y >= 2018]
    m_old, pss_old = phase_type_fit(durations(old, SC))
    D_new = durations(new, SC)
    ks_d, ks_p = ks_pvalue_bootstrap(D_new, m_old, pss_old)
    k_old, n_old = onset_counts(old, SC)
    k_new, n_new = onset_counts(new, SC)
    lam = k_old / n_old * n_new

    params = dict(
        p_gs=n_gs / n_g, p_gv=n_gv / n_gv_g if n_gv else p["p_gv"],
        p_vv=float(P[VSC, VSC]) if C[VSC].sum() else p["p_vv"],
        p_lap1_sc=lap1_sc / len(seqs), sc_min_laps=m_sc, p_ss=pss,
        k_sc=k_sc, k_vsc=k_vsc,
        crew_shift_s=shift, crew_mu=mu, crew_sigma=sg,
        t_pit_s=t_pit, t_bypass_s=t_bypass, k_s_per_lap=k_fit, gamma_s_per_kg=gamma_fit,
        alpha_mode="fixed", alpha_sc=alpha_sc, alpha_vsc=alpha_vsc,
    )
    return dict(
        status=status, years=years, transition_counts=C, P=P, n_races=len(seqs), source=SOURCE,
        lap1_sc=lap1_sc, onsets_sc=(n_gs, n_g), onsets_vsc=(n_gv, n_gv_g), p_gs_posterior=beta_ci(n_gs, n_g),
        sc_durations=D_sc, vsc_durations=D_v, sc_fit=(m_sc, pss), ratios=ratios,
        threshold_sensitivity=threshold_sensitivity(data),
        crew=dict(stops=stop25, shift=shift, mu=mu, sigma=sg, mean=mean_crew),
        pit2025=L25, dT_G=dT_G, t_lane=t_lane, t_pit=t_pit, t_bypass=t_bypass, alpha_sc_geometry=alpha_sc_geom,
        sc_stop_years=tb, alpha_sc=alpha_sc, alpha_sc_ci=alpha_sc_ci, alpha_vsc=alpha_vsc,
        fuel_wear_train=fw_tr, fuel_wear=fw_all, wear_assumed=wear_assumed, wear_rows=allr,
        wear_if_fuel_assumed=wear_if_fuel_assumed, wear_if_no_fuel=wear_if_no_fuel, fuel_assumed=fuel_assumed,
        race_control=race_control_check(data, status), params=params,
        validation=dict(
            heldout_within_stint_rmse_s=held["within"], heldout_across_stop_rmse_s=held["across"],
            heldout_within_laps=held["n_within"], heldout_across_laps=held["n_across"], heldout_loyo=loyo,
            heldout_sc_duration_ks=ks_d, heldout_sc_duration_ks_p=ks_p,
            heldout_sc_onsets_observed=k_new, heldout_sc_onsets_expected=lam,
            heldout_sc_onsets_poisson_p=poisson_two_sided_p(k_new, lam),
            train_sc_fit=(m_old, pss_old), test_sc_durations=D_new,
        ),
    )

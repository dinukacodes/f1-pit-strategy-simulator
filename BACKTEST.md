# Backtest against real race results

## Protocol (written before the results were computed)

**Question.** The calibrated model says that a plan which waits for a Safety Car (SC) beats a fixed one-stop, because an SC stop is much cheaper than a Green stop. Did cars that stopped under a real SC gain on cars that had just stopped under Green?

**What cannot be tested.** The model's headline (about 2.4 s of expected race time) has no direct counterpart in the data: the SC bunches the field, so the time gaps it creates are erased and only the order survives. These tests are about stop cost and track position.

**What was already known.** The per-race SC and Green stop costs at Singapore were seen during calibration, so test 1 is not blind. No position result, and nothing from the other circuits, had been looked at.

**Races.** All races with pit-stop data (2011 on). A race is wet, and excluded, if the local Green pace (`local_reference`) varies by more than 8% between lap 5 and three laps from the end, or if it is listed in `WET_RACES`. An SC period counts if it is inferred by `infer_status`, starts on lap 5 or later and ends at least five laps before the finish. `a`..`b` are its first and last laps.

**Groups.** Cars must be running at lap `b+1` and within one lap of the leader at the reference lap `r0 = max(a-11, 1)`.
- *Waited*: no stop on laps `r0+1`..`a-1`, and a stop on laps `a`..`b`.
- *Stopped early*: a stop on laps `r0+1`..`a-1`, and none on laps `a`..`b`.

**Test 1, stop cost.** For each race with at least three Green and three SC stops, predict the median SC stop cost from that race's median Green cost and a discount estimated *without that race*. Compare the mean absolute error with "no discount" and with the 43% geometric discount.

**Test 2, who comes out ahead.** For every (waited, early) pair in one SC period, the waiting car is predicted to be ahead at lap `b+1` if its lead at lap `a-1` exceeds the predicted SC stop cost (discount estimated without that race). Baseline: the same rule with the Green stop cost. Contested pairs are those where the two rules disagree. Success: the model is right on more than half of the contested pairs.

**Test 3, places gained.** Places gained from `r0` to `b+1` and from `r0` to the finish: mean of *waited* minus mean of *stopped early* in each SC period, averaged over periods, with an exact sign-flip p-value over periods. Success: positive with p < 0.05 at `b+1`. Placebo: the same calculation for imaginary three-lap SC periods in all-Green stretches.

**Unseen circuits.** The rules are applied unchanged, with the *Singapore* discount and each race's own Green stop cost, to Albert Park (Melbourne) and Circuit Gilles Villeneuve (Montreal), chosen in advance as long-running circuits with frequent Safety Cars.

Results are reported whether or not the model passes.

## Amendment 1 (after the Singapore run, before any data from the other circuits was fetched)

The Singapore run exposed a flaw in how the SC stop cost was measured: it was compared with the median lap of *all* cars on those laps, and when most of the field stops under the SC that median is made of stopping cars. Measured against cars that did **not** stop on those laps, the discount is much smaller. For the unseen circuits, tests 1 and 2 are therefore run with both Singapore discounts: the original one (0.71) and the one measured against non-stopping cars (0.36). SC stop costs at every circuit are measured against non-stopping cars (at least three needed). Test 3 does not use the discount and is unchanged.

*Correction to Amendment 1:* the 0.36 above came from a scratch calculation that wrongly dropped the four cheapest SC stops of 2015. The rule as written gives **0.45**, and that is the value used below. The slip was found after the other circuits had been run, so 0.45 was not a frozen number, but it follows from the rule and not from the results at those circuits.

---

## Results

Reproduce with `python src/backtest.py`.

**In short: mixed.** SC stops really are cheaper than Green stops, and the size of that saving helps predict who comes out ahead at circuits the model had never seen. But the saving had been overestimated, the Singapore test of track position failed, and there is no sign of a lasting gain in finishing position.

### 1. The Safety-Car discount was too large

| Dry Singapore race | Green stop | SC stop, against all cars (as first calibrated) | SC stop, against cars that stayed out |
|---|---:|---:|---:|
| 2011 | 30.3 s | 12.1 s | 18.2 s |
| 2012 | 29.9 s | 14.3 s | 21.0 s |
| 2013 | 28.1 s | 2.4 s | 19.4 s |
| 2014 | 27.9 s | 9.9 s | 16.6 s |
| 2015 | 27.9 s | 4.0 s | 13.3 s |
| 2019 | 28.5 s | 28.0 s | 26.6 s |
| 2023 | 29.7 s | 4.1 s | 17.9 s |

The median discount falls from 0.71 to **0.45**, close to the 0.43 of the baseline model. Re-running the calibrated comparison (notebook §6.8, same seeds) with 0.45 changes the headline: *pit-if-neutralised* beats the best one-stop by **0.9 s** [0.8, 1.0] instead of 2.4 s. `src/calibrate.py` and the notebook now use the corrected measure. It is still the best plan in 95% of 300 parameter draws, but the 90% range of its advantage, 0.0 to 1.3 s, reaches zero.

Mean absolute error of the predicted SC stop cost (each race predicted without itself), against cars that stayed out: 3.4 s with the fitted discount, 2.8 s with the 43% geometric discount, 9.9 s with no discount. The fitted value is no better than the geometric one.

On the unseen circuits the errors with the Singapore discount of 0.45 are 2.7 s at Montreal (2 races; 10.0 s with no discount) but 9.6 s at Melbourne (4 races; 10.4 s with no discount), so the size of the saving does not carry over to Melbourne. One race drives much of that: in 2014 the few measurable SC stops cost more (42.6 s) than Green ones (25.0 s).

### 2. Who comes out ahead

Contested pairs the model called correctly:

| Circuit | Original discount (0.71) | Corrected discount (0.45) |
|---|---:|---:|
| Singapore | 21 of 42 (50%) | 14 of 24 (58%) |
| Melbourne (unseen) | 11 of 18 | 7 of 13 |
| Montreal (unseen) | 12 of 15 | 10 of 11 |

With the model as first calibrated, Singapore **fails** the protocol's criterion (more than half). The unseen circuits pass with either discount, 23 of 33 and 17 of 24. Pairs from one SC period are not independent, and 7 of Montreal's 10 come from a single one (2023), so these counts are weaker evidence than they look.

### 3. Places gained by waiting, compared with stopping early

| Circuit | SC periods | Just after the SC | p | At the finish | p |
|---|---:|---:|---:|---:|---:|
| Singapore | 10 | +0.7 | 0.51 | −0.2 | 0.93 |
| Melbourne | 4 | +1.9 | 0.25 | −0.5 | 1.00 |
| Montreal | 3 | +2.8 | 0.25 | +0.8 | 0.75 |
| All (not in the protocol) | 17 | +1.4 | 0.08 | −0.1 | 0.95 |

This test **fails**: no circuit reaches p < 0.05. The direction just after the SC is right at all three circuits (13 of 17 periods) and the placebo is near zero (−0.1 to +0.1 places), but it is gone by the finish. With 3 or 4 periods the smallest possible p-value is 0.25 or 0.125, so Melbourne and Montreal could never have passed alone; the protocol should have allowed for that.

### Limits

Few SC periods; teams choose when to stop, so the two groups are not random; tyre compounds, damage and retirements are not controlled for; track status is inferred from lap times.

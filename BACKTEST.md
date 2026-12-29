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

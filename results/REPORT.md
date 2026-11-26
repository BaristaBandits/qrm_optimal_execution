# The Big Sell — execution baselines and liquidity-recovery characterization

Default sell-only QRM env (K=3, T=600 s, Δt=25 s, 24 decisions, tick 0.01, θ=0.7,
θ_reinit=0.85, AES [836, 1068, 1069], `partial_unit_rule=consume`, `reserve_units=1`,
terminal market sell). No forecasting, MPC or RL was implemented.

Reproduce (in a compute job; each script runs in about 1 minute on 2 CPUs):

```
python scripts/exp_a_baselines.py --out results     # Experiment A
python scripts/exp_b_recovery.py  --out results     # Experiment B
```

Code: `src/qrm_sell/policies.py` (TWAP / historical VWAP), `src/qrm_sell/analysis.py`
(background-trade reconstruction, paired statistics), `tests/test_policies.py`.
All configurations and seed lists are in `configurations.json`.

**Main caveat.** The `consume` rule removes a whole AES unit even when the order uses only
part of it. At the slice sizes used here this materially distorts depth depletion, and it
explains most of the TWAP vs VWAP differences (§A.3). Read every Experiment A comparison
with this in mind.

---

## Experiment A — TWAP vs historical VWAP

### A.1 Historical VWAP profile
- Profile estimated from 200 no-trade training episodes, using background buy and sell
  market volume (the agent is excluded). The 200 evaluation seeds are disjoint from the
  training seeds, and this is checked in code.
- Mean background volume is 107,321 shares per 600 s, split about evenly between buys and
  sells.
- The estimated weights are close to uniform (`historical_vwap_profile.csv`,
  `figures/A3_cumulative_targets_and_weights.png`):
  - max |w_k − 1/24| = 0.0043, which is at most 10% relative to the uniform weight;
  - L1 distance 0.036;
  - the largest gap between cumulative targets is 1.05% of N.
- An approximate test of flatness gives Σz² = 50.2 on 23 df (p ≈ 0.001); 4 of 24 intervals
  have |z| > 1.96, mostly lower volume late in the episode.
- The intensities are stationary, so the only real deviation the model can produce is a
  transient from starting at the invariant distribution (see §C.6). The test treats the
  normalized weights as independent, which is only approximately true. Do not read this as
  an intraday volume pattern.

### A.2 Results (200 matched seeds per N and policy)

| N | Policy | Mean proceeds ($) | Mean IS (bps) | 95% CI IS (bps) | Completion % | Mean terminal shares | Mean L2/L3 actions | Mean price shifts (agent / total) |
|---|---|---|---|---|---|---|---|---|
| 10,000 | TWAP | 999,911.25 | 1.395 | [1.051, 1.739] | 100.0 | 0.0 | 1.51 | 1.04 / 24.65 |
| 10,000 | VWAP | 999,911.87 | 1.389 | [1.047, 1.731] | 100.0 | 0.0 | 1.51 | 1.04 / 24.65 |
| 20,000 | TWAP | 1,999,822.49 | 1.395 | [1.051, 1.739] | 100.0 | 0.0 | 1.51 | 1.04 / 24.65 |
| 20,000 | VWAP | 1,999,686.41 | 2.075 | [1.717, 2.434] | 100.0 | 0.0 | 2.19 | 1.45 / 26.43 |
| 30,000 | TWAP | 2,999,442.19 | 2.367 | [2.009, 2.725] | 100.0 | 0.0 | 2.92 | 2.29 / 27.66 |
| 30,000 | VWAP | 2,999,447.22 | 2.350 | [1.994, 2.706] | 100.0 | 0.0 | 2.92 | 2.29 / 27.66 |
| 40,000 | TWAP | 3,999,252.70 | 2.376 | [2.018, 2.734] | 100.0 | 0.0 | 2.92 | 2.29 / 27.66 |
| 40,000 | VWAP | 3,999,101.13 | 2.755 | [2.374, 3.135] | 100.0 | 0.0 | 3.92 | 2.83 / 29.61 |
| 50,000 | TWAP | 4,998,849.89 | 2.808 | [2.434, 3.181] | 100.0 | 0.0 | 4.84 | 3.76 / 31.09 |
| 50,000 | VWAP | 4,998,905.71 | 2.696 | [2.322, 3.070] | 100.0 | 0.0 | 4.83 | 3.75 / 30.95 |

"L2/L3 actions" counts actions with a fill at depth ≥ 2 relative to p_ref. This can happen
without walking the book when level 1 is empty. Walking beyond the best bid (≥ 2 levels
filled in one action) is rarer:

| N | 10k | 20k | 30k | 40k | 50k |
|---|---|---|---|---|---|
| TWAP | 0.0% | 0.0% | 5.3% | 5.3% | 13.8% |
| VWAP | 0.0% | 2.5% | 5.3% | 9.5% | 13.8% |

Paired VWAP − TWAP results, same seeds. All 200 pairs are used at every N because every
episode completed.

| N | VWAP − TWAP proceeds ($) | 95% CI ($) | VWAP − TWAP IS (bps) | 95% CI (bps) | % VWAP better | % TWAP better |
|---|---|---|---|---|---|---|
| 10,000 | +0.62 | [0.31, 0.94] | −0.0062 | [−0.0094, −0.0031] | 61.5 | 38.5 |
| 20,000 | −136.08 | [−206.76, −65.40] | +0.6804 | [0.3270, 1.0338] | 42.0 | 58.0 |
| 30,000 | +5.03 | [4.07, 5.98] | −0.0168 | [−0.0199, −0.0136] | 75.5 | 24.5 |
| 40,000 | −151.57 | [−291.54, −11.60] | +0.3789 | [0.0290, 0.7288] | 41.0 | 59.0 |
| 50,000 | +55.82 | [1.97, 109.67] | −0.1116 | [−0.2193, −0.0039] | 74.0 | 26.0 |

Full statistics (SD, SE, quantiles, terminal proceeds, market-VWAP diagnostics, runtime)
are in `baseline_summary.csv` and `paired_policy_comparison.csv`. Figures A1–A6 are in
`figures/`.

### A.3 Findings
1. **The terminal rule never fired.** Every episode, for both policies and every N up to
   50,000, sold the full inventory before the deadline: 0 terminal shares and 100%
   completion. So the rankings here are not affected by the terminal rule. It will matter
   for strategies that back-load their selling.
2. **IS is small and noisy.** Mean IS is 1.4–2.8 bps with an SD of about 2.5 bps per
   episode. The noise comes mostly from about 25–31 p_ref moves per episode, almost all of
   them background-driven. Execution VWAP is 0.42–0.50 bps below market VWAP (all trades),
   which is about the half-spread, because buy-and-sell market VWAP sits near the mid.
3. **IS rises in steps with N because of unit quantization (`consume`), not liquidity.**
   - TWAP at N = 10k (417-share slices) and N = 20k (833-share slices) both remove exactly
     one 836-share unit per slice. The book paths are therefore identical, and so are the
     per-share prices and IS (1.395 bps).
   - Likewise N = 30k (1,250) and N = 40k (1,667) both remove 2 units per slice.
   - Phantom removal per episode (shares taken out of the book beyond those actually sold):

     | N | 10k | 20k | 30k | 40k | 50k |
     |---|---|---|---|---|---|
     | TWAP | 10,414 (104%) | 414 (2%) | 11,192 (37%) | 1,192 (3%) | 10,685 (21%) |

     The worst single episode removes 13,376 phantom shares.
4. **The VWAP − TWAP differences mostly reflect this quantization, not volume timing.**
   - VWAP's slices vary around TWAP's by about ±10%. At N = 20k they range from 747 to 909
     shares, so slices above 836 remove 2 units: 44% overstatement vs TWAP's 2%, and 2.09 vs
     1.47 best-bid depletions per episode. That is why VWAP is worse at 20k and 40k, where
     TWAP happens to fit unit boundaries almost exactly.
   - At 10k, 30k and 50k, VWAP is very slightly better (−0.006 to −0.11 bps).
   - The profile itself is about flat, so in this stationary model historical VWAP
     ≈ TWAP + estimation noise.

## Experiment B — trade-induced liquidity recovery

- For each seed there is a control path and an intervention path (one sell of Q at t = 0).
  Both start from the same book and use coupled random streams.
- Terminal liquidation is off on both paths, and episodes run to T.
- 200 pairs per (Q, θ_reinit).
- Δ means intervention minus control. C = hypothetical cost of selling 2,000 shares,
  measured against the current mid.

| Q | θ_reinit | pairs used (failed) | Executed Q mean [min, max] | Initial ΔL | ΔL 25s | ΔL 100s | ΔL 300s | ΔL 600s | Initial ΔC ($) | ΔC 100s ($) | Immediate redraw % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.85 | 200 (0) | 0 | +0 | +0 | +0 | +0 | +0 | +0.00 | +0.00 | 0.0 |
| 5,000 | 0.85 | 200 (0) | 5,000 [5,000, 5,000] | −1,958 | +141 | +831 | −1,166 | −388 | +2.64 | −0.11 | 29.0 |
| 10,000 | 0.85 | 200 (0) | 10,000 [10,000, 10,000] | −3,081 | +652 | +1,207 | −992 | +683 | +3.93 | +0.02 | 55.0 |
| 20,000 | 0.85 | 200 (0) | 19,851 [10,220, 20,000] | −5,843 | +690 | +1,758 | −1,420 | +460 | +5.33 | −0.07 | 64.5 |
| 30,000 | 0.85 | 200 (0) | 28,525 [10,220, 30,000] | −8,872 | −570 | +1,250 | −1,816 | +216 | +5.68 | −0.16 | 64.5 |
| 0 | 0.0 | 200 (0) | 0 | +0 | +0 | +0 | +0 | +0 | +0.00 | +0.00 | 0.0 |
| 5,000 | 0.0 | 199 (1) | 5,000 [5,000, 5,000] | +1,328 | +1,096 | +116 | −1,160 | +486 | +4.62 | +0.06 | 0.0 |
| 10,000 | 0.0 | 200 (0) | 10,000 [10,000, 10,000] | +1,745 | +2,377 | −291 | +1,402 | −1,275 | +8.61 | +0.65 | 0.0 |
| 20,000 | 0.0 | 200 (0) | 19,851 [10,220, 20,000] | −5,980 | +107 | +871 | −569 | −1,648 | +14.91 | +0.29 | 0.0 |
| 30,000 | 0.0 | 200 (0) | 28,525 [10,220, 30,000] | −14,554 | −1,964 | −160 | −1,039 | +474 | +18.65 | +0.02 | 0.0 |

The 95% CIs for every horizon (initial, 25, 50, 100, 200, 300, 600 s), the shock-mechanics
table and the half-life notes are in `recovery_tables.md` and
`recovery_confidence_intervals.csv`. Per-pair trajectories are in
`recovery_trajectories.csv`, and per-shock details in `recovery_shocks.csv`.

### B.1 Findings
1. **Partial fills are recorded, not hidden.** Q = 20k was partly unfilled in 4.5% of
   pairs and Q = 30k in 24.5%. The minimum fill, 10,220 shares, equals the visible 3-level
   bid depth minus the reserve unit.
2. **The price-move rule erases most of the depth shock at the moment of the trade.**
   - Right after the sweep, before the price-move rule, ΔL = −(Q + consume overstatement):
     −5,235, −10,487, −20,348 and −28,948 shares.
   - The sweep empties the best bid in 46.5%, 82.5%, 99% and 99% of paths.
   - p_ref then shifts in 33.5%, 61%, 71.5% and 71.5% of paths.
   - At θ_reinit = 0.85, both sides are redrawn from the invariant distribution in 29%, 55%,
     64.5% and 64.5% of paths. In those paths ΔL right after the trade is ≈ 0 or positive
     (+3,011, +1,062, +319, +319): the shock disappears.
   - Without a redraw, the gap is −4.0k, −8.1k, −17.0k and −25.6k.
   - Identical figures for Q = 20k and 30k are expected: both always empty the best bid, and
     the price-move coin comes from the same coupled trade stream.
3. **Even with θ_reinit = 0, a sell can increase visible depth.**
   - On a downward p_ref shift the 3-level window moves down one tick. Old bid2 and bid3
     become levels 1 and 2, and a fresh level-3 queue is drawn from the invariant
     distribution.
   - So mean ΔL right after the trade is positive for Q = 5k (+1,328) and Q = 10k (+1,745).
   - Much of what looks like "recovery" in L is therefore the fixed-window bookkeeping of
     the QRM, not order flow refilling the book.
4. **Depth recovers within one observation interval.** From 25 s on, the mean ΔL CIs
   include 0 for every Q and both θ_reinit settings. A few isolated horizons are
   significant (θ_reinit = 0: Q = 5k at 50 s, −3.0k; Q = 10k at 200 s, +3.1k), which fits
   multiple-comparison noise rather than a structured response. Half-life:
   - It is not estimated for most cells because the mean response is non-monotone or the
     immediate gap isn't significant.
   - Where the immediate gap is significant, the only defensible statement is an upper
     bound: recovered within the first 25 s observation.
   - No exponential curve was imposed.
5. **The cost shock is mostly a spread shock, and it also disappears within 25 s.**
   - Immediate ΔC(2,000) is +$2.6, +$3.9, +$5.3, +$5.7 at θ_reinit = 0.85 and +$4.6,
     +$8.6, +$14.9, +$18.7 at θ_reinit = 0. For reference, baseline C(2,000) is about
     $12–15.
   - It is driven by spread widening, because the downward shift sets ask1 = 0. The mean
     spread right after the trade rises from 1.33 ticks to 1.57–2.00 ticks (θ_reinit = 0.85)
     or 1.81–3.08 ticks (θ_reinit = 0).
   - By 25 s, ΔC is about 0 (largest: θ_reinit = 0, Q = 20k, +$1.03 [0.03, 2.02]).
   - Some pairs are excluded from immediate ΔC because C(2,000) was infeasible: 3 at
     Q = 20k and 12 at Q = 30k. The counts are in the CI table.
6. **The price impact is permanent: liquidity recovers, price does not.**
   - Immediate Δmid is −0.4 to −1.0 tick.
   - At 600 s it is still −0.62 tick [−1.22, −0.02] for Q = 20k and −0.73 tick
     [−1.34, −0.12] for Q = 30k (θ_reinit = 0.85), and −0.41 to −0.86 tick, all
     significant, for Q ≥ 10k at θ_reinit = 0.
   - The QRM has no mechanism that pulls p_ref back. See `figures/B5_delta_mid.png`.
7. **Some coupled paths merge.** Once the intervention and control books coincide at an
   interval boundary, they stay identical, because random draws are reseeded per interval.
   - At θ_reinit = 0.85 this happens by 600 s for 22.5%, 11%, 5.5% and 7.5% of pairs.
   - At θ_reinit = 0 it happens for at most 3.5% (`recovery_path_coalescence.csv`).
   - It contributes to ΔL → 0 but is not the main reason.

## C. Unexpected behaviour and simulator limitations

1. **Upstream hard failure when θ_reinit = 0** (1 of 2,000 pairs: θ_reinit = 0, Q = 5k,
   seed 280851881, last interval; see `recovery_failures.csv`).
   - The cause is the shift branch of the reference-price transition in
     `qrm_core.sampling.update_LOB`. A downward move sets ask1 = 0 and pushes the asks out
     one level; an upward move does the same on the bid side.
   - If the opposite side's liquidity sat only in the levels that are shifted out, that side
     becomes empty. Upstream redraws the coins and raises an error after 11 failures.
   - With θ_reinit = 0.85, most p_ref moves take the redraw branch, so the retry almost
     always succeeds. With θ_reinit = 0, only the 30% "no p_ref move" branch can rescue it,
     so failure has probability about 0.7¹¹ ≈ 2% whenever such a thin book occurs, and thin
     books are more common without redraws.
   - Not patched. The pair is excluded from paired statistics and counted in every table.
2. **θ_reinit also changes the stationary book, not just resilience.** Control paths
   without redraws have lower mean depth (37.9k–41.3k vs 40.7k–43.3k shares) and wider
   spreads (1.22–1.27 vs 1.08–1.16 ticks). So the θ_reinit = 0 run is not a pure
   "resilience off" counterfactual.
3. **`consume` quantization** distorts depletion and IS by slice size (§A.3). Any
   comparison of schedules with different slice sizes must account for it, or use
   `whole_units` / finer AES units as a sensitivity check (not changed here, as instructed).
4. **Fixed K = 3 window relative to p_ref.** L is not a fixed price band. Shifts inject a
   fresh deep queue and redraws replace the whole book, so "liquidity" in L can rise after
   a sell.
5. **No price mean reversion.** Agent-triggered p_ref moves are permanent. Price impact
   persists while depth recovers almost instantly.
6. **Initialization transient.** The initial book drawn from per-queue invariant marginals
   is not the stationary distribution of the full process. The control spread at t = 0 is
   1.33 ticks vs about 1.1 afterwards, and C(2,000) is $14.8 at t = 0 vs $12.1 at 25 s.
   This affects the first decision and may contribute to the small non-flatness of the VWAP
   profile. `initial_book.warmup_time` exists but was left at 0 to keep the default config.
7. **Hypothetical cost** C(2,000) is measured against the book's own mid. After a price
   drop it measures spread and depth cost, not the loss from the price move.

## D. Consistency checks (all passed; violations would have raised)
- Env invariants every step: valid queues in [0, Q], both sides non-empty, inventory ≥ 0,
  shares and cash equal to the sum of fills.
- Per episode:
  - sold + remaining = N;
  - decision sales + terminal sales = total;
  - proceeds equal the sum of fills, and decision + terminal proceeds equal the total;
  - requests never exceed inventory.
- Policy schedules: integer, non-decreasing, final target = N. VWAP weights are
  non-negative and sum to 1. Uniform weights reproduce TWAP exactly (unit test).
- Train and evaluation seeds are disjoint. TWAP and VWAP start from identical initial books
  for every seed.
- Experiment B:
  - pre-shock books are identical;
  - the Q = 0 intervention reproduces the control exactly at every observation;
  - no terminal sale on either path;
  - shock inventory is conserved.
- Background-trade reconstruction: every non-price-moving market event removed exactly 1
  unit at the touched queue (100%).
- `partial_unit_rule = consume` and `reserve_units = 1` are asserted in every
  configuration (`configurations.json`).
- Test suite: `tests/` passes (44 tests, including 6 new policy and reconstruction tests).

## E. What this does and does not say about forecasting
- These experiments set baselines and describe the dynamics. They do not show whether
  forecasting is useful or useless.
- What a forecaster would face in this model:
  - visible depth L decorrelates from the agent's own trades within one 25 s interval;
  - most of the immediate depth shock is removed mechanically by the price-move rule;
  - the cost effect is mostly spread widening that also vanishes within 25 s;
  - the lasting effect of selling is on price, not depth.

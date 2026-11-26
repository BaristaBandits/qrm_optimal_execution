# Sell-only QRM execution environment ("The Big Sell", CS238)

A Gymnasium environment in which an agent must sell `N` shares before `T` with market sell
orders that walk the **bid** side of a Queue-Reactive Model (QRM) limit order book. The
background market is the repository's calibrated QRM, unchanged. This milestone has no RL,
no forecaster, and no MPC.

## Quick start

```bash
ml python/3.12.1                       # Sherlock; any Python >= 3.10 elsewhere
source ~/cs238/venvs/qrm/bin/activate  # see "Setup" for how it was built
cd qrm_optimal_execution
python scripts/sell_env_minimal.py     # reset/step example (TWAP-like schedule)
python scripts/sell_env_demo.py        # figures -> outputs/episode.png, outputs/counterfactual.png
python -m pytest -q tests              # 32 validation tests
python scripts/repo_smoke_test.py      # the ORIGINAL simulator / buy env, unmodified
```

```python
import numpy as np
from qrm_sell import SellOnlyQRMEnv, execution_cost

env = SellOnlyQRMEnv(regime="shallow", overrides={"execution": {"initial_inventory": 30000}})
obs, info = env.reset(seed=0)
while True:
    obs, reward, terminated, truncated, info = env.step(np.array([1500.0]))   # shares
    print(info["time"], info["executed"], info["fills"], info["unfilled"], obs["best_bid"])
    if terminated:
        break
print(env.cash, info["unliquidated_inventory"])
env.snapshot_frame()                    # timestamped pre-trade / post-trade / post-market books
env.event_log()                         # every LOB event, background and agent
execution_cost(env.book(), 20000)       # C_t(q_ref), pure
```

On Sherlock, run anything beyond a quick check inside a job, e.g.
`srun -p dev -t 00:20:00 -c 2 --mem 4G python scripts/sell_env_demo.py`.

## Files

| Path | What |
|---|---|
| `src/qrm_sell/env.py` | `SellOnlyQRMEnv` (Gymnasium, registered as `QRMSell-v0`) |
| `src/qrm_sell/book.py` | pure book snapshot, bid sweep, liquidity metrics |
| `src/qrm_sell/config.py` | YAML loading, regime scaling, invariant-distribution recompute |
| `src/qrm_sell/configs/default.yaml` | all knobs, documented inline |
| `src/qrm_sell/configs/regimes.yaml` | named regimes (deep, shallow, fast/slow replenish, ...) |
| `tests/test_sell_env.py` | validation tests |
| `scripts/sell_env_minimal.py`, `scripts/sell_env_demo.py` | example and figures |
| `scripts/repo_smoke_test.py` | runs the original code before any change |
| `requirements-lock-sellenv.txt` | `pip freeze` of the environment used |

**No original repository file was modified.** Everything above is new. The wrapper imports
`qrm_core.engine.simulate_QRM_jit`, `qrm_core.sampling.update_LOB` and
`sample_stationary_lob` and calls them as they are.

## How the original repository works

* **State.** There are `K = 3` queues per side, at fixed offsets `p_ref ∓ (i − ½)·tick` around a
  reference price `p_ref`. Queue sizes are integers (int8) in AES units, capped at `Q = 50`.
  `aes = [836, 1068, 1069]` gives the shares per unit at each depth.
* **Events** (`sampling.choose_next_event`). Huang–Lehalle–Rosenbaum (2015) Model I. Each
  `(side, depth, type∈{limit, cancel, market})` has an intensity `λ(depth, q_depth)` read from
  `calibration_data/intensity_table.npy`. All 18 exponential clocks are drawn at each step and
  the earliest one wins. Events that would push a queue above Q, or empty a whole side, are
  rejected and redrawn. Note that time still advances on a rejection.
* **Price moves** (`engine.simulate_QRM_jit` → `sampling.update_LOB`). When an event changes
  the best bid or best ask index, the mid moves. With probability `theta`, `p_ref` then shifts
  one tick in that direction:
  * With probability `1 − theta_reinit`, the queues shift: one level drops out, the others move
    by one index (rescaled by the AES ratio), and the newly exposed level K is drawn from the
    invariant distribution.
  * With probability `theta_reinit`, the whole book is redrawn from the invariant distribution.

  The one exception: a limit order that fills an empty level-1 while the opposite best is
  still at level 1 never moves `p_ref`.
* **Invariant distribution** (`invariant_distribution.py`). This is the stationary law of each
  queue, built from `ρ(q) = λ_L(q) / (λ_C(q+1) + λ_M(q+1))`. I checked that recomputing it from
  the table with this formula reproduces the shipped `.npy`.
* **Original trading env** (`qrm_rl/market_environment.py`). It is buy-only. The agent walks
  the ask side at trader times `0, 25, …, 600`. If the best ask is emptied, `update_LOB(+1)` is
  called. The background market is then simulated to the next trader time from the modified
  book.

## Design of the sell-only environment

### Timing (one decision step)

1. **Observe.** `B_t` is the book after the last background event at or before `t_k = k·Δt`.
2. **Sell.** `q_k` is swept against the bids at time `t_k`.
3. **Price-move rule.** If the sweep emptied the best bid, the mid has moved down. The model
   then applies `update_LOB(mid_move = −1)` at once, exactly as it would for a background market
   sell that emptied the best bid. The result is `B'_t`.
4. **Background.** `simulate_QRM_jit` starts from `B'_t` at `t_k` and produces only events
   with time in `(t_k, t_{k+1}]`. Since the clocks are memoryless, restarting the event race
   at the trade is exact, so the trade always comes before every background event of the
   interval. The book is never reset from an independent snapshot. The result is `B_{t+1}`.
5. **Deadline.** Decisions happen at `0, Δt, …, T − Δt`. After the last interval, at `t = T`,
   the `terminal_rule` applies (see below).

The episode ends when the inventory hits 0 (unless `stop_when_liquidated: false`) or at `T`.
The deadline counts as `terminated`, since time is part of the state. `truncated` is always
False.

### Execution rules

These rules live in `book.sweep_bid`, a pure function.

* **Order.** Only market sells. Fills go best bid first, then deeper levels, and never beyond
  the K modeled levels. Every fill is recorded with its depth, price, shares, and units
  removed.
* **Units.** Inventory, actions, fills, and depth metrics are all in **shares**. Book queues
  are in AES units, and one unit at depth i equals `aes[i]` shares. Proceeds are
  `Σ shares × price`, with prices snapped to the tick grid.
* **Partial units.** QRM queues are integers, so a partly used unit cannot stay in the book.
  * `consume` (the default) removes the touched unit. This never sells shares that do not
    exist and never leaves phantom liquidity. The cost is that depletion is overstated by
    less than one unit per touched level.
  * `whole_units` sells whole units only and reports the remainder as unfilled with reason
    `unit_rounding`.
* **Reserve unit.** The deepest `reserve_units = 1` bid unit is never consumed. The QRM cannot
  represent a one-sided book: `choose_next_event` rejects such events, and the original env
  uses the same `total − 1` rule on the ask side.
* **Unfilled quantity.** Any part of an order that the visible book cannot fill is reported in
  `info["unfilled"]` with `unfilled_reason = "book_depth"`. It stays in inventory. **Nothing is
  refilled to complete an order.**
* **Deadline.** With `terminal_rule: market_sell`, the leftover inventory is swept into `B_T`
  under the same rules. Whatever still cannot be sold is reported as
  `info["unliquidated_inventory"]` and earns no proceeds. With `none`, all leftovers are
  reported unliquidated. Unlike the original test mode, no infinite liquidity is ever assumed
  at a price beyond depth K.
* **Reward.** Cash proceeds of the step, including any forced sale. Unliquidated shares are
  worth 0. Shaping such as implementation shortfall or penalties is left for the RL milestone.

### Observation and action

* **Observation.** A `Dict` of float64 boxes:
  * `time`, `time_remaining`, `inventory`, `cash`
  * `p_ref`, `best_bid`, `best_ask`, `mid`, `spread`
  * `bid_prices[K]`, `ask_prices[K]`, `bid_queues[K]`, `ask_queues[K]` (queues in AES units)
  * `bid_depth_shares[K]`, `cum_bid_depth[K]`, `best_bid_depth`, `total_bid_depth` (shares)
* **Action.**
  * `action_mode: shares` (the default) is a continuous `Box([0, N])`, read as the number of
    shares to sell. It is floored to whole shares and clipped to the remaining inventory.
  * `fraction_grid` is `Discrete(len(action_grid))`, read as a fraction of the remaining
    inventory.
* **`info`.**
  * Order and fills: `requested`, `executed`, `unfilled`, `unfilled_reason`, `fills`,
    `proceeds`, `vwap`.
  * Price move after the trade: `best_bid_depleted`, `p_ref_moved`, `redrawn`.
  * Deadline: `forced_liquidation`, `unliquidated_inventory`.
  * Books: `pre_trade`, `post_sweep`, `post_trade`, `post_market`, all `BookSnapshot`s.
  * Activity: `background` holds event counts by side and type, plus p_ref changes and
    redraws.

### Liquidity measurements

These live in `qrm_sell.book`. They are pure functions that work on immutable snapshots, so
they never touch the simulator or its RNG.

* `best_bid_depth(book)` gives **L_best(t)**, the shares at the best non-empty bid.
* `cumulative_bid_depth(book)` gives **L_depth(t)**, the shares across the K bid levels.
* `execution_cost(book, q_ref)` gives **C_t(q_ref) = q_ref·mid − proceeds**. It uses exactly the
  environment's execution rules. If `q_ref` is not fully executable, it returns
  `feasible = False` with `cost` and `proceeds` set to NaN, plus `max_executable`.
* `env.snapshot_frame()` returns one row per decision and phase (`pre_trade`, `post_trade`,
  `post_market`). Each row has a timestamp, the full book, L_best, L_depth, and C_t for
  `reference_quantities`. `env.event_log()` gives the event-level path. These are the
  liquidity trajectories for later forecasting.

### Randomness and counterfactuals

Every random draw comes from numba's RNG, and nothing uses NumPy's global RNG. Before each
block of draws the RNG is reseeded from `SeedSequence([episode_seed, stream, k])`. There is one
stream each for the initial book, warm-up, the trade's price-move rule, the background
interval k, and the terminal sale.

* **Reproducibility.** The same `reset(seed)` and actions give identical event logs.
* **Coupling.** The background random numbers of interval k do not depend on what the agent
  did. A rollout with a trade and one without it, from the same seed and initial book, share
  their random numbers (common random numbers). They differ only through the state-dependent
  dynamics the trade sets off.
* **Exactness of the null case.** A zero-size "intervention" reproduces the baseline exactly
  (tested). Use `options={"initial_queues": [...]}` to fix the initial book, and
  `stop_when_liquidated: false` so both arms run to T.

## Regimes: how each knob changes the transition model

| Knob | What it does to the model | Stationary book |
|---|---|---|
| `regime.intensity_scale` c | multiplies all λ: a pure time change, so replenishment and depletion are c× faster | unchanged |
| `regime.limit_scale` (also `cancel_scale`, `market_scale`) | multiplies λ_L (λ_C, λ_M) on `scale_sides`; ρ changes and the invariant distribution is **recomputed** | deeper or shallower |
| `market.theta` | P(p_ref moves \| mid move) | price dynamics |
| `market.theta_reinit` | P(full redraw \| p_ref move): instant "resilience" through price moves | – |
| `initial_book.depth_scale`, `queues`, `warmup_time` | initial condition only; the book relaxes to stationarity | unchanged |

Named regimes in `regimes.yaml`:

| Regime | Change | Effect |
|---|---|---|
| `deep` | limit ×1.08 | mean bid depth ≈ 56k shares vs 40k; P(empty bid1) 0.10 vs 0.18 |
| `shallow` | limit ×0.8 | ≈ 19k shares; P(empty bid1) 0.38; stronger mechanical impact |
| `fast_replenish` / `slow_replenish` | c = 2 / 0.5 | same stationary book, different speed |
| `persistent_impact` | theta_reinit = 0 | no full redraws |
| `deep_start` / `shallow_start` | initial depth ×1.5 / ×0.5 | initial condition only |

Depth regimes scale both sides. Scaling bids alone would add a systematic downward price drift.
Above limit ×1.1 the Q = 50 cap starts to bind, and `build_market_model` warns.

### What the model already does for impact and resilience

I did not add a separate exponential-impact process. The QRM already produces impact on its
own:

* **Mechanical impact.** A sell removes queue volume. That changes the queue-dependent
  intensities, which changes future order flow.
* **Price impact.** Emptying the best bid moves the mid and, with probability θ, `p_ref`.
  **In Model I `p_ref` has no mean reversion**, so price impact is persistent in mean. In the
  demo, a 15,000-share sell at t=0 lowers the mean mid by about 0.5–0.8 cents, and the gap is
  still there at T=600 s (200 coupled pairs).
* **Depth resilience** comes from three sources:
  * the λ_L(q) refill of depleted queues;
  * the newly exposed level K, drawn from the invariant distribution when `p_ref` shifts, which
    can make B'_t immediately deeper;
  * full redraws with probability θ·θ_reinit ≈ 0.6 per best-bid depletion under the repo
    defaults.

  In the demo, the depth gap between the two arms closes within about 10–20 s in both the
  default and the persistent-impact regime.

**Limitation (left for the next milestone).** Refill speed and stationary depth cannot be set
fully independently. `intensity_scale` changes speed at a fixed stationary book, but it also
speeds up depletion and price moves. A knob that controls only how fast a *depleted* queue
recovers would mean reshaping the low-q part of λ_L(q) and then recalibrating or validating the
invariant distribution. A mean-reverting `p_ref` (decaying price impact) would require changing
the model itself.

## Setup on Sherlock (issues encountered)

* The README clone URL `github.com/espanato/...` redirects; the repo now lives at
  `TomasEspana/qrm_optimal_execution`.
* The OS is CentOS 7 with glibc 2.17. A plain `pip install` tried to build pandas and numpy
  from source and failed. I installed with `pip install --only-binary :all:` instead.
* Environment:
  * venv at `~/cs238/venvs/qrm` with `ml python/3.12.1`, pip cache in `$SCRATCH`, built inside
    a `dev` job;
  * versions: numpy 2.1.2 (pinned by the repo), numba 0.67.0, gymnasium 1.1.1 (pinned),
    pandas 2.3.2;
  * full list in `requirements-lock-sellenv.txt`.
* **I did not install the RL and notebook stack** (torch, stable-baselines3, wandb, shap,
  jupyterlab, plotly). It is not needed for this milestone and is several GB. As a result,
  `notebooks/main.ipynb` cell 0 cannot be run as is, since it imports torch, SB3 and plotly.
  `scripts/repo_smoke_test.py` reproduces notebook Section I instead. Its first event matches
  the README example exactly (an ask cancel at t = 0.006905). It also runs one original buy-env
  TWAP episode.
* `requirements.txt` does not list `pyyaml`, but `qrm_rl/configs/config.py` imports it.

## Things I noticed in the original code (unchanged, avoided in the wrapper)

* **Buffers are not bounds-checked.** `simulate_QRM_jit` writes into pre-allocated arrays
  (`max_events_per_second = 20`, 12 in the notebook) and numba does not bounds-check them. A
  faster regime could overflow silently. The wrapper sizes the buffer from the maximum total
  intensity using a Poisson mean + 12 sd bound, and raises an error if it is ever reached.
* **Test-mode liquidation invents liquidity.** The buy env's test-mode final liquidation
  assumes infinite liquidity at `p_ref + tick·(K + ½)`. The sell env never does this.
* **Inventory units are mixed.** The buy env counts inventory in queue units across levels with
  different AES, and logs the trade size in an int8 `depth` column, which overflows above 127.
  It also flags "trade-through" with `avail <= q` rather than "best queue emptied". The sell env
  uses shares and checks whether the best bid index changed.
* **RNG is process-global.** numba's RNG is shared by the whole process. The wrapper reseeds
  before every block of draws, so several environments can be interleaved in one process, but
  they must not run concurrently in threads.

## Validation status

`python -m pytest -q tests` gives **32 passed** (about 12 s on a `dev` node). The expected
warnings are Gymnasium's notes about the unbounded observation box and the non-normalized
action box, plus the Q-cap warning from a deliberately extreme regime check. The tests cover:

* **Execution:**
  * zero sell changes nothing;
  * a small order fills at the best bid;
  * a large order sweeps levels in price priority;
  * insufficient depth is reported, not invented;
  * the `whole_units` rule works;
  * unfilled shares stay in inventory;
  * sold = N − remaining, and proceeds = Σ q·p (6 random-action episodes);
  * no negative queues or inventory;
  * both terminal rules.
* **Dynamics:**
  * the background evolves B'_t, and the first background event changes exactly one unit of
    B'_t;
  * seeds are reproducible;
  * the book replenishes after a full sweep (with θ_reinit = 0, and with θ = 0 so that only
    limit orders can refill);
  * the initial depth changes the immediate cost;
  * the price-move rule after the agent empties the best bid (θ = 0 and θ = 1 cases checked
    against `update_LOB`'s shift);
  * every logged book change is explained by its event or a price move (3 regimes);
  * no refill happens without limit orders;
  * the regime knobs and K = 2 work.
* **Forecasting readiness:**
  * measurements alter neither the book nor the RNG (full trajectories compared);
  * there are 3 timestamped snapshots per decision, and each post-market snapshot equals the
    next pre-trade snapshot;
  * a coupled counterfactual's zero intervention is identical to the baseline, while the real
    intervention differs;
  * Gymnasium `check_env` passes.

Known limitations:
* K ≤ 3 with the shipped calibration, and K ≥ 2 is required by `update_LOB`.
* A sweep that empties several levels still moves `p_ref` by only one tick, the same as the
  engine does for any event.
* The `consume` rule can remove up to one extra partial unit per level touched.

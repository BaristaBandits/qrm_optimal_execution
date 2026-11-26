"""Validation tests for the sell-only QRM environment (run: pytest -q tests)."""
import math

import numpy as np
import pandas as pd
import pytest

from qrm_sell import (BookSnapshot, SellOnlyQRMEnv, best_bid_depth, build_market_model,
                      cumulative_bid_depth, execution_cost, load_config, sweep_bid)
from qrm_sell.book import mid_from_state
from qrm_sell.config import REPO_ROOT, invariant_from_rates

AES = np.array([836.0, 1068.0, 1069.0])
TICK = 0.01


def mkbook(bid, ask=(5, 10, 15), p_ref=100.005):
    return BookSnapshot(0.0, p_ref, np.r_[bid, ask], TICK, AES)


def make_env(T=100.0, dt=10.0, N=20000, regime=None, **over):
    """regime: named block from regimes.yaml (str) or a dict merged into the `regime:` section."""
    ov = {"execution": {"time_horizon": T, "decision_interval": dt, "initial_inventory": N}}
    if isinstance(regime, dict):
        over = {**over, "regime": regime}
        regime = None
    for sect, d in over.items():
        ov.setdefault(sect, {}).update(d)
    return SellOnlyQRMEnv(regime=regime, overrides=ov)


def rollout(env, seed, actions, measure=False, **reset_kw):
    env.reset(seed=seed, **reset_kw)
    infos, k, done = [], 0, False
    while not done:
        a = actions[k] if k < len(actions) else 0.0
        if measure:   # exercise every read-only helper
            b = env.book()
            best_bid_depth(b); cumulative_bid_depth(b); execution_cost(b, 50_000)
            env.liquidity(); env.render_mode = "ansi"; env.render(); env.snapshot_frame()
        _, _, done, _, info = env.step(np.array([a]))
        infos.append(info)
        k += 1
    return infos


# =======================================================================================
# Execution correctness
# =======================================================================================

def test_zero_sell_changes_nothing():
    env = make_env()
    env.reset(seed=1)
    before = env.book()
    _, r, _, _, info = env.step(np.array([0.0]))
    assert info["executed"] == 0 and info["fills"] == [] and r == 0.0
    assert env.inventory == env.N and env.cash == 0.0
    assert np.array_equal(info["post_trade"].queues, before.queues)
    assert info["post_trade"].p_ref == before.p_ref


def test_small_sell_executes_at_best_bid():
    b = mkbook([4, 6, 8])
    res = sweep_bid(b, 1000)                    # < 4 * 836 shares at the best bid
    assert res.filled == 1000 and res.unfilled == 0
    assert len(res.fills) == 1 and res.fills[0].depth == 1
    assert res.fills[0].price == pytest.approx(100.00)
    assert res.proceeds == pytest.approx(1000 * 100.00)
    assert res.new_bid_units.tolist() == [2, 6, 8]   # ceil(1000/836) = 2 units consumed
    # with the best bid at depth 2 (depth 1 empty)
    res2 = sweep_bid(mkbook([0, 6, 8]), 500)
    assert [f.depth for f in res2.fills] == [2] and res2.fills[0].price == pytest.approx(99.99)


def test_large_sell_sweeps_levels_in_price_priority():
    b = mkbook([2, 3, 4])
    qty = 2 * 836 + 3 * 1068 + 100
    res = sweep_bid(b, qty)
    assert [f.depth for f in res.fills] == [1, 2, 3]
    assert [f.price for f in res.fills] == pytest.approx([100.00, 99.99, 99.98])
    assert [f.shares for f in res.fills] == pytest.approx([1672, 3204, 100])
    assert res.new_bid_units.tolist() == [0, 0, 3]
    assert res.proceeds == pytest.approx(1672 * 100 + 3204 * 99.99 + 100 * 99.98)
    assert res.vwap < 100.00


def test_insufficient_depth_is_reported_not_invented():
    b = mkbook([1, 1, 1])
    total = 836 + 1068 + 1069
    res = sweep_bid(b, 10 * total, reserve_units=1)
    assert res.filled == pytest.approx(836 + 1068)          # last unit is reserved
    assert res.unfilled == pytest.approx(10 * total - 836 - 1068)
    assert res.unfilled_reason == "book_depth"
    assert res.new_bid_units.tolist() == [0, 0, 1]
    c = execution_cost(b, 10 * total)
    assert c["feasible"] is False and math.isnan(c["cost"]) and math.isnan(c["proceeds"])
    assert c["max_executable"] == pytest.approx(836 + 1068)


def test_whole_units_rule():
    res = sweep_bid(mkbook([3, 3, 3]), 1000, partial_unit_rule="whole_units")
    assert res.filled == 836 and res.unfilled == pytest.approx(164)
    assert res.unfilled_reason == "unit_rounding" and res.new_bid_units.tolist() == [2, 3, 3]


def test_env_unfilled_stays_in_inventory():
    env = make_env(N=200_000)
    env.reset(seed=3, options={"initial_queues": [1, 2, 3, 5, 5, 5]})
    _, _, _, _, info = env.step(np.array([200_000.0]))
    depth = 836 + 2 * 1068 + 2 * 1069                       # all but the reserved unit
    assert info["executed"] == pytest.approx(depth)
    assert info["unfilled"] == pytest.approx(200_000 - depth) and info["unfilled_reason"] == "book_depth"
    assert env.inventory == pytest.approx(200_000 - depth)


@pytest.mark.parametrize("seed", range(6))
def test_accounting_identities_random_actions(seed):
    rng = np.random.default_rng(seed)
    env = make_env(T=200, dt=10, N=60_000)
    acts = rng.choice([0, 500, 3000, 15_000, 60_000], size=40)
    infos = rollout(env, seed, acts)
    fills = [f for *_, f in env.all_fills]
    sold = sum(f.shares for f in fills)
    assert sold == pytest.approx(env.initial_inventory - env.inventory)
    assert env.cash == pytest.approx(sum(f.shares * f.price for f in fills))
    assert sum(i["executed"] + (i["forced_liquidation"] or {}).get("executed", 0) for i in infos) \
        == pytest.approx(sold)
    for i in infos:
        assert i["inventory"] >= 0
        for b in (i["pre_trade"], i["post_trade"], i["post_market"]):
            assert b.queues.min() >= 0 and b.bid_units.sum() > 0 and b.ask_units.sum() > 0
    ev = env.event_log()
    assert ev.filter(like="q_").to_numpy().min() >= 0


def test_terminal_rule_none_reports_unliquidated():
    env = make_env(T=30, dt=10, N=5000, execution={"terminal_rule": "none"})
    infos = rollout(env, 0, [0, 0, 0])
    assert infos[-1]["forced_liquidation"] is None
    assert infos[-1]["unliquidated_inventory"] == 5000 and env.cash == 0
    env2 = make_env(T=30, dt=10, N=5000)
    infos2 = rollout(env2, 0, [0, 0, 0])
    fl = infos2[-1]["forced_liquidation"]
    assert fl["executed"] + infos2[-1]["unliquidated_inventory"] == pytest.approx(5000)


def test_fraction_grid_actions():
    env = make_env(N=10_000, execution={"action_mode": "fraction_grid", "action_grid": [0, 0.5, 1]})
    env.reset(seed=0, options={"initial_queues": [20, 20, 20, 5, 5, 5]})
    _, _, _, _, info = env.step(1)
    assert info["requested"] == 5000 and info["executed"] == 5000


# =======================================================================================
# Market dynamics
# =======================================================================================

def test_background_events_evolve_modified_book():
    env = make_env(T=50, dt=25)
    env.reset(seed=11, options={"initial_queues": [6, 10, 12, 6, 10, 12]})
    _, _, _, _, info = env.step(np.array([3000.0]))
    assert info["background"]["n_events"] > 0
    assert not np.array_equal(info["post_trade"].queues, info["post_market"].queues)
    ev = env.event_log()
    i_agent = ev.index[ev.event == "agent_sell"][0]
    agent_row, nxt = ev.loc[i_agent], ev.loc[i_agent + 1]
    q = [c for c in ev.columns if c.startswith("q_")]
    # the first background event starts from B'_t: exactly one unit changes (or a price move)
    assert np.array_equal(agent_row[q].to_numpy(dtype=int), info["post_trade"].queues)
    if nxt.p_ref == agent_row.p_ref and not nxt.redrawn:
        assert np.abs(nxt[q].to_numpy(dtype=int) - agent_row[q].to_numpy(dtype=int)).sum() == 1
    assert nxt.time > agent_row.time


def test_same_seed_reproducible_and_different_seed_differs():
    acts = [2000, 0, 5000, 1000]
    e1, e2 = make_env(), make_env()
    rollout(e1, 123, acts)
    rollout(e2, 123, acts)
    pd.testing.assert_frame_equal(e1.event_log(), e2.event_log())
    assert e1.cash == e2.cash
    e3 = make_env()
    rollout(e3, 124, acts)
    assert not e1.event_log().equals(e3.event_log())


def test_reset_without_seed_continues_deterministically():
    a, b = make_env(T=20), make_env(T=20)
    for env in (a, b):
        rollout(env, 5, [])
    logs = []
    for env in (a, b):
        env.reset()
        while not env.done:
            env.step(np.array([0.0]))
        logs.append(env.event_log())
    pd.testing.assert_frame_equal(*logs)


@pytest.mark.parametrize("market", [{"theta_reinit": 0.0},                 # no redraws
                                    {"theta": 0.0}])                       # no price moves at all
def test_market_replenishes_depleted_liquidity(market):
    """Sweep the bid side to its reserve unit, then watch it refill.
    Note: with theta > 0 the sweep moves p_ref and update_LOB exposes a fresh level K drawn from
    the invariant distribution (immediately visible in post_trade); with theta = 0 recovery can
    only come from limit-order arrivals."""
    env = make_env(T=300, dt=30, N=60_000, market=market)
    swept, end = [], []
    for s in range(30):
        infos = rollout(env, s, [60_000], options={"initial_queues": [6, 14, 19, 6, 14, 19]})
        assert infos[0]["unfilled"] > 0                       # swept down to the reserve
        swept.append(cumulative_bid_depth(infos[0]["post_sweep"]))
        end.append(cumulative_bid_depth(infos[-1]["post_market"]))
        if market.get("theta") == 0.0:
            assert infos[0]["p_ref_moved"] == 0
            assert cumulative_bid_depth(infos[0]["post_trade"]) == swept[-1]
    assert np.mean(swept) <= 1069
    assert np.mean(end) > 10 * np.mean(swept)   # liquidity has come back


def test_initial_depth_changes_immediate_impact():
    q = 12_000   # executable in both books (shallow: 14,495 shares above the reserve unit)
    deep = execution_cost(mkbook([12, 20, 25]), q)
    shallow = execution_cost(mkbook([2, 5, 8]), q)
    assert deep["feasible"] and shallow["feasible"]
    assert shallow["cost"] > deep["cost"] and shallow["levels_touched"] > deep["levels_touched"]
    # same thing through the environment and its depth regimes
    costs = {}
    for regime in ("deep_start", "shallow_start"):
        env = make_env(T=10, dt=10, N=q, regime=regime)
        vals = []
        for s in range(20):
            info = rollout(env, s, [q])[0]
            vals.append(q * info["pre_trade"].mid - info["proceeds"] if info["unfilled"] == 0 else np.nan)
        costs[regime] = np.nanmean(vals)
    assert costs["shallow_start"] > costs["deep_start"]


def test_depleting_best_bid_applies_qrm_price_move_rule():
    q0 = [2, 5, 7, 3, 6, 9]
    # theta = 0: the reference price never moves, best bid simply moves to depth 2
    env = make_env(market={"theta": 0.0})
    env.reset(seed=0, options={"initial_queues": q0})
    _, _, _, _, info = env.step(np.array([2 * 836.0]))
    assert info["best_bid_depleted"] and info["p_ref_moved"] == 0.0
    assert info["post_trade"].bid_units.tolist() == [0, 5, 7]
    assert info["post_trade"].best_bid == pytest.approx(99.99)
    # theta = 1, theta_reinit = 0: p_ref drops one tick and queues shift (qrm_core.update_LOB)
    env = make_env(market={"theta": 1.0, "theta_reinit": 0.0})
    env.reset(seed=0, options={"initial_queues": q0})
    _, _, _, _, info = env.step(np.array([2 * 836.0]))
    pt = info["post_trade"]
    assert info["p_ref_moved"] == pytest.approx(-TICK) and pt.p_ref == pytest.approx(99.995)
    assert pt.bid_units[0] == round(5 * 1068 / 836) and pt.bid_units[1] == 7
    assert pt.ask_units[0] == 0 and pt.ask_units[1] == round(3 * 836 / 1068)
    assert pt.best_bid == pytest.approx(99.99)   # same price level as before the shift


@pytest.mark.parametrize("regime", ["repo_default", "shallow", "fast_replenish"])
def test_event_log_consistency_and_no_silent_liquidity(regime):
    """Every change of the book is explained by a logged event:
    background +/-1 unit at the event's (side, depth), a p_ref move/redraw, or an agent sell."""
    env = make_env(T=300, dt=15, N=80_000, regime=regime)
    rng = np.random.default_rng(0)
    for s in range(3):
        rollout(env, s, rng.choice([0, 2000, 8000, 40_000], size=20))
        ev = env.event_log()
        K = env.model.K
        Q = ev[[f"q_bid{i+1}" for i in range(K)] + [f"q_ask{i+1}" for i in range(K)]].to_numpy()
        for j in range(1, len(ev)):
            row, prev = ev.iloc[j], ev.iloc[j - 1]
            # p_ref on the half-tick grid, mid matches queue state, bid < ask
            assert round((row.p_ref - 0.005) / TICK, 6) == pytest.approx(round((row.p_ref - 0.005) / TICK))
            assert row.p_mid == pytest.approx(round(2 * mid_from_state(row.p_ref, Q[j], K, TICK) / TICK) * TICK / 2)
            d = Q[j] - Q[j - 1]
            if row.p_ref != prev.p_ref or row.redrawn:
                continue
            if row.event == "agent_sell":
                assert d[K:].sum() == 0 and np.all(d[:K] <= 0) and d[:K].sum() < 0
                continue
            pos = (row.depth - 1) + (0 if row.side == "bid" else K)
            expected = np.zeros(2 * K, int)
            expected[pos] = 1 if row.event == "limit" else -1
            assert np.array_equal(d, expected), (j, row.to_dict())


def test_no_refill_without_limit_orders():
    """With bid limit arrivals switched off and no price moves, bid depth can only decrease."""
    env = make_env(T=20, dt=5, N=20_000, market={"theta": 0.0},
                   regime={"limit_scale": 0.0, "scale_sides": ["bid"]})
    infos = rollout(env, 0, [5000, 0, 3000, 0], options={"initial_queues": [10, 20, 30, 6, 12, 18]})
    depth = [cumulative_bid_depth(i["pre_trade"]) for i in infos] + [cumulative_bid_depth(infos[-1]["post_market"])]
    assert all(b <= a for a, b in zip(depth, depth[1:]))
    assert sum(i["background"]["bid_limit"] for i in infos) == 0
    ev = env.event_log()
    bid_units = ev[["q_bid1", "q_bid2", "q_bid3"]].sum(axis=1).to_numpy()
    assert np.all(np.diff(bid_units) <= 0)


def test_regime_controls():
    base = build_market_model(load_config())
    file_inv = np.load(REPO_ROOT / "calibration_data/invariant_distribution.npy")
    assert np.allclose(invariant_from_rates(base.rates[0]), file_inv)   # same formula as repo
    q = np.arange(base.Q + 1)
    mean = lambda m: float((m.inv_bid @ q) @ m.aes)
    deep, shallow = build_market_model(load_config(regime="deep")), build_market_model(load_config(regime="shallow"))
    assert mean(deep) > mean(base) > mean(shallow)
    fast = build_market_model(load_config(regime="fast_replenish"))
    assert np.allclose(fast.inv_bid, base.inv_bid) and np.allclose(fast.rates, 2 * base.rates)
    # K is configurable (K=2 drops the third level of the calibration)
    env = make_env(market={"K": 2})
    obs, _ = env.reset(seed=0)
    assert obs["bid_queues"].shape == (2,)
    rollout(env, 0, [1000, 1000])
    with pytest.raises(ValueError):
        build_market_model(load_config(overrides={"market": {"K": 4}}))


def test_fast_replenishment_has_more_events():
    n = {}
    for regime in ("slow_replenish", "fast_replenish"):
        env = make_env(T=100, dt=100, regime=regime)
        n[regime] = rollout(env, 0, [0])[0]["background"]["n_events"]
    assert n["fast_replenish"] > 2.5 * n["slow_replenish"]


# =======================================================================================
# Forecasting readiness
# =======================================================================================

def test_liquidity_measurements_do_not_alter_book_or_rng():
    b = mkbook([3, 4, 5])
    q_before = b.queues.copy()
    best_bid_depth(b); cumulative_bid_depth(b); execution_cost(b, 4000); execution_cost(b, 1e9)
    assert np.array_equal(b.queues, q_before)
    assert best_bid_depth(b) == 3 * 836 and cumulative_bid_depth(b) == 3 * 836 + 4 * 1068 + 5 * 1069
    with pytest.raises(ValueError):
        b.queues[0] = 99          # snapshots are read-only
    acts = [3000, 0, 8000, 0, 0, 2000]
    e1, e2 = make_env(), make_env()
    rollout(e1, 77, acts, measure=False)
    rollout(e2, 77, acts, measure=True)
    pd.testing.assert_frame_equal(e1.event_log(), e2.event_log())


def test_timestamped_snapshots_each_decision():
    env = make_env(T=100, dt=20)
    rollout(env, 2, [1000] * 5)
    df = env.snapshot_frame()
    assert len(df) == 3 * len(env.history) == 15
    for k, h in enumerate(env.history):
        assert h["pre_trade"].time == h["post_trade"].time == pytest.approx(20 * k)
        assert h["post_market"].time == pytest.approx(20 * (k + 1))
    for col in ("L_best", "L_depth", "C_5000", "C_5000_feasible", "time", "phase", "q_bid1"):
        assert col in df.columns
    # post_market of step k is the pre_trade state of step k+1
    for a, b in zip(env.history, env.history[1:]):
        assert np.array_equal(a["post_market"].queues, b["pre_trade"].queues)


def test_counterfactual_rollouts_are_coupled():
    T, dt = 300.0, 30.0
    env = make_env(T=T, dt=dt, N=30_000, regime="persistent_impact",
                   execution={"stop_when_liquidated": False})        # both arms run to T
    q0 = [6, 14, 19, 6, 14, 19]
    zero = [0.0] * 10
    base = rollout(env, 2024, zero, options={"initial_queues": q0}); log_base = env.event_log()
    again = rollout(env, 2024, zero, options={"initial_queues": q0}); log_again = env.event_log()
    pd.testing.assert_frame_equal(log_base, log_again)             # no hidden RNG drift
    # a zero-size "intervention" is a no-op: identical trajectory
    rollout(env, 2024, [0.0] + zero, options={"initial_queues": q0})
    pd.testing.assert_frame_equal(env.event_log(), log_base)
    # the real intervention: same initial state, same random streams, different action
    sold = rollout(env, 2024, [30_000.0] + zero[1:], options={"initial_queues": q0})
    assert np.array_equal(sold[0]["pre_trade"].queues, base[0]["pre_trade"].queues)
    assert sold[0]["executed"] > 0
    d_sold = np.array([cumulative_bid_depth(i["post_market"]) for i in sold])
    d_base = np.array([cumulative_bid_depth(i["post_market"]) for i in base])
    assert len(sold) == len(base) == env.n_decisions
    assert not np.array_equal(d_sold, d_base)
    assert d_sold[0] < d_base[0]          # immediately after the trade, less bid liquidity
    # identical random streams: same episode seed, and the first background event after the
    # trade fires at the same time in both arms (same exponential draws, state-dependent rates
    # only change which clock wins once the books differ)
    assert sold[0]["episode_seed"] == base[0]["episode_seed"]


def test_episode_can_continue_after_liquidation():
    env = make_env(T=100, dt=10, N=3000, execution={"stop_when_liquidated": False})
    infos = rollout(env, 0, [3000])
    assert infos[0]["inventory"] == 0 and len(infos) == env.n_decisions
    assert infos[-1]["post_market"].time == pytest.approx(100)
    env2 = make_env(T=100, dt=10, N=3000)
    assert len(rollout(env2, 0, [3000])) == 1


def test_gymnasium_api():
    import gymnasium as gym
    from gymnasium.utils.env_checker import check_env
    env = make_env(T=50, dt=10)
    check_env(env, skip_render_check=True)
    env2 = gym.make("QRMSell-v0", overrides={"execution": {"time_horizon": 20.0, "decision_interval": 10.0}})
    obs, info = env2.reset(seed=0)
    assert env2.observation_space.contains(obs)
    obs, r, term, trunc, info = env2.step(np.array([1000.0]))
    assert env2.observation_space.contains(obs)

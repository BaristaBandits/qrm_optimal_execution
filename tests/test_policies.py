import numpy as np
import pytest

from qrm_sell import SellOnlyQRMEnv
from qrm_sell.analysis import background_trades
from qrm_sell.policies import twap_policy, twap_targets, vwap_policy, vwap_targets, vwap_weights


@pytest.mark.parametrize("N", [0, 1, 23, 24, 10000, 20000, 50001])
def test_twap_targets(N):
    t = twap_targets(N, 24)
    assert t[-1] == N and np.all(np.diff(t) >= 0)
    assert list(t) == [((k + 1) * N) // 24 for k in range(24)]


def test_vwap_targets_final_and_monotone():
    rng = np.random.default_rng(0)
    w = vwap_weights(rng.uniform(0.5, 1.5, size=(50, 24)))
    assert abs(w.sum() - 1) < 1e-12
    for N in [1, 999, 10000, 50000]:
        t = vwap_targets(N, w)
        assert t[-1] == N and np.all(np.diff(t) >= 0) and t.dtype.kind == "i"


def test_uniform_weights_reproduce_twap():
    w = np.full(24, 1 / 24)
    for N in [10000, 20000, 30000, 40000, 50000]:
        assert np.array_equal(vwap_targets(N, w), twap_targets(N, 24))


def test_carry_forward():
    p = twap_policy(2400, 24)
    q, target = p.request(0, 0, 2400)
    assert (q, target) == (100, 100)
    q, _ = p.request(1, 50, 2350)        # 50 unfilled at k=0 -> request 150
    assert q == 150
    q, _ = p.request(2, 400, 2000)       # ahead of schedule -> 0
    assert q == 0
    q, _ = p.request(23, 0, 30)          # capped at inventory
    assert q == 30


def test_policy_episode_accounting_and_terminal():
    env = SellOnlyQRMEnv(overrides={"execution": {"initial_inventory": 30000}})
    pol = vwap_policy(30000, np.linspace(1, 2, 24))
    env.reset(options={"episode_seed": 5})
    sold, k, done = 0.0, 0, False
    while not done:
        q, _ = pol.request(k, sold, env.inventory)
        _, _, done, _, info = env.step(np.array([q]))
        sold += info["executed"] + (info["forced_liquidation"] or {}).get("executed", 0.0)
        k += 1
    assert abs(sold + env.inventory - 30000) < 1e-6


def test_background_trade_reconstruction():
    env = SellOnlyQRMEnv(overrides={"execution": {"initial_inventory": 0, "terminal_rule": "none",
                                                  "stop_when_liquidated": False}})
    env.reset(options={"episode_seed": 11})
    done = False
    n_mkt = 0
    while not done:
        _, _, done, _, info = env.step(np.array([0.0]))
        n_mkt += info["background"]["bid_market_sell"] + info["background"]["ask_market_buy"]
    tr = background_trades(env)
    assert len(tr) == n_mkt
    assert tr["state_consistent"].all()
    bids = tr[tr.side == "bid"]
    asks = tr[tr.side == "ask"]
    assert (bids.price < asks.price.max() + 1).all() and np.allclose(np.round(tr.price / 0.01), tr.price / 0.01)
    assert tr.interval.between(0, 23).all()

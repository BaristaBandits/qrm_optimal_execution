"""
Smoke test of the ORIGINAL repository code, before any sell-side modification.

1) Notebook Section I: a 10,000 s QRM simulation with simulate_QRM_jit
   (same parameters as notebooks/main.ipynb, cell 3).
2) One episode of the original buy-side MarketEnvironment driven by TWAPAgent
   (without importing the RL stack: torch / SB3 / wandb are not needed here).

Run from the repository root:  python scripts/repo_smoke_test.py
"""
import sys
from pathlib import Path

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))

from qrm_core.engine import simulate_QRM_jit
from qrm_core.sampling import sample_stationary_lob
from qrm_core.intensity import IntensityTable
from qrm_rl.configs.config import load_config
from qrm_rl.market_environment import MarketEnvironment
from qrm_rl.agents.benchmark_strategies import TWAPAgent
from notebook_utils import to_dataframe


@njit
def _init_numba(seed):
    np.random.seed(seed)


def notebook_section_one(seed=2025, time_end=10_000):
    tick, theta, theta_reinit = 0.01, 0.7, 0.85
    p_ref = 100.005
    aes = np.array([836, 1068, 1069], dtype=np.float64)
    np.random.seed(seed)
    _init_numba(seed)

    inten_arr = np.load(ROOT / "calibration_data/intensity_table.npy")
    K, Q1, *_ = inten_arr.shape
    rate_int_all = np.transpose(inten_arr, (2, 0, 1, 3)).copy()
    inv = np.load(ROOT / "calibration_data/invariant_distribution.npy")

    state = np.empty(2 * K, np.int8)
    state[:K] = sample_stationary_lob(inv, np.empty((0,), np.int8))
    state[K:] = sample_stationary_lob(inv, np.empty((0,), np.int8))
    bid_idx = next(i for i in range(K) if state[i] > 0)
    ask_idx = next(i for i in range(K, 2 * K) if state[i] > 0)
    p_mid = 0.5 * ((p_ref + tick * (ask_idx - K + 0.5)) + (p_ref - tick * (bid_idx + 0.5)))

    out = simulate_QRM_jit(0.0, p_mid, p_ref, state, rate_int_all, tick, theta, theta_reinit,
                           float(time_end), inv, inv, 12 * int(time_end), aes, np.nan)
    df = to_dataframe(*out, K)
    print(f"[notebook I] K={K}, Q={Q1-1}, events={len(df)}, "
          f"events/s={len(df)/time_end:.2f}, mid range=[{df.p_mid.min():.3f}, {df.p_mid.max():.3f}], "
          f"redraw events={int(df.redrawn.sum())}")
    print(df.head(8).to_string())
    return df


def original_buy_env_twap_episode(seed=42):
    cfg = load_config()
    np.random.seed(seed)
    _init_numba(seed)
    arr = np.load(ROOT / cfg["folder_path_intensity_table"] / cfg["file_name"])
    K, Q1, *_ = arr.shape
    it = IntensityTable(max_depth=K, max_queue=Q1 - 1)
    it._data = arr
    env = MarketEnvironment(
        intensity_table=it, actions=cfg["actions"], theta=cfg["theta"],
        theta_reinit=cfg["theta_reinit"], tick=cfg["tick"], arrival_price=cfg["arrival_price"],
        inv_bid_file=str(ROOT / cfg["folder_path_invariant"] / cfg["file_name_bid"]),
        inv_ask_file=str(ROOT / cfg["folder_path_invariant"] / cfg["file_name_ask"]),
        trader_times=cfg["trader_times"], initial_inventory=cfg["initial_inventory"],
        time_horizon=cfg["time_horizon"], final_penalty=cfg["final_penalty"],
        risk_aversion=cfg["risk_aversion"], price_offset=cfg["price_offset"],
        price_std=cfg["price_std"], vol_offset=cfg["vol_offset"], vol_std=cfg["vol_std"],
        max_events=cfg["max_events"], max_events_intra=cfg["max_events_intra"],
        history_size=cfg["history_size"], state_dim=cfg["state_dim"],
        aes=np.array(cfg["aes"], dtype=np.float64), test_mode=True)
    agent = TWAPAgent(cfg["time_horizon"], cfg["initial_inventory"], cfg["trader_time_step"])
    env.reset()
    done, k, executed = False, 0, []
    while not done:
        a = int(agent.actions_schedule[k]) if k < len(agent.actions_schedule) else 0
        _, _, done, q, _ = env.step(a)
        executed.append(int(q))
        k += 1
    print(f"[buy env / TWAP] steps={k}, executed={executed}, remaining={env.current_inventory}, "
          f"final IS={env.final_is:.4f}, LOB events logged={env.simulator.step}")


if __name__ == "__main__":
    notebook_section_one()
    original_buy_env_twap_episode()

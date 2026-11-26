"""
Configuration and model construction for the sell-only environment.

All market dynamics come from the repository's calibrated QRM (calibration_data/). Regime
knobs only rescale the calibrated intensity table and, where the stationary book changes,
recompute the invariant distribution with the same formula as
qrm_core.invariant_distribution.compute_invariant_distribution.
"""
import copy
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = Path(__file__).resolve().parent / "configs"
TYPES = ("limit", "cancel", "market")


def _deep_update(base, upd):
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path=None, regime=None, overrides=None):
    """
    Load configs/default.yaml (or `path`), then apply a named block from configs/regimes.yaml,
    then `overrides` (nested dict). Returns a plain dict.
    """
    with open(path or CONFIG_DIR / "default.yaml") as f:
        cfg = yaml.safe_load(f)
    if regime is not None:
        with open(CONFIG_DIR / "regimes.yaml") as f:
            regimes = yaml.safe_load(f)
        if regime not in regimes:
            raise KeyError(f"unknown regime {regime!r}; available: {sorted(regimes)}")
        _deep_update(cfg, copy.deepcopy(regimes[regime]))
        cfg["regime_name"] = regime
    _deep_update(cfg, copy.deepcopy(overrides))
    return cfg


def invariant_from_rates(rates_side):
    """
    Invariant queue distribution pi_i(q) of each depth for one side (Huang et al. 2015, 2.3.3).
    rates_side: (K, Q+1, 3) intensities (limit, cancel, market). Same formula as the repo.
    """
    K, Q1, _ = rates_side.shape
    out = np.zeros((K, Q1))
    for i in range(K):
        lamL = rates_side[i, :-1, 0]
        lamC = rates_side[i, 1:, 1]
        lamM = rates_side[i, 1:, 2]
        rho = lamL / (lamC + lamM)
        pi = np.concatenate(([1.0], np.cumprod(rho)))
        out[i] = pi / pi.sum()
    return out


@dataclass
class MarketModel:
    rates: np.ndarray        # (2, K, Q+1, 3) as expected by simulate_QRM_jit
    inv_bid: np.ndarray      # (K, Q+1)
    inv_ask: np.ndarray
    aes: np.ndarray          # (K,)
    tick: float
    theta: float
    theta_reinit: float
    initial_p_ref: float
    K: int
    Q: int
    max_total_rate: float    # upper bound on the total event rate (buffer sizing)

    def summary(self):
        q = np.arange(self.Q + 1)
        return {
            "K": self.K, "Q": self.Q, "theta": self.theta, "theta_reinit": self.theta_reinit,
            "mean_bid_units": (self.inv_bid @ q).round(3).tolist(),
            "mean_bid_shares_total": float((self.inv_bid @ q) @ self.aes),
            "P_bid1_empty": float(self.inv_bid[0, 0]),
            "P_queue_at_Q": self.inv_bid[:, -1].round(4).tolist(),
            "max_total_rate": self.max_total_rate,
        }


def build_market_model(cfg):
    m, r = cfg["market"], cfg.get("regime", {}) or {}
    calib = REPO_ROOT / m["calibration_dir"]
    table = np.load(calib / m["intensity_file"])                 # (K0, Q+1, 2, 3)
    rates = np.transpose(table, (2, 0, 1, 3)).copy()             # (2, K0, Q+1, 3)
    K0 = rates.shape[1]
    K = int(m.get("K", K0))
    if not 1 <= K <= K0:
        raise ValueError(f"K={K} unsupported: calibration provides {K0} depths. "
                         "Larger K needs a new intensity table / invariant distribution.")
    rates = rates[:, :K].copy()
    Q = rates.shape[2] - 1
    aes = np.asarray(m["aes"], dtype=np.float64)[:K]
    if aes.shape[0] != K:
        raise ValueError("market.aes must have at least K entries")

    # ----- regime scaling -----
    sides = {"bid": 0, "ask": 1}
    type_scales = np.array([float(r.get(f"{t}_scale", 1.0)) for t in TYPES])
    scale_sides = r.get("scale_sides", ["bid", "ask"])
    for s in scale_sides:
        rates[sides[s]] *= type_scales[None, None, :]
    c = float(r.get("intensity_scale", 1.0))
    if c <= 0:
        raise ValueError("intensity_scale must be > 0")
    rates *= c

    # invariant distribution: repo file when the ratios lambda_L/(lambda_C+lambda_M) are unchanged
    # (pure time rescaling leaves it invariant), otherwise recomputed from the scaled table.
    def inv_for(side):
        if side in scale_sides and not np.allclose(type_scales, 1.0):
            return invariant_from_rates(rates[sides[side]])
        f = m.get(f"invariant_file_{side}", m.get("invariant_file"))
        return np.load(calib / f)[:K].copy()
    inv_bid, inv_ask = inv_for("bid"), inv_for("ask")
    for name, inv in (("bid", inv_bid), ("ask", inv_ask)):
        if inv[:, -1].max() > 0.01:
            warnings.warn(f"{name} invariant distribution puts {inv[:, -1].max():.1%} mass at the "
                          f"queue cap Q={Q}; the int8 queue cap is binding in this regime.")

    model = MarketModel(
        rates=np.ascontiguousarray(rates), inv_bid=np.ascontiguousarray(inv_bid),
        inv_ask=np.ascontiguousarray(inv_ask), aes=aes, tick=float(m["tick"]),
        theta=float(m["theta"]), theta_reinit=float(m["theta_reinit"]),
        initial_p_ref=float(m["initial_p_ref"]), K=K, Q=Q,
        max_total_rate=float(rates.max(axis=2).sum()))
    if not (0 <= model.theta <= 1 and 0 <= model.theta_reinit <= 1):
        raise ValueError("theta and theta_reinit must lie in [0, 1]")
    return model


def event_buffer_size(max_rate, dt):
    """Pre-allocation for simulate_QRM_jit (numba does NOT bounds-check its arrays).
    Event count over dt is stochastically dominated by Poisson(max_rate*dt); use mean + 12 sd."""
    mu = max_rate * dt
    return int(math.ceil(mu + 12.0 * math.sqrt(mu) + 64))

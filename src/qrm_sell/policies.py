"""
Schedule-based execution baselines for the sell-only env: TWAP and historical VWAP.

Both policies are defined by integer cumulative targets S_target(k) (shares sold after
decision k = 0..M-1) with S_target(M-1) = N. At decision k the request is

    q_k = min(inventory, max(0, S_target(k) - shares_sold_so_far)),

so anything left unfilled at earlier decisions is carried forward automatically. The env
handles liquidity limits (unfilled shares stay in inventory) and the terminal rule.
"""
import math
from dataclasses import dataclass

import numpy as np


def twap_targets(N, M):
    """S_target(k) = floor((k+1) N / M), k = 0..M-1 (exact integer arithmetic)."""
    N, M = int(N), int(M)
    return np.array([(k + 1) * N // M for k in range(M)], dtype=np.int64)


def vwap_weights(interval_volumes):
    """w_k = vbar_k / sum_j vbar_j from a (n_episodes, M) or (M,) array of interval volumes."""
    v = np.asarray(interval_volumes, dtype=np.float64)
    vbar = v.mean(axis=0) if v.ndim == 2 else v
    if np.any(vbar < 0) or vbar.sum() <= 0:
        raise ValueError("interval volumes must be non-negative with a positive total")
    return vbar / vbar.sum()


def vwap_targets(N, weights):
    """S_target(k) = floor(N * sum_{j<=k} w_j), with the final cumulative weight forced to 1."""
    w = np.asarray(weights, dtype=np.float64)
    c = np.cumsum(w / w.sum())
    c[-1] = 1.0
    t = np.floor(int(N) * c + 1e-9).astype(np.int64)
    t = np.maximum.accumulate(np.minimum(t, int(N)))
    t[-1] = int(N)
    return t


def check_targets(targets, N):
    t = np.asarray(targets)
    assert t.dtype.kind == "i", "targets must be integers"
    assert np.all(np.diff(t) >= 0), "targets must be non-decreasing"
    assert t[0] >= 0 and t[-1] == int(N), (t[0], t[-1], N)


@dataclass
class SchedulePolicy:
    name: str
    targets: np.ndarray      # (M,) integer cumulative targets

    def __post_init__(self):
        self.targets = np.asarray(self.targets, dtype=np.int64)

    @property
    def N(self):
        return int(self.targets[-1])

    def request(self, k, sold_so_far, inventory):
        target = int(self.targets[min(k, len(self.targets) - 1)])
        q = max(0.0, target - float(sold_so_far))
        return float(math.floor(min(q, float(inventory)) + 1e-9)), target


def twap_policy(N, M):
    t = twap_targets(N, M)
    check_targets(t, N)
    return SchedulePolicy("TWAP", t)


def vwap_policy(N, weights):
    t = vwap_targets(N, weights)
    check_targets(t, N)
    return SchedulePolicy("VWAP", t)

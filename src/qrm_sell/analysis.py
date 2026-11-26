"""Post-processing helpers for experiments: background-trade reconstruction and paired stats."""
import math

import numpy as np
import pandas as pd

try:
    from scipy import stats as _st
except ImportError:  # pragma: no cover
    _st = None


def background_trades(env):
    """
    Background market orders of the episode just simulated, reconstructed from env.event_log().

    A QRM market event removes one AES unit at the touched depth, so its size is aes[depth-1]
    shares. Its price is read from the reference price *before* the event (previous log row),
    because the logged p_ref is the post-event value and may already reflect a price move.
    Agent rows (event 'agent_sell') are excluded. Returns columns
    time, side, depth, shares, price, interval, state_consistent.
    """
    ev = env.event_log()
    m = env.model
    if ev.empty:
        return pd.DataFrame(columns=["time", "side", "depth", "shares", "price", "interval",
                                     "state_consistent"])
    K = m.K
    pref_prev = ev["p_ref"].shift(1).to_numpy()
    is_mkt = (ev["event"] == "market").to_numpy()
    idx = np.flatnonzero(is_mkt)
    depth = ev["depth"].to_numpy(int)[idx]
    side = ev["side"].to_numpy()[idx]
    aes = np.asarray(m.aes, dtype=float)
    sgn = np.where(side == "bid", -1.0, 1.0)
    price = np.round((pref_prev[idx] + sgn * m.tick * (depth - 0.5)) / m.tick) * m.tick
    t = ev["time"].to_numpy()[idx]
    # consistency: if no price move happened at this event, the touched queue lost exactly 1 unit
    qcols = [f"q_bid{i+1}" for i in range(K)] + [f"q_ask{i+1}" for i in range(K)]
    Qm = ev[qcols].to_numpy()
    col = np.where(side == "bid", depth - 1, K + depth - 1)
    before, after = Qm[idx - 1, col], Qm[idx, col]
    moved = (np.abs(ev["p_ref"].to_numpy()[idx] - pref_prev[idx]) > m.tick / 4) | \
        ev["redrawn"].to_numpy()[idx]
    consistent = np.where(moved, True, before - after == 1)
    dt = float(env.dt)
    interval = np.clip(np.ceil(t / dt - 1e-9).astype(int) - 1, 0, env.n_decisions - 1)
    return pd.DataFrame({"time": t, "side": side, "depth": depth, "shares": aes[depth - 1],
                         "price": price, "interval": interval, "state_consistent": consistent})


def interval_volume(trades, n_intervals):
    v = np.zeros(n_intervals)
    if len(trades):
        np.add.at(v, trades["interval"].to_numpy(int), trades["shares"].to_numpy(float))
    return v


def tcrit(n, level=0.95):
    if n < 2:
        return math.nan
    if _st is not None:
        return float(_st.t.ppf(0.5 + level / 2, n - 1))
    return 1.959964


def mean_ci(x, level=0.95):
    """mean, std, se, ci_lo, ci_hi, n over finite values (t interval)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return dict(mean=math.nan, std=math.nan, se=math.nan, ci_lo=math.nan, ci_hi=math.nan, n=0)
    m = float(x.mean())
    s = float(x.std(ddof=1)) if n > 1 else math.nan
    se = s / math.sqrt(n) if n > 1 else math.nan
    h = tcrit(n, level) * se if n > 1 else math.nan
    return dict(mean=m, std=s, se=se, ci_lo=m - h, ci_hi=m + h, n=n)


def quantiles(x, qs=(0.05, 0.25, 0.5, 0.75, 0.95)):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return {f"q{int(round(q * 100)):02d}": (float(np.quantile(x, q)) if len(x) else math.nan)
            for q in qs}

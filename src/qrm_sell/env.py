"""
Sell-only execution environment on top of the repository's Queue-Reactive Model.

Decision loop at decision time t_k = k * dt (k = 0, ..., n-1, n = ceil(T / dt)):
    1. observe B_t (state after the last background event <= t_k);
    2. execute the market sell q_k against the visible bid queues (qrm_sell.book.sweep_bid);
    3. if the trade emptied the best bid, the mid moves down and the QRM's own price-move rule
       (qrm_core.sampling.update_LOB, mid_move = -1) is applied, exactly as for a background
       market order -> B'_t;
    4. background events are simulated from B'_t over (t_k, t_{k+1}] with
       qrm_core.engine.simulate_QRM_jit -> B_{t+1};
    5. at t_n = T, any remaining inventory is handled by `terminal_rule`.

The agent trade is applied at t_k, strictly before every background event of (t_k, t_{k+1}]:
simulate_QRM_jit only produces events with time > t_k, and exponential clocks are memoryless,
so restarting the event race from B'_t is exact.

Randomness: every random draw happens in numba's RNG. Before each block of draws the RNG is
reseeded from (episode_seed, stream, k). The background stream of interval k therefore does
not depend on whether or how much the agent traded, which couples counterfactual rollouts
(common random numbers): trajectories differ only through the state-dependent dynamics.
"""
import math

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces
from numba import njit

from qrm_core.engine import simulate_QRM_jit
from qrm_core.sampling import sample_stationary_lob, update_LOB

from .book import (BookSnapshot, best_bid_depth, cumulative_bid_depth, execution_cost,
                   mid_from_state, sweep_bid)
from .config import build_market_model, event_buffer_size, load_config

STREAM_INIT, STREAM_WARMUP, STREAM_TRADE, STREAM_MARKET, STREAM_TERMINAL = range(5)
EVENT_LABELS = {0: "init", 1: "limit", 2: "cancel", 3: "market", 4: "agent_sell"}
SIDE_LABELS = {0: "", 1: "bid", 2: "ask"}


@njit(cache=False)
def _seed_numba(s):
    np.random.seed(s)


def stream_seed(episode_seed, stream, k):
    return int(np.random.SeedSequence([int(episode_seed), int(stream), int(k)])
               .generate_state(1, np.uint32)[0])


class SellOnlyQRMEnv(gym.Env):
    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(self, config=None, regime=None, overrides=None, render_mode=None):
        super().__init__()
        self.cfg = config if config is not None else load_config(regime=regime, overrides=overrides)
        self.model = build_market_model(self.cfg)
        ex = self.cfg["execution"]
        self.N = float(ex["initial_inventory"])
        self.T = float(ex["time_horizon"])
        self.dt = float(ex["decision_interval"])
        if self.N < 0 or self.T <= 0 or self.dt <= 0:
            raise ValueError("initial_inventory >= 0, time_horizon > 0, decision_interval > 0")
        if self.model.K < 2:
            raise ValueError("K >= 2 is required by qrm_core.sampling.update_LOB")
        self.n_decisions = int(math.ceil(self.T / self.dt - 1e-9))
        self.reserve_units = int(ex["reserve_units"])
        self.partial_unit_rule = ex["partial_unit_rule"]
        self.terminal_rule = ex["terminal_rule"]
        self.stop_when_liquidated = bool(ex.get("stop_when_liquidated", True))
        if self.terminal_rule not in ("market_sell", "none"):
            raise ValueError("terminal_rule must be 'market_sell' or 'none'")
        self.q_refs = [float(q) for q in ex.get("reference_quantities", [])]
        self.render_mode = render_mode
        self._buf = event_buffer_size(self.model.max_total_rate, self.dt)

        self.action_mode = ex["action_mode"]
        if self.action_mode == "shares":
            self.action_space = spaces.Box(0.0, max(self.N, 1.0), shape=(1,), dtype=np.float64)
        elif self.action_mode == "fraction_grid":
            self.action_grid = np.asarray(ex["action_grid"], dtype=np.float64)
            if np.any((self.action_grid < 0) | (self.action_grid > 1)):
                raise ValueError("action_grid fractions must lie in [0, 1]")
            self.action_space = spaces.Discrete(len(self.action_grid))
        else:
            raise ValueError("action_mode must be 'shares' or 'fraction_grid'")

        K, inf = self.model.K, np.inf
        box = lambda n, lo=-inf: spaces.Box(lo, inf, shape=(n,), dtype=np.float64)
        self.observation_space = spaces.Dict({
            "time": box(1, 0.0), "time_remaining": box(1, 0.0),
            "inventory": box(1, 0.0), "cash": box(1, 0.0),
            "p_ref": box(1), "best_bid": box(1), "best_ask": box(1), "mid": box(1),
            "spread": box(1, 0.0),
            "bid_prices": box(K), "ask_prices": box(K),
            "bid_queues": box(K, 0.0), "ask_queues": box(K, 0.0),          # AES units
            "bid_depth_shares": box(K, 0.0), "cum_bid_depth": box(K, 0.0),  # shares
            "best_bid_depth": box(1, 0.0), "total_bid_depth": box(1, 0.0),  # shares
        })
        self._episode_seed = None

    # ------------------------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if "episode_seed" in options:
            self._episode_seed = int(options["episode_seed"])
        elif seed is not None or self._episode_seed is None:
            if seed is None:
                seed = int(self.cfg.get("seed", 0))
                super().reset(seed=seed)
            self._episode_seed = int(self.np_random.integers(0, 2**31 - 1))
        else:
            self._episode_seed = int(self.np_random.integers(0, 2**31 - 1))

        self.inventory = float(options.get("initial_inventory", self.N))
        self.initial_inventory = self.inventory
        self.cash = 0.0
        self.k = 0
        self.done = False
        self.all_fills = []        # (k, time, phase, Fill)
        self.history = []          # per-decision records with snapshots
        self._log = []             # event-log chunks
        self.forced = None

        self.t = 0.0
        self.p_ref = self.model.initial_p_ref
        self.queues = self._initial_queues(options.get("initial_queues"))
        warm = float(self.cfg["initial_book"].get("warmup_time", 0.0))
        self._log_row(0.0 - warm if warm > 0 else 0.0, 0, 0, 0, 0, 0.0)
        if warm > 0:
            self.t = -warm
            self._simulate_background(0.0, STREAM_WARMUP, 0)
            self.t = 0.0
        return self._obs(), {"episode_seed": self._episode_seed, "book": self.book(),
                             "model": self.model.summary()}

    def step(self, action):
        if self.done:
            raise RuntimeError("episode is over; call reset()")
        k, t = self.k, self.t
        req_raw, req = self._parse_action(action)

        pre = self.book()
        res, move = self._execute_sell(req, STREAM_TRADE, k, phase="decision")
        post_trade = self.book()

        t_next = min((k + 1) * self.dt, self.T)
        bg = self._simulate_background(t_next, STREAM_MARKET, k)
        post_market = self.book()
        reward = res.proceeds
        self.k += 1

        forced = None
        at_deadline = self.k >= self.n_decisions
        if at_deadline and self.inventory > 0 and self.terminal_rule == "market_sell":
            fres, fmove = self._execute_sell(self.inventory, STREAM_TERMINAL, k, phase="terminal")
            forced = {"requested": fres.requested, "executed": fres.filled,
                      "unfilled": fres.unfilled, "unfilled_reason": fres.unfilled_reason,
                      "proceeds": fres.proceeds, "vwap": fres.vwap,
                      "fills": [f.__dict__ for f in fres.fills], **fmove,
                      "book_before": post_market, "book_after": self.book()}
            reward += fres.proceeds
            self.forced = forced
        terminated = at_deadline or (self.inventory <= 0 and self.stop_when_liquidated)
        self.done = terminated

        info = {
            "step": k, "time": t, "next_time": t_next, "episode_seed": self._episode_seed,
            "requested_raw": req_raw, "requested": req, "executed": res.filled,
            "unfilled": res.unfilled, "unfilled_reason": res.unfilled_reason,
            "fills": [f.__dict__ for f in res.fills], "proceeds": res.proceeds, "vwap": res.vwap,
            **move,
            "inventory": self.inventory, "cash": self.cash,
            "sold_total": self.initial_inventory - self.inventory,
            "forced_liquidation": forced,
            "unliquidated_inventory": self.inventory if terminated else 0.0,
            "background": bg,
            "pre_trade": pre, "post_trade": post_trade, "post_market": post_market,
            "liquidity_pre_trade": self.liquidity(pre),
        }
        self.history.append({k2: info[k2] for k2 in (
            "step", "time", "next_time", "requested", "executed", "unfilled", "proceeds",
            "best_bid_depleted", "p_ref_moved", "redrawn", "pre_trade", "post_trade",
            "post_market", "inventory", "cash")})
        self._check_invariants()
        if self.render_mode == "human":
            self.render()
        return self._obs(), float(reward), bool(terminated), False, info

    def render(self):
        b = self.book()
        lines = [f"t={self.t:8.2f}s  inv={self.inventory:,.0f}  cash={self.cash:,.2f}  "
                 f"mid={b.mid:.4f}  spread={b.spread:.4f}  p_ref={b.p_ref:.4f}"]
        for i in reversed(range(b.K)):
            lines.append(f"   ask{i+1} {b.ask_prices[i]:9.3f} | {b.ask_units[i]:3d} u "
                         f"({b.ask_shares[i]:8,.0f} sh)")
        for i in range(b.K):
            lines.append(f"   bid{i+1} {b.bid_prices[i]:9.3f} | {b.bid_units[i]:3d} u "
                         f"({b.bid_shares[i]:8,.0f} sh)")
        s = "\n".join(lines)
        if self.render_mode == "ansi":
            return s
        print(s)

    # ------------------------------------------------------------------------------------
    # Public read-only helpers
    # ------------------------------------------------------------------------------------
    def book(self):
        """Immutable snapshot of the current book (inspection never alters the simulator)."""
        return BookSnapshot(time=self.t, p_ref=self.p_ref, queues=self.queues.copy(),
                            tick=self.model.tick, aes=self.model.aes)

    def liquidity(self, book=None):
        b = book if book is not None else self.book()
        out = {"L_best": best_bid_depth(b), "L_depth": cumulative_bid_depth(b)}
        for q in self.q_refs:
            c = execution_cost(b, q, self.reserve_units, self.partial_unit_rule)
            out[f"C_{int(q)}"] = c["cost"]
            out[f"C_{int(q)}_feasible"] = c["feasible"]
        return out

    def snapshot_frame(self):
        """Long-format, timestamped book snapshots: one row per (decision, phase)."""
        rows = []
        for h in self.history:
            for phase in ("pre_trade", "post_trade", "post_market"):
                b = h[phase]
                rows.append({"step": h["step"], "phase": phase, "decision_time": h["time"],
                             **b.to_dict(), **self.liquidity(b),
                             "agent_executed": h["executed"] if phase != "pre_trade" else 0.0})
        return pd.DataFrame(rows)

    def event_log(self):
        """Every LOB event (background and agent) with the book after the event."""
        if not self._log:
            return pd.DataFrame()
        cols = list(zip(*self._log))
        times, pm, pr, sd, dp, ev, rd, st, ag = [np.concatenate(c) for c in cols]
        K = self.model.K
        df = pd.DataFrame({"time": times, "p_mid": pm, "p_ref": pr,
                           "side": [SIDE_LABELS[int(s)] for s in sd], "depth": dp,
                           "event": [EVENT_LABELS[int(e)] for e in ev],
                           "redrawn": rd.astype(bool), "agent_shares": ag})
        for i in range(K):
            df[f"q_bid{i+1}"] = st[:, i]
        for i in range(K):
            df[f"q_ask{i+1}"] = st[:, K + i]
        return df

    # ------------------------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------------------------
    def _parse_action(self, action):
        if self.action_mode == "fraction_grid":
            a = int(np.asarray(action).reshape(-1)[0])
            if not 0 <= a < len(self.action_grid):
                raise ValueError(f"action index {a} out of range")
            raw = float(self.action_grid[a] * self.inventory)
        else:
            raw = float(np.asarray(action, dtype=np.float64).reshape(-1)[0])
        if not math.isfinite(raw):
            raise ValueError(f"non-finite action {action!r}")
        return raw, float(math.floor(min(max(raw, 0.0), self.inventory) + 1e-9))

    def _initial_queues(self, explicit):
        ib, K, Q = self.cfg["initial_book"], self.model.K, self.model.Q
        _seed_numba(stream_seed(self._episode_seed, STREAM_INIT, 0))
        scale = float(ib.get("depth_scale", 1.0))
        fixed = explicit if explicit is not None else (ib.get("queues") if ib["mode"] == "fixed" else None)
        for _ in range(100):
            if fixed is not None:
                q = np.asarray(fixed, dtype=np.int64).copy()
                if q.shape != (2 * K,):
                    raise ValueError(f"initial queues must have length 2K={2*K}")
            elif ib["mode"] == "invariant":
                q = np.concatenate([sample_stationary_lob(self.model.inv_bid, np.empty((0,), np.int8)),
                                    sample_stationary_lob(self.model.inv_ask, np.empty((0,), np.int8))]
                                   ).astype(np.int64)
            else:
                raise ValueError("initial_book.mode must be 'invariant' or 'fixed'")
            q = np.clip(np.rint(q * scale), 0, Q).astype(np.int64)
            if q[:K].sum() > 0 and q[K:].sum() > 0:
                return q
            if fixed is not None:
                break
        raise ValueError("initial book has an empty side; the QRM requires both sides non-empty")

    def _execute_sell(self, qty, stream, k, phase):
        """Sweep the bid side; apply the QRM price-move rule if the best bid was emptied."""
        K = self.model.K
        before = self.book()
        res = sweep_bid(before, qty, self.reserve_units, self.partial_unit_rule)
        move = {"best_bid_depleted": False, "p_ref_moved": 0.0, "redrawn": False,
                "post_sweep": before}
        if res.filled <= 0:
            return res, move
        q = self.queues.copy()
        q[:K] = res.new_bid_units
        self.inventory -= res.filled
        if abs(self.inventory) < 1e-9:
            self.inventory = 0.0
        self.cash += res.proceeds
        for f in res.fills:
            self.all_fills.append((k, self.t, phase, f))
        move["post_sweep"] = BookSnapshot(self.t, self.p_ref, q, self.model.tick, self.model.aes)

        redrawn = 0
        new_best = next(i for i in range(K) if q[i] > 0)
        old_best = before.best_bid_idx
        if new_best != old_best:   # mid moved down: same rule qrm_core applies to any event
            move["best_bid_depleted"] = True
            _seed_numba(stream_seed(self._episode_seed, stream, k))
            m = self.model
            _, new_pref, q8, redrawn = update_LOB(K, self.p_ref, q.astype(np.int8), -1, m.theta,
                                                  m.theta_reinit, m.tick, m.inv_bid, m.inv_ask, m.aes)
            new_pref = round(2 * new_pref / m.tick) * m.tick / 2
            move["p_ref_moved"] = new_pref - self.p_ref
            move["redrawn"] = bool(redrawn)
            self.p_ref, q = new_pref, q8.astype(np.int64)
        self.queues = q
        self._log_row(self.t, 4, 1, old_best + 1, redrawn, res.filled)
        return res, move

    def _simulate_background(self, t_end, stream, k):
        m = self.model
        pref_before = self.p_ref
        _seed_numba(stream_seed(self._episode_seed, stream, k))
        p_mid = mid_from_state(self.p_ref, self.queues, m.K, m.tick)
        buf = max(self._buf, event_buffer_size(m.max_total_rate, t_end - self.t))
        out = simulate_QRM_jit(float(self.t), p_mid, float(self.p_ref), self.queues.astype(np.int8),
                               m.rates, m.tick, m.theta, m.theta_reinit, float(t_end),
                               m.inv_bid, m.inv_ask, buf, m.aes, np.nan)
        times, p_mids, p_refs, sides, depths, events, redrawns, states = out
        n = len(times)
        if n >= buf:
            raise RuntimeError("event buffer exhausted; increase event_buffer_size margin")
        if n:
            self.queues = states[-1].astype(np.int64)
            self.p_ref = float(p_refs[-1])
            self._log.append((times, p_mids, p_refs, sides, depths, events, redrawns,
                              states.astype(np.int64), np.zeros(n)))
        self.t = float(t_end)
        bid, ask = sides == 1, sides == 2
        return {"n_events": n,
                "bid_limit": int(np.sum(bid & (events == 1))),
                "bid_cancel": int(np.sum(bid & (events == 2))),
                "bid_market_sell": int(np.sum(bid & (events == 3))),
                "ask_limit": int(np.sum(ask & (events == 1))),
                "ask_cancel": int(np.sum(ask & (events == 2))),
                "ask_market_buy": int(np.sum(ask & (events == 3))),
                "p_ref_changes": int(np.sum(np.abs(np.diff(np.concatenate(([pref_before], p_refs))))
                                            > m.tick / 4)),
                "redraws": int(redrawns.sum())}

    def _log_row(self, t, event, side, depth, redrawn, agent_shares):
        K = self.model.K
        self._log.append((np.array([t]), np.array([mid_from_state(self.p_ref, self.queues, K, self.model.tick)]),
                          np.array([self.p_ref]), np.array([side], np.int8),
                          np.array([depth], np.int8), np.array([event], np.int8),
                          np.array([redrawn], np.int8), self.queues.reshape(1, -1).copy(),
                          np.array([agent_shares])))

    def _check_invariants(self):
        K, Q = self.model.K, self.model.Q
        assert np.all(self.queues >= 0) and np.all(self.queues <= Q), self.queues
        assert self.queues[:K].sum() > 0 and self.queues[K:].sum() > 0, self.queues
        assert self.inventory >= 0, self.inventory
        sold = sum(f.shares for *_, f in self.all_fills)
        cash = sum(f.shares * f.price for *_, f in self.all_fills)
        assert abs(sold - (self.initial_inventory - self.inventory)) < 1e-6
        assert abs(cash - self.cash) < 1e-6 * max(1.0, abs(cash))

    def _obs(self):
        b = self.book()
        f = lambda x: np.array([x], dtype=np.float64)
        bid_sh = b.bid_shares.astype(np.float64)
        return {
            "time": f(self.t), "time_remaining": f(max(self.T - self.t, 0.0)),
            "inventory": f(self.inventory), "cash": f(self.cash),
            "p_ref": f(b.p_ref), "best_bid": f(b.best_bid), "best_ask": f(b.best_ask),
            "mid": f(b.mid), "spread": f(b.spread),
            "bid_prices": b.bid_prices.astype(np.float64), "ask_prices": b.ask_prices.astype(np.float64),
            "bid_queues": b.bid_units.astype(np.float64), "ask_queues": b.ask_units.astype(np.float64),
            "bid_depth_shares": bid_sh, "cum_bid_depth": np.cumsum(bid_sh),
            "best_bid_depth": f(best_bid_depth(b)), "total_bid_depth": f(bid_sh.sum()),
        }

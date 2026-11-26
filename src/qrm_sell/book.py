"""
Pure order-book helpers for the sell-only environment.

Conventions (identical to qrm_core):
    - queues: integer array [q_bid1, ..., q_bidK, q_ask1, ..., q_askK] in AES units,
      depth i (1-based) sits at  p_ref -/+ tick * (i - 0.5)  on the bid/ask side.
    - one unit at depth i represents aes[i-1] shares.

Nothing in this module mutates its inputs. Every function takes a BookSnapshot (or arrays)
and returns new objects, so liquidity measurements can never alter the simulated book.
"""
from dataclasses import dataclass, field
import math

import numpy as np


@dataclass(frozen=True, eq=False)
class BookSnapshot:
    time: float
    p_ref: float
    queues: np.ndarray            # (2K,) int, AES units
    tick: float
    aes: np.ndarray               # (K,) shares per unit at each depth

    def __post_init__(self):
        q = np.array(self.queues, dtype=np.int64)
        q.setflags(write=False)
        a = np.array(self.aes, dtype=np.float64)
        a.setflags(write=False)
        object.__setattr__(self, "queues", q)
        object.__setattr__(self, "aes", a)

    def __eq__(self, other):
        return (isinstance(other, BookSnapshot) and self.time == other.time
                and self.p_ref == other.p_ref and self.tick == other.tick
                and np.array_equal(self.queues, other.queues) and np.array_equal(self.aes, other.aes))

    __hash__ = None

    # ---- layout -------------------------------------------------------------------------
    @property
    def K(self):
        return self.queues.shape[0] // 2

    @property
    def bid_units(self):
        return self.queues[:self.K]

    @property
    def ask_units(self):
        return self.queues[self.K:]

    @property
    def bid_shares(self):
        return self.bid_units * self.aes

    @property
    def ask_shares(self):
        return self.ask_units * self.aes

    # ---- prices (all K levels, including empty ones) --------------------------------
    @property
    def bid_prices(self):
        return _on_grid(self.p_ref - self.tick * (np.arange(self.K) + 0.5), self.tick)

    @property
    def ask_prices(self):
        return _on_grid(self.p_ref + self.tick * (np.arange(self.K) + 0.5), self.tick)

    @property
    def best_bid_idx(self):
        nz = np.flatnonzero(self.bid_units)
        return int(nz[0]) if nz.size else -1

    @property
    def best_ask_idx(self):
        nz = np.flatnonzero(self.ask_units)
        return int(nz[0]) if nz.size else -1

    @property
    def best_bid(self):
        i = self.best_bid_idx
        return float(self.bid_prices[i]) if i >= 0 else math.nan

    @property
    def best_ask(self):
        i = self.best_ask_idx
        return float(self.ask_prices[i]) if i >= 0 else math.nan

    @property
    def mid(self):
        return 0.5 * (self.best_bid + self.best_ask)

    @property
    def spread(self):
        return self.best_ask - self.best_bid

    def to_dict(self):
        """Flat, JSON/pandas-friendly representation."""
        d = {"time": self.time, "p_ref": self.p_ref, "best_bid": self.best_bid,
             "best_ask": self.best_ask, "mid": self.mid, "spread": self.spread,
             "best_bid_depth": best_bid_depth(self), "cum_bid_depth": cumulative_bid_depth(self)}
        for i in range(self.K):
            d[f"bid_px{i+1}"] = float(self.bid_prices[i])
            d[f"q_bid{i+1}"] = int(self.bid_units[i])
        for i in range(self.K):
            d[f"ask_px{i+1}"] = float(self.ask_prices[i])
            d[f"q_ask{i+1}"] = int(self.ask_units[i])
        return d


def _on_grid(prices, tick):
    """Snap prices to the tick grid (removes float drift from repeated +/- tick)."""
    return np.round(np.asarray(prices) / tick) * tick


def mid_from_state(p_ref, queues, K, tick):
    """Unrounded mid exactly as computed inside qrm_core.engine (needed as p_mid_old)."""
    nb = next(i for i in range(K) if queues[i] > 0)
    na = next(i for i in range(K) if queues[K + i] > 0)
    return 0.5 * ((p_ref + tick * (na + 0.5)) + (p_ref - tick * (nb + 0.5)))


# ---------------------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Fill:
    depth: int          # 1-based depth relative to p_ref
    price: float
    shares: float       # shares sold at this price
    units_removed: int  # AES units removed from the queue


@dataclass(frozen=True)
class SweepResult:
    requested: float
    filled: float
    unfilled: float
    proceeds: float
    fills: tuple = field(default_factory=tuple)
    new_bid_units: np.ndarray = None
    unfilled_reason: str = ""     # "" | "book_depth" | "unit_rounding"

    @property
    def vwap(self):
        return self.proceeds / self.filled if self.filled > 0 else math.nan


def sweep_bid(book: BookSnapshot, qty: float, reserve_units: int = 1,
              partial_unit_rule: str = "consume") -> SweepResult:
    """
    Simulate a market SELL of `qty` shares against the visible bid queues (pure).

    Price priority: best non-empty bid first, then deeper levels.
    Liquidity limits:
        - only the K modeled levels are available, nothing beyond depth K;
        - `reserve_units` units are never consumed (the QRM cannot represent a book with an
          empty side: qrm_core rejects such events, and the original buy env applies the same
          `total - 1` rule on the ask side). Shares that cannot be sold are reported unfilled.
    Integer queues: a unit at depth i holds aes[i] shares.
        - "consume" (default): a partially used unit is removed from the queue, i.e. the
          remaining (aes - used) shares of that unit disappear. This never sells shares that do
          not exist and never leaves phantom liquidity, at the cost of overstating depletion by
          < 1 unit per touched level.
        - "whole_units": only whole units are sold; the sub-unit remainder is unfilled.
    """
    if qty < 0:
        raise ValueError("qty must be >= 0")
    if partial_unit_rule not in ("consume", "whole_units"):
        raise ValueError(f"unknown partial_unit_rule {partial_unit_rule!r}")

    K = book.K
    bid = book.bid_units.astype(np.int64).copy()
    budget = max(0, int(bid.sum()) - int(reserve_units))  # consumable units
    prices = book.bid_prices
    rem = float(qty)
    fills, proceeds, filled = [], 0.0, 0.0
    reason = ""

    for i in range(K):
        if rem <= 0:
            break
        if budget <= 0:
            reason = "book_depth"
            break
        avail_units = min(int(bid[i]), budget)
        if avail_units == 0:
            continue
        a = float(book.aes[i])
        if partial_unit_rule == "consume":
            take = min(rem, avail_units * a)
            units = int(math.ceil(take / a - 1e-12))
        else:
            units = min(avail_units, int(math.floor(rem / a + 1e-12)))
            take = units * a
            if units == 0:
                reason = "unit_rounding"   # price priority: we may not skip to a worse level
                break
        if units == 0:
            continue
        bid[i] -= units
        budget -= units
        rem -= take
        filled += take
        proceeds += take * float(prices[i])
        fills.append(Fill(depth=i + 1, price=float(prices[i]), shares=take, units_removed=units))

    if rem > 1e-9 and not reason:
        reason = "book_depth"
    rem = max(rem, 0.0)
    return SweepResult(requested=float(qty), filled=filled, unfilled=rem if rem > 1e-9 else 0.0,
                       proceeds=proceeds, fills=tuple(fills), new_bid_units=bid,
                       unfilled_reason=reason if rem > 1e-9 else "")


# ---------------------------------------------------------------------------------------
# Liquidity measurements (pure)
# ---------------------------------------------------------------------------------------

def best_bid_depth(book: BookSnapshot, in_shares: bool = True) -> float:
    """L_best(t): volume at the best (first non-empty) bid level."""
    i = book.best_bid_idx
    if i < 0:
        return 0.0
    return float(book.bid_shares[i]) if in_shares else float(book.bid_units[i])


def cumulative_bid_depth(book: BookSnapshot, in_shares: bool = True) -> float:
    """L_depth(t): total bid volume across the K tracked levels."""
    return float(book.bid_shares.sum()) if in_shares else float(book.bid_units.sum())


def executable_bid_shares(book: BookSnapshot, reserve_units: int = 1) -> float:
    """Largest sell quantity that sweep_bid can fully execute (reserve units excluded)."""
    return sweep_bid(book, float(book.bid_shares.sum()), reserve_units).filled


def execution_cost(book: BookSnapshot, q_ref: float, reserve_units: int = 1,
                   partial_unit_rule: str = "consume") -> dict:
    """
    C_t(q_ref) = q_ref * mid_t - proceeds(selling q_ref into the current bid book).

    Defined only when q_ref is fully executable under the same rules the environment uses;
    otherwise feasible=False and cost/proceeds are NaN (no proceeds are invented).
    """
    res = sweep_bid(book, q_ref, reserve_units, partial_unit_rule)
    mid = book.mid
    feasible = res.unfilled == 0.0
    return {
        "q_ref": float(q_ref),
        "feasible": bool(feasible),
        "mid": mid,
        "proceeds": res.proceeds if feasible else math.nan,
        "cost": q_ref * mid - res.proceeds if feasible else math.nan,
        "vwap": res.vwap if feasible else math.nan,
        "max_executable": executable_bid_shares(book, reserve_units),
        "levels_touched": len(res.fills),
    }

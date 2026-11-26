"""
Demonstration of the sell-only QRM environment (no RL, no forecasting).

Figure 1 (episode.png): one TWAP-like episode
    best bid / ask, best-bid and cumulative bid depth, remaining inventory,
    individual trades and cumulative proceeds.
Figure 2 (counterfactual.png): same initial book, same random streams, with and without an
    initial 15,000-share sell; one coupled pair plus the mean over many coupled pairs.

Usage:  python scripts/sell_env_demo.py [--out DIR] [--pairs 200]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from qrm_sell import SellOnlyQRMEnv

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "font.size": 9, "axes.titlesize": 10,
    "axes.titleweight": "bold", "legend.frameon": False, "figure.facecolor": "#fcfcfb",
    "axes.facecolor": "#fcfcfb", "axes.formatter.useoffset": False})


def book_paths(env):
    """Best bid, best ask, L_best, L_depth after every event (from the event log)."""
    ev = env.event_log()
    K, tick, aes = env.model.K, env.model.tick, env.model.aes
    bid = ev[[f"q_bid{i+1}" for i in range(K)]].to_numpy()
    ask = ev[[f"q_ask{i+1}" for i in range(K)]].to_numpy()
    nb, na = (bid > 0).argmax(1), (ask > 0).argmax(1)
    p = ev.p_ref.to_numpy()
    return {"t": ev.time.to_numpy(),
            "best_bid": np.round((p - tick * (nb + 0.5)) / tick) * tick,
            "best_ask": np.round((p + tick * (na + 0.5)) / tick) * tick,
            "L_best": bid[np.arange(len(bid)), nb] * aes[nb],
            "L_depth": (bid * aes).sum(1), "mid": ev.p_mid.to_numpy()}


def run(env, seed, actions, queues=None):
    env.reset(seed=seed, options={"initial_queues": queues} if queues is not None else None)
    infos, k = [], 0
    while not env.done:
        infos.append(env.step(np.array([actions[k] if k < len(actions) else 0.0])))
        k += 1
    return [i[-1] for i in infos]


def on_grid(path, key, grid):
    """Value of a piecewise-constant event path at the grid times (state after last event <= t)."""
    idx = np.searchsorted(path["t"], grid, side="right") - 1
    return path[key][np.clip(idx, 0, None)]


def figure_episode(out, seed):
    env = SellOnlyQRMEnv()
    per = env.N / env.n_decisions
    infos = run(env, seed, [per] * env.n_decisions)
    bp = book_paths(env)
    t_dec = np.array([i["time"] for i in infos])
    sold = np.array([i["executed"] for i in infos])
    inv = np.r_[env.initial_inventory, [i["inventory"] for i in infos]]
    t_inv = np.r_[t_dec, env.T]
    cum = np.cumsum([i["proceeds"] + (i["forced_liquidation"] or {}).get("proceeds", 0.0) for i in infos])

    fig, ax = plt.subplots(6, 1, figsize=(9, 13), sharex=True, constrained_layout=True)
    ax[0].step(bp["t"], bp["best_ask"], where="post", color=ORANGE, label="best ask")
    ax[0].step(bp["t"], bp["best_bid"], where="post", color=BLUE, label="best bid")
    ax[0].scatter(t_dec[sold > 0], [i["vwap"] for i in infos if i["executed"] > 0], s=24,
                  color=INK, zorder=5, label="our sell (VWAP)")
    ax[0].set_ylabel("price"); ax[0].legend(ncol=3, loc="upper left")
    ax[0].set_title("Best bid and ask")
    ax[1].step(bp["t"], bp["L_best"], where="post", color=BLUE)
    ax[1].set_ylabel("shares"); ax[1].set_title("Best-bid depth  L_best(t)")
    ax[2].step(bp["t"], bp["L_depth"], where="post", color=BLUE)
    ax[2].set_ylabel("shares"); ax[2].set_title("Cumulative bid depth over K=3 levels  L_depth(t)")
    ax[3].step(t_inv, inv, where="post", color=BLUE)
    ax[3].set_ylabel("shares"); ax[3].set_title("Remaining inventory")
    ax[4].bar(t_dec, sold, width=env.dt * 0.6, color=BLUE, align="edge")
    ax[4].set_ylabel("shares"); ax[4].set_title("Executed sell quantity per decision")
    ax[5].step(t_inv, np.r_[0, cum] / 1e6, where="post", color=BLUE)
    ax[5].set_ylabel("$ millions"); ax[5].set_title("Cumulative sale proceeds")
    ax[5].set_xlabel("time (s)")
    for a in ax:
        a.set_xlim(0, env.T)
    fig.suptitle(f"Sell-only QRM episode (seed {seed}): N={env.N:,.0f} shares, T={env.T:.0f}s, "
                 f"dt={env.dt:.0f}s; proceeds ${env.cash:,.2f}", color=INK)
    fig.savefig(out / "episode.png", dpi=130)
    plt.close(fig)
    return env, infos


def figure_counterfactual(out, seed, n_pairs, q0=15_000):
    queues = [6, 14, 19, 6, 14, 19]  # near the stationary means, identical in both arms
    ov = {"execution": {"initial_inventory": q0, "terminal_rule": "none",
                        "stop_when_liquidated": False}}   # both arms run to T
    grid = np.linspace(0, 600, 601)
    res = {}
    for regime in ("repo_default", "persistent_impact"):
        env = SellOnlyQRMEnv(regime=regime, overrides=ov)
        d_mid, d_depth = [], []
        for s in range(n_pairs):
            run(env, seed + s, [0.0], queues); base = book_paths(env)
            run(env, seed + s, [q0], queues); trd = book_paths(env)
            d_mid.append(on_grid(trd, "mid", grid) - on_grid(base, "mid", grid))
            d_depth.append(on_grid(trd, "L_depth", grid) - on_grid(base, "L_depth", grid))
            if s == 0 and regime == "persistent_impact":
                pair = (base, trd)
        res[regime] = (np.array(d_mid), np.array(d_depth))

    base, trd = pair
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    a = ax[0, 0]
    a.step(base["t"], base["best_bid"], where="post", color=BLUE, label="no trade")
    a.step(trd["t"], trd["best_bid"], where="post", color=ORANGE, label=f"sell {q0:,} at t=0")
    a.set_title("One coupled pair: best bid"); a.set_ylabel("price"); a.legend()
    a = ax[0, 1]
    a.step(base["t"], base["L_depth"], where="post", color=BLUE, label="no trade")
    a.step(trd["t"], trd["L_depth"], where="post", color=ORANGE, label=f"sell {q0:,} at t=0")
    a.set_title("One coupled pair: cumulative bid depth"); a.set_ylabel("shares"); a.legend()
    for col, (key, label, unit) in enumerate([(0, "mid price", "price difference"),
                                              (1, "cumulative bid depth", "shares")]):
        a = ax[1, col]
        for regime, color, name in (("repo_default", BLUE, "repo default (theta_reinit=0.85)"),
                                    ("persistent_impact", ORANGE, "persistent impact (theta_reinit=0)")):
            d = res[regime][key]
            m, se = d.mean(0), d.std(0) / np.sqrt(len(d))
            a.plot(grid, m, color=color, label=name)
            a.fill_between(grid, m - 2 * se, m + 2 * se, color=color, alpha=0.15, linewidth=0)
        a.axhline(0, color=INK2, linewidth=0.8)
        a.set_title(f"Mean effect on {label}: trade − no trade\n({n_pairs} coupled pairs, band = ±2 s.e.)")
        a.set_ylabel(unit); a.legend()
    for a in ax.flat:
        a.set_xlabel("time (s)"); a.set_xlim(0, 600)
    fig.suptitle("Counterfactual: identical initial book and random streams, with vs without "
                 "an initial market sell", color=INK)
    fig.savefig(out / "counterfactual.png", dpi=130)
    plt.close(fig)
    return res, grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "outputs"))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--pairs", type=int, default=200)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    env, infos = figure_episode(out, args.seed)
    snaps = env.snapshot_frame()
    snaps.to_csv(out / "episode_snapshots.csv", index=False)
    env.event_log().to_parquet(out / "episode_events.parquet") if _has_pyarrow() else \
        env.event_log().to_csv(out / "episode_events.csv", index=False)
    print(f"episode: proceeds={env.cash:,.2f}, sold={env.initial_inventory - env.inventory:,.0f}, "
          f"unliquidated={infos[-1]['unliquidated_inventory']:,.0f}, events={len(env.event_log())}, "
          f"best-bid depletions by our trades={sum(i['best_bid_depleted'] for i in infos)}")
    print(snaps[["step", "phase", "time", "best_bid", "L_best", "L_depth", "C_5000", "C_20000_feasible"]]
          .head(6).to_string(index=False))

    res, grid = figure_counterfactual(out, args.seed, args.pairs)
    for regime, (dm, dd) in res.items():
        at = lambda d, t: (d[:, np.searchsorted(grid, t)].mean(), d[:, np.searchsorted(grid, t)].std() / np.sqrt(len(d)))
        print(f"{regime:>17}: mean d_mid  t=0+: {at(dm, 0)[0]:+.4f}  t=60: {at(dm, 60)[0]:+.4f}  "
              f"t=600: {at(dm, 600)[0]:+.4f} (se {at(dm, 600)[1]:.4f}) | "
              f"mean d_depth t=0+: {at(dd, 0)[0]:+,.0f}  t=60: {at(dd, 60)[0]:+,.0f}  t=600: {at(dd, 600)[0]:+,.0f}")
    print(f"figures written to {out}")


def _has_pyarrow():
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()

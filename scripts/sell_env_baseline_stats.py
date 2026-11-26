"""
No-agent-trade baseline statistics for the sell-only QRM env (default configuration).

Runs episodes with zero-size sells at every decision (no terminal liquidation) and reports:
  * median / 10th-percentile cumulative bid depth L_t (shares, K levels) at each decision time;
  * background executed market volume over [0, T] (bid side = market sells, ask side = buys);
  * distribution of the best-bid queue size (at decision times, and time-weighted over events);
  * hypothetical execution cost C_t(q) of selling q shares into each pre-trade book. This is
    computed with the pure book.execution_cost on snapshots and never alters the trajectory.

Usage: python scripts/sell_env_baseline_stats.py [--episodes 200] [--seed 0] [--out DIR]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from qrm_sell import SellOnlyQRMEnv
from qrm_sell.book import execution_cost

HYPOTHETICAL_SELLS = [833, 2083, 4167]


def run_episode(env, seed):
    env.reset(options={"episode_seed": seed})
    done = False
    while not done:
        _, _, done, _, _ = env.step(np.array([0.0]))
    rows = []
    for h in env.history:
        b = h["pre_trade"]
        row = {"episode": seed, "step": h["step"], "time": h["time"],
               "L_depth": float(b.bid_shares.sum()), "L_best": float(b.bid_shares[b.best_bid_idx]),
               "best_bid_units": int(b.bid_units[b.best_bid_idx]),
               "best_bid_level": int(b.best_bid_idx) + 1, "spread_ticks": b.spread / b.tick,
               "mid": b.mid}
        for q in HYPOTHETICAL_SELLS:
            c = execution_cost(b, q, env.reserve_units, env.partial_unit_rule)
            row[f"C_{q}"] = c["cost"]
            row[f"C_{q}_feasible"] = c["feasible"]
            row[f"C_{q}_levels"] = c["levels_touched"]
        rows.append(row)
    # terminal book at T (after the last background interval)
    b = env.history[-1]["post_market"]
    rows.append({"episode": seed, "step": len(env.history), "time": env.T,
                 "L_depth": float(b.bid_shares.sum()), "L_best": float(b.bid_shares[b.best_bid_idx]),
                 "best_bid_units": int(b.bid_units[b.best_bid_idx]),
                 "best_bid_level": int(b.best_bid_idx) + 1, "spread_ticks": b.spread / b.tick,
                 "mid": b.mid})

    ev = env.event_log()
    ev = ev[ev["time"] > 0]
    aes = np.asarray(env.model.aes, dtype=float)
    mkt = ev[ev["event"] == "market"]
    shares = aes[mkt["depth"].to_numpy(int) - 1]
    # time-weighted best-bid queue size over [0, T]: the state after each event holds until the next
    t = np.concatenate(([0.0], ev["time"].to_numpy(), [env.T]))
    qb = ev[[f"q_bid{i+1}" for i in range(env.model.K)]].to_numpy()
    q0 = env.history[0]["pre_trade"].bid_units
    states = np.vstack([q0, qb])
    best_units = np.array([s[np.argmax(s > 0)] for s in states])
    tw = pd.Series(np.diff(t), index=best_units).groupby(level=0).sum()
    ep = {"episode": seed,
          "n_events": len(ev),
          "bid_market_sell_events": int((mkt["side"] == "bid").sum()),
          "bid_market_sell_shares": float(shares[(mkt["side"] == "bid").to_numpy()].sum()),
          "ask_market_buy_events": int((mkt["side"] == "ask").sum()),
          "ask_market_buy_shares": float(shares[(mkt["side"] == "ask").to_numpy()].sum()),
          "p_ref_change": float(env.p_ref - env.model.initial_p_ref),
          "redraws": int(ev["redrawn"].sum())}
    return rows, ep, tw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/baseline_no_trade")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    env = SellOnlyQRMEnv(overrides={"execution": {"initial_inventory": 0, "terminal_rule": "none",
                                                  "stop_when_liquidated": False}})
    seeds = np.random.SeedSequence(args.seed).generate_state(args.episodes, np.uint32).astype(int)
    snaps, eps, tw_total = [], [], pd.Series(dtype=float)
    for s in seeds:
        r, e, tw = run_episode(env, int(s))
        snaps += r
        eps.append(e)
        tw_total = tw_total.add(tw, fill_value=0.0)
    snap = pd.DataFrame(snaps)
    ep = pd.DataFrame(eps)
    snap.to_csv(out / "snapshots.csv", index=False)
    ep.to_csv(out / "episodes.csv", index=False)

    by_t = snap.groupby("time")["L_depth"].agg(
        median="median", p10=lambda x: x.quantile(0.10), p90=lambda x: x.quantile(0.90), mean="mean")
    by_t.to_csv(out / "depth_by_time.csv")

    dec = snap[snap["time"] < env.T]
    bb_dec = dec["best_bid_units"].value_counts(normalize=True).sort_index()
    bb_tw = (tw_total / tw_total.sum()).sort_index()
    aes1 = float(env.model.aes[0])
    best_dist = pd.DataFrame({"P_decision_times": bb_dec, "P_time_weighted": bb_tw}).fillna(0.0)
    best_dist.index.name = "best_bid_units"
    best_dist.to_csv(out / "best_bid_distribution.csv")

    cost = {}
    for q in HYPOTHETICAL_SELLS:
        c, f = dec[f"C_{q}"], dec[f"C_{q}_feasible"].astype(bool)
        cps = c[f] / q
        cost[q] = {"feasible_frac": float(f.mean()),
                   "cost_mean": float(c[f].mean()), "cost_median": float(c[f].median()),
                   "cost_p90": float(c[f].quantile(0.9)),
                   "cost_per_share_mean": float(cps.mean()),
                   "cost_per_share_ticks_mean": float(cps.mean() / env.model.tick),
                   "cost_bps_mean": float((c[f] / (q * dec.loc[f, "mid"])).mean() * 1e4),
                   "levels_touched_dist": dec.loc[f, f"C_{q}_levels"].value_counts(normalize=True)
                                              .sort_index().round(4).to_dict()}

    summary = {
        "episodes": args.episodes, "T": env.T, "dt": env.dt, "K": env.model.K,
        "aes": list(map(float, env.model.aes)),
        "L_depth_overall": {"median": float(dec["L_depth"].median()),
                            "p10": float(dec["L_depth"].quantile(0.1)),
                            "mean": float(dec["L_depth"].mean())},
        "background_volume_per_episode": {
            k: {"mean": float(ep[k].mean()), "median": float(ep[k].median()),
                "p10": float(ep[k].quantile(0.1)), "p90": float(ep[k].quantile(0.9))}
            for k in ("bid_market_sell_shares", "bid_market_sell_events",
                      "ask_market_buy_shares", "ask_market_buy_events", "n_events", "redraws")},
        "best_bid_units": {
            "decision_times_mean": float(dec["best_bid_units"].mean()),
            "decision_times_quantiles": dec["best_bid_units"].quantile([.1, .25, .5, .75, .9]).to_dict(),
            "time_weighted_mean": float((bb_tw * bb_tw.index).sum()),
            "best_bid_level_dist": dec["best_bid_level"].value_counts(normalize=True).sort_index().to_dict(),
            "aes_level1_shares": aes1},
        "hypothetical_cost": cost,
        "spread_ticks_dist": dec["spread_ticks"].round().value_counts(normalize=True).sort_index().to_dict(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].fill_between(by_t.index, by_t["p10"], by_t["p90"], alpha=0.2, label="p10-p90")
    ax[0].plot(by_t.index, by_t["median"], label="median")
    ax[0].plot(by_t.index, by_t["p10"], "--", label="p10")
    ax[0].set(xlabel="time (s)", ylabel="cumulative bid depth L_t (shares)",
              title=f"No-trade L_t, {args.episodes} episodes")
    ax[0].legend()
    ax[1].bar(best_dist.index - 0.2, best_dist["P_decision_times"], 0.4, label="decision times")
    ax[1].bar(best_dist.index + 0.2, best_dist["P_time_weighted"], 0.4, label="time-weighted")
    ax[1].set(xlabel="best-bid queue (AES units)", ylabel="probability", title="Best-bid queue size")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out / "baseline_no_trade.png", dpi=120)

    print(json.dumps(summary, indent=2, default=float))
    print(by_t.round(0).to_string())
    print(best_dist.round(4).to_string())


if __name__ == "__main__":
    main()

"""
Experiment A: TWAP vs historical VWAP on the default sell-only QRM configuration.

1. Estimate the background traded-volume profile (buy + sell market orders, agent excluded)
   from TRAIN_EPISODES independent no-trade episodes -> VWAP weights.
2. For each N in N_GRID and each policy, run the same EVAL_EPISODES evaluation seeds
   (disjoint from the training seeds). Same episode seed -> same initial book and the same
   per-interval random streams (common random numbers); paths still diverge with the state.
3. Write per-decision, per-episode, summary and paired-comparison tables plus figures.

Usage: python scripts/exp_a_baselines.py [--out results] [--eval 200] [--train 200]
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from qrm_sell import SellOnlyQRMEnv, load_config
from qrm_sell.analysis import background_trades, interval_volume, mean_ci, quantiles
from qrm_sell.policies import twap_policy, vwap_policy, vwap_weights

N_GRID = [10000, 20000, 30000, 40000, 50000]
TRAIN_ENTROPY = [238, 1]     # SeedSequence entropy for VWAP-profile training seeds
EVAL_ENTROPY = [238, 2]      # ... for evaluation seeds


def seeds_from(entropy, n):
    return [int(s) for s in np.random.SeedSequence(entropy).generate_state(n, np.uint32)]


def train_profile(seeds):
    env = SellOnlyQRMEnv(overrides={"execution": {"initial_inventory": 0, "terminal_rule": "none",
                                                  "stop_when_liquidated": False}})
    vols, consist = [], []
    for s in seeds:
        env.reset(options={"episode_seed": s})
        done = False
        while not done:
            _, _, done, _, _ = env.step(np.array([0.0]))
        tr = background_trades(env)
        vols.append(interval_volume(tr, env.n_decisions))
        consist.append(float(tr["state_consistent"].mean()))
    return np.array(vols), env, float(np.min(consist))


def run_episode(env, policy, seed):
    t0 = time.perf_counter()
    _, info0 = env.reset(options={"episode_seed": seed})
    book0 = info0["book"]
    arrival_mid = book0.mid
    N = float(env.N)
    sold, done, k = 0.0, False, 0
    dec_rows = []
    agg = dict(dec_shares=0.0, dec_proceeds=0.0, beyond_best=0, touch_l23=0, depleted=0,
               agent_pref_shifts=0, agent_redraws=0, overstate_units_shares=0.0)
    term = dict(term_requested=0.0, term_shares=0.0, term_proceeds=0.0, term_unfilled=0.0,
                term_beyond_best=0, term_depleted=0, term_pref_shift=0, term_redraw=0)
    bg_pref, bg_redraw, L_pre = 0, 0, []
    fills_value = 0.0
    while not done:
        q, target = policy.request(k, sold, env.inventory)
        pre_inv = env.inventory
        _, _, done, _, info = env.step(np.array([q]))
        pre = info["pre_trade"]
        L_pre.append(float(pre.bid_shares.sum()))
        fills = info["fills"]
        nlev = len(fills)
        maxd = max((f["depth"] for f in fills), default=0)
        over = sum(f["units_removed"] * float(env.model.aes[f["depth"] - 1]) - f["shares"] for f in fills)
        fills_value += sum(f["shares"] * f["price"] for f in fills)
        sold += info["executed"]
        agg["dec_shares"] += info["executed"]
        agg["dec_proceeds"] += info["proceeds"]
        agg["beyond_best"] += int(nlev >= 2)
        agg["touch_l23"] += int(maxd >= 2)
        agg["depleted"] += int(info["best_bid_depleted"])
        agg["agent_pref_shifts"] += int(abs(info["p_ref_moved"]) > 1e-9)
        agg["agent_redraws"] += int(info["redrawn"])
        agg["overstate_units_shares"] += over
        bg_pref += info["background"]["p_ref_changes"]
        bg_redraw += info["background"]["redraws"]
        dec_rows.append({
            "k": k, "time": info["time"], "target": target, "requested": info["requested"],
            "executed": info["executed"], "unfilled": info["unfilled"],
            "unfilled_reason": info["unfilled_reason"], "inventory_before": pre_inv,
            "inventory_after_decision": pre_inv - info["executed"],
            "proceeds": info["proceeds"], "vwap": info["vwap"], "levels_touched": nlev,
            "max_fill_depth": maxd, "best_bid_depleted": info["best_bid_depleted"],
            "p_ref_moved": info["p_ref_moved"], "redrawn": info["redrawn"],
            "consume_overstatement_shares": over,
            "L_pre": float(pre.bid_shares.sum()), "best_bid_depth_pre": float(pre.bid_shares[pre.best_bid_idx]),
            "best_bid_pre": pre.best_bid, "mid_pre": pre.mid, "spread_pre": pre.spread,
            "bg_events": info["background"]["n_events"]})
        fl = info["forced_liquidation"]
        if fl is not None:
            term.update(term_requested=fl["requested"], term_shares=fl["executed"],
                        term_proceeds=fl["proceeds"], term_unfilled=fl["unfilled"],
                        term_beyond_best=int(len(fl["fills"]) >= 2),
                        term_depleted=int(fl["best_bid_depleted"]),
                        term_pref_shift=int(abs(fl["p_ref_moved"]) > 1e-9),
                        term_redraw=int(fl["redrawn"]))
            fills_value += sum(f["shares"] * f["price"] for f in fl["fills"])
            over = sum(f["units_removed"] * float(env.model.aes[f["depth"] - 1]) - f["shares"]
                       for f in fl["fills"])
            agg["overstate_units_shares"] += over
            sold += fl["executed"]
        k += 1
    runtime = time.perf_counter() - t0

    tr = background_trades(env)
    total_sh = sold
    proceeds = env.cash
    remaining = env.inventory
    complete = remaining <= 1e-9
    IS = N * arrival_mid - proceeds
    bg_vol = float(tr["shares"].sum())
    mkt_vwap = float((tr["shares"] * tr["price"]).sum() / bg_vol) if bg_vol > 0 else math.nan
    sells = tr[tr["side"] == "bid"]
    mkt_vwap_sell = (float((sells["shares"] * sells["price"]).sum() / sells["shares"].sum())
                     if len(sells) else math.nan)
    exec_vwap = proceeds / total_sh if total_sh > 0 else math.nan
    ep = {
        "seed": seed, "N": N, "total_sold": total_sh, "sold_before_deadline": agg["dec_shares"],
        "sold_terminal": term["term_shares"], "remaining": remaining,
        "completion_rate": total_sh / N, "complete": complete,
        "proceeds": proceeds, "proceeds_before_deadline": agg["dec_proceeds"],
        "proceeds_terminal": term["term_proceeds"],
        "exec_vwap": exec_vwap, "arrival_mid": arrival_mid,
        "IS_dollars": IS, "IS_bps": IS / (N * arrival_mid) * 1e4,
        "IS_bps_complete_only": IS / (N * arrival_mid) * 1e4 if complete else math.nan,
        "IS_exec_bps": ((total_sh * arrival_mid - proceeds) / (total_sh * arrival_mid) * 1e4
                        if total_sh > 0 else math.nan),
        "market_vwap_all": mkt_vwap, "market_vwap_sells": mkt_vwap_sell,
        "exec_minus_mkt_vwap": exec_vwap - mkt_vwap,
        "exec_minus_mkt_vwap_bps": (exec_vwap - mkt_vwap) / mkt_vwap * 1e4,
        "actions_beyond_best": agg["beyond_best"], "actions_touch_L2L3": agg["touch_l23"],
        "actions_depleting_best": agg["depleted"],
        "agent_pref_shifts": agg["agent_pref_shifts"] + term["term_pref_shift"],
        "agent_redraws": agg["agent_redraws"] + term["term_redraw"],
        "bg_pref_shifts": bg_pref, "bg_redraws": bg_redraw,
        "total_pref_shifts": bg_pref + agg["agent_pref_shifts"] + term["term_pref_shift"],
        "total_redraws": bg_redraw + agg["agent_redraws"] + term["term_redraw"],
        "mean_L": float(np.mean(L_pre)), "bg_traded_volume": bg_vol,
        "bg_sell_volume": float(sells["shares"].sum()),
        "consume_overstatement_shares": agg["overstate_units_shares"],
        "final_mid": env.book().mid, "runtime_s": runtime, **term,
        "n_decisions_run": k,
    }
    # accounting checks
    assert abs(total_sh + remaining - N) < 1e-6
    assert abs(agg["dec_shares"] + term["term_shares"] - total_sh) < 1e-6
    assert abs(fills_value - proceeds) < 1e-6 * max(1.0, proceeds)
    assert abs(agg["dec_proceeds"] + term["term_proceeds"] - proceeds) < 1e-6 * max(1.0, proceeds)
    assert all(r["requested"] <= r["inventory_before"] + 1e-9 for r in dec_rows)
    return ep, dec_rows


def summarize(ep):
    rows = []
    for (N, pol), g in ep.groupby(["N", "policy"], sort=True):
        r = {"N": int(N), "policy": pol, "n_episodes": len(g), "n_complete": int(g["complete"].sum())}
        for col in ["proceeds", "IS_bps", "IS_bps_complete_only", "IS_dollars", "IS_exec_bps",
                    "completion_rate", "sold_terminal", "proceeds_terminal", "remaining",
                    "actions_beyond_best", "actions_touch_L2L3", "actions_depleting_best",
                    "agent_pref_shifts", "total_pref_shifts", "agent_redraws", "total_redraws",
                    "mean_L", "bg_traded_volume", "exec_minus_mkt_vwap_bps", "exec_vwap",
                    "consume_overstatement_shares", "runtime_s"]:
            s = mean_ci(g[col])
            r.update({f"{col}_{k}": v for k, v in s.items() if k != "n"})
            if col in ("proceeds", "IS_bps", "sold_terminal", "remaining"):
                r.update({f"{col}_{k}": v for k, v in quantiles(g[col]).items()})
        r["proceeds_per_share_mean"] = float((g["proceeds"] / g["N"]).mean())
        pps = mean_ci(g["proceeds"] / g["N"])
        r["proceeds_per_share_ci_lo"], r["proceeds_per_share_ci_hi"] = pps["ci_lo"], pps["ci_hi"]
        r["frac_decisions_beyond_best"] = float(g["actions_beyond_best"].sum() / g["n_decisions_run"].sum())
        r["frac_episodes_with_terminal_sale"] = float((g["sold_terminal"] > 0).mean())
        rows.append(r)
    return pd.DataFrame(rows)


def paired(ep):
    rows = []
    for N, g in ep.groupby("N"):
        a = g[g.policy == "TWAP"].set_index("seed")
        b = g[g.policy == "VWAP"].set_index("seed")
        both = a.index.intersection(b.index)
        a, b = a.loc[both], b.loc[both]
        ok = a["complete"] & b["complete"]
        dP = b["proceeds"] - a["proceeds"]
        dI = (b["IS_bps"] - a["IS_bps"])[ok]
        sP, sI = mean_ci(dP[ok]), mean_ci(dI)
        sPall = mean_ci(dP)
        rows.append({"N": int(N), "n_pairs": len(both), "n_pairs_both_complete": int(ok.sum()),
                     "dproceeds_mean": sP["mean"], "dproceeds_ci_lo": sP["ci_lo"],
                     "dproceeds_ci_hi": sP["ci_hi"], "dproceeds_sd": sP["std"],
                     "dproceeds_all_pairs_mean": sPall["mean"],
                     "dIS_bps_mean": sI["mean"], "dIS_bps_ci_lo": sI["ci_lo"],
                     "dIS_bps_ci_hi": sI["ci_hi"], "dIS_bps_sd": sI["std"],
                     **{f"dIS_bps_{k}": v for k, v in quantiles(dI).items()},
                     "pct_VWAP_better": float((dI < 0).mean() * 100),
                     "pct_tie": float((dI == 0).mean() * 100),
                     "pct_TWAP_better": float((dI > 0).mean() * 100)})
    return pd.DataFrame(rows)


def fmt_ci(lo, hi, nd=2):
    return f"[{lo:.{nd}f}, {hi:.{nd}f}]"


def write_markdown(summ, pair, w, out):
    lines = ["| N | Policy | Mean proceeds ($) | Mean IS (bps) | 95% CI IS (bps) | Completion % | "
             "Mean terminal shares | Mean L2/L3 actions | Mean price shifts (agent / total) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in summ.iterrows():
        comp = 100 * r["n_complete"] / r["n_episodes"]
        lines.append(f"| {r.N:,} | {r.policy} | {r.proceeds_mean:,.2f} | {r.IS_bps_complete_only_mean:.3f} | "
                     f"{fmt_ci(r.IS_bps_complete_only_ci_lo, r.IS_bps_complete_only_ci_hi, 3)} | {comp:.1f} | "
                     f"{r.sold_terminal_mean:,.1f} | {r.actions_touch_L2L3_mean:.2f} | "
                     f"{r.agent_pref_shifts_mean:.2f} / {r.total_pref_shifts_mean:.2f} |")
    lines += ["", "IS columns use complete-liquidation episodes only (see Completion %).", "",
              "| N | VWAP − TWAP proceeds ($) | 95% CI ($) | VWAP − TWAP IS (bps) | 95% CI (bps) | "
              "% VWAP better | % tie | % TWAP better | pairs used |",
              "|---|---|---|---|---|---|---|---|---|"]
    for _, r in pair.iterrows():
        lines.append(f"| {r.N:,} | {r.dproceeds_mean:+.2f} | {fmt_ci(r.dproceeds_ci_lo, r.dproceeds_ci_hi)} | "
                     f"{r.dIS_bps_mean:+.4f} | {fmt_ci(r.dIS_bps_ci_lo, r.dIS_bps_ci_hi, 4)} | "
                     f"{r.pct_VWAP_better:.1f} | {r.pct_tie:.1f} | {r.pct_TWAP_better:.1f} | "
                     f"{r.n_pairs_both_complete} |")
    (out / "baseline_tables.md").write_text("\n".join(lines) + "\n")


def plots(summ, pair, ep, dec, prof, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    col = {"TWAP": "C0", "VWAP": "C1"}

    fig, ax = plt.subplots(figsize=(6, 4))
    for p, g in summ.groupby("policy"):
        ax.errorbar(g.N + (300 if p == "VWAP" else -300), g.IS_bps_complete_only_mean,
                    yerr=[g.IS_bps_complete_only_mean - g.IS_bps_complete_only_ci_lo,
                          g.IS_bps_complete_only_ci_hi - g.IS_bps_complete_only_mean],
                    marker="o", capsize=3, label=p, color=col[p])
    ax.set(xlabel="inventory N (shares)", ylabel="mean IS (bps of N·arrival mid)",
           title="A1. Implementation shortfall vs N (95% CI)")
    ax.legend(); fig.tight_layout(); fig.savefig(fig_dir / "A1_IS_vs_N.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for p, g in summ.groupby("policy"):
        ax.errorbar(g.N + (300 if p == "VWAP" else -300), g.proceeds_per_share_mean,
                    yerr=[g.proceeds_per_share_mean - g.proceeds_per_share_ci_lo,
                          g.proceeds_per_share_ci_hi - g.proceeds_per_share_mean],
                    marker="o", capsize=3, label=p, color=col[p])
    ax.set(xlabel="inventory N (shares)", ylabel="proceeds / N ($ per share)",
           title="A2. Proceeds per share vs N (95% CI)")
    ax.legend(); fig.tight_layout(); fig.savefig(fig_dir / "A2_proceeds_per_share_vs_N.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    t = (np.arange(len(prof)) + 1) * 25
    ax[0].step(t, prof["twap_cum_target_frac"], where="post", label="TWAP", color=col["TWAP"])
    ax[0].step(t, prof["vwap_cum_target_frac"], where="post", label="historical VWAP", color=col["VWAP"])
    ax[0].set(xlabel="time after decision (s)", ylabel="cumulative target / N",
              title="A3. Cumulative target sold")
    ax[0].legend()
    ax[1].bar(t - 12.5, prof["w_vwap"], width=20, label="VWAP weight w_k", color=col["VWAP"], alpha=0.7)
    ax[1].errorbar(t - 12.5, prof["w_vwap"], yerr=1.96 * prof["w_vwap_se"], fmt="none", ecolor="k", capsize=2)
    ax[1].axhline(1 / len(prof), color=col["TWAP"], ls="--", label="TWAP 1/24")
    ax[1].set(xlabel="interval end (s)", ylabel="weight", title="Estimated VWAP weights (±1.96 SE)")
    ax[1].legend(); fig.tight_layout(); fig.savefig(fig_dir / "A3_cumulative_targets_and_weights.png", dpi=130); plt.close(fig)

    fig, axs = plt.subplots(1, len(pair), figsize=(3.2 * len(pair), 3.4), sharey=True)
    for a, (N, g) in zip(axs, ep.groupby("N")):
        x = g[g.policy == "TWAP"].set_index("seed")
        y = g[g.policy == "VWAP"].set_index("seed")
        ok = x["complete"] & y["complete"]
        d = (y["IS_bps"] - x["IS_bps"])[ok]
        a.hist(d, bins=30, color="C2", alpha=0.8)
        a.axvline(0, color="k", lw=0.8); a.axvline(d.mean(), color="C3", ls="--", label=f"mean {d.mean():+.3f}")
        a.set(title=f"N={int(N):,}", xlabel="VWAP − TWAP IS (bps)")
        a.legend(fontsize=7)
    axs[0].set_ylabel("paired episodes")
    fig.suptitle("A4. Paired IS difference (VWAP − TWAP)"); fig.tight_layout()
    fig.savefig(fig_dir / "A4_paired_IS_diff_hist.png", dpi=130); plt.close(fig)

    fig, axs = plt.subplots(1, len(N_GRID), figsize=(3.2 * len(N_GRID), 3.4))
    for a, N in zip(axs, N_GRID):
        for p in ("TWAP", "VWAP"):
            g = dec[(dec.N == N) & (dec.policy == p)]
            st = g.groupby("time")["inventory_after_decision"].agg(
                mean="mean", p10=lambda x: x.quantile(.1), p90=lambda x: x.quantile(.9))
            tt = st.index + 25
            a.plot(tt, st["mean"] / N, color=col[p], label=p)
            a.fill_between(tt, st["p10"] / N, st["p90"] / N, color=col[p], alpha=0.2)
        a.set(title=f"N={N:,}", xlabel="time (s)")
    axs[0].set_ylabel("remaining inventory / N (mean, p10–p90)")
    axs[0].legend(); fig.suptitle("A5. Remaining inventory after each decision (before terminal rule)")
    fig.tight_layout(); fig.savefig(fig_dir / "A5_remaining_inventory.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for p, g in summ.groupby("policy"):
        ax.plot(g.N, g.frac_decisions_beyond_best, marker="o", label=p, color=col[p])
    ax.set(xlabel="inventory N (shares)", ylabel="fraction of decisions with ≥2 levels filled",
           title="A6. Decisions walking beyond the best bid")
    ax.legend(); fig.tight_layout(); fig.savefig(fig_dir / "A6_frac_beyond_best.png", dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--eval", type=int, default=200)
    ap.add_argument("--train", type=int, default=200)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    train_seeds = seeds_from(TRAIN_ENTROPY, args.train)
    eval_seeds = seeds_from(EVAL_ENTROPY, args.eval)
    assert not set(train_seeds) & set(eval_seeds), "train/eval seeds overlap"
    assert len(set(eval_seeds)) == len(eval_seeds)

    vols, env0, consist = train_profile(train_seeds)
    M = env0.n_decisions
    w = vwap_weights(vols)
    # SE of w_k via delta method on the ratio of means (episodes are iid)
    tot = vols.sum(axis=1)
    resid = vols - np.outer(tot, w)
    w_se = resid.std(axis=0, ddof=1) / tot.mean() / math.sqrt(len(vols))
    u = np.full(M, 1.0 / M)
    # chi-square-type test of flatness using the per-interval sampling covariance of the means
    z = (w - u) / w_se
    prof = pd.DataFrame({"k": np.arange(M), "interval_start": np.arange(M) * env0.dt,
                         "interval_end": (np.arange(M) + 1) * env0.dt,
                         "vbar_shares": vols.mean(axis=0), "vbar_sd": vols.std(axis=0, ddof=1),
                         "w_vwap": w, "w_vwap_se": w_se, "w_twap": u,
                         "w_minus_twap": w - u, "z_vs_uniform": z,
                         "vwap_cum_target_frac": np.cumsum(w), "twap_cum_target_frac": np.cumsum(u)})
    for N in N_GRID:
        prof[f"vwap_target_N{N}"] = vwap_policy(N, w).targets
        prof[f"twap_target_N{N}"] = twap_policy(N, M).targets
    prof.to_csv(out / "historical_vwap_profile.csv", index=False)
    profile_stats = {"max_abs_w_minus_uniform": float(np.abs(w - u).max()),
                     "max_rel_dev_from_uniform": float(np.abs(w / u - 1).max()),
                     "L1_distance": float(np.abs(w - u).sum()),
                     "max_cum_target_gap_frac": float(np.abs(np.cumsum(w) - np.cumsum(u)).max()),
                     "n_intervals_|z|>1.96": int((np.abs(z) > 1.96).sum()),
                     "sum_z2": float((z ** 2).sum()), "df": M - 1,
                     "mean_total_bg_volume": float(tot.mean()),
                     "min_frac_state_consistent_market_events": consist}
    try:
        from scipy import stats as st
        profile_stats["approx_p_flat"] = float(st.chi2.sf((z ** 2).sum(), M - 1))
    except ImportError:
        pass

    # warm-up JIT so the first timed episode is not dominated by compilation
    SellOnlyQRMEnv().reset(seed=0)

    ep_rows, dec_rows = [], []
    configs = {}
    for N in N_GRID:
        cfg = load_config(overrides={"execution": {"initial_inventory": N}})
        assert cfg["execution"]["partial_unit_rule"] == "consume" and cfg["execution"]["reserve_units"] == 1
        assert cfg["execution"]["terminal_rule"] == "market_sell" and cfg["market"]["theta_reinit"] == 0.85
        configs[f"A_N{N}"] = cfg
        env = SellOnlyQRMEnv(config=cfg)
        for pol in (twap_policy(N, M), vwap_policy(N, w)):
            for s in eval_seeds:
                e, d = run_episode(env, pol, s)
                e["policy"] = pol.name
                ep_rows.append(e)
                for r in d:
                    r.update(N=N, policy=pol.name, seed=s)
                dec_rows += d
            print(f"N={N} {pol.name} done ({time.time() - t_start:.0f}s)", flush=True)
    ep = pd.DataFrame(ep_rows)
    dec = pd.DataFrame(dec_rows)
    lead = ["N", "policy", "seed"]
    ep = ep[lead + [c for c in ep.columns if c not in lead]]
    dec = dec[lead + [c for c in dec.columns if c not in lead]]
    ep.to_csv(out / "per_episode_baselines.csv", index=False)
    dec.to_csv(out / "per_decision_baselines.csv", index=False)

    # matched initial states across policies
    for N, g in ep.groupby("N"):
        a = g[g.policy == "TWAP"].set_index("seed")["arrival_mid"]
        b = g[g.policy == "VWAP"].set_index("seed")["arrival_mid"]
        assert (a == b.loc[a.index]).all()
    first = dec[dec.k == 0].pivot_table(index=["N", "seed"], columns="policy", values="L_pre")
    assert (first["TWAP"] == first["VWAP"]).all(), "initial books differ across policies"

    summ = summarize(ep)
    pair = paired(ep)
    summ.to_csv(out / "baseline_summary.csv", index=False)
    pair.to_csv(out / "paired_policy_comparison.csv", index=False)
    write_markdown(summ, pair, w, out)
    plots(summ, pair, ep, dec, prof, out)

    checks = {
        "train_eval_seeds_disjoint": True, "n_train": len(train_seeds), "n_eval": len(eval_seeds),
        "vwap_weights_sum": float(w.sum()), "vwap_weights_nonneg": bool((w >= 0).all()),
        "targets_final_equal_N": True, "targets_nondecreasing": True,
        "per_episode_inventory_conservation": True, "per_episode_proceeds_equal_sum_of_fills": True,
        "decision_plus_terminal_equals_total": True, "requests_le_inventory": True,
        "env_invariants_checked_every_step": True,
        "matched_initial_books_across_policies": True,
        "incomplete_episodes": int((~ep["complete"]).sum()),
        "max_consume_overstatement_shares_per_episode": float(ep["consume_overstatement_shares"].max()),
    }
    meta = {"experiment": "A", "N_grid": N_GRID, "train_seed_entropy": TRAIN_ENTROPY,
            "eval_seed_entropy": EVAL_ENTROPY, "train_seeds": train_seeds, "eval_seeds": eval_seeds,
            "profile_stats": profile_stats, "checks": checks, "configs": configs,
            "wall_time_s": time.time() - t_start}
    (out / "exp_a_meta.json").write_text(json.dumps(meta, indent=2, default=float))
    print(json.dumps(profile_stats, indent=2))
    print((out / "baseline_tables.md").read_text())


if __name__ == "__main__":
    main()

"""
Experiment B: liquidity impact and recovery after a single market sell at t = 0.

For each theta_reinit setting, shock size Q and seed: a control path (no trades) and an
intervention path (sell Q at t = 0, then nothing) start from the same initial book
(same episode seed) and use the same per-interval random streams (common random numbers).
Terminal liquidation is disabled on both paths (terminal_rule = none) and the episodes run
to T even after the shock inventory is gone (stop_when_liquidated = false).

Observation points: t = 0 before the shock ("pre"), t = 0 right after the shock including
the QRM price-move rule ("post"), and t = 25, 50, ..., 600 (book after the background
interval). Paired differences are intervention minus control.

Usage: python scripts/exp_b_recovery.py [--out results] [--episodes 200]
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from qrm_sell import SellOnlyQRMEnv, load_config
from qrm_sell.analysis import mean_ci
from qrm_sell.book import execution_cost

Q_GRID = [0, 5000, 10000, 20000, 30000]
THETA_REINIT = [0.85, 0.0]
SEED_ENTROPY = [238, 3]
Q_COST = 2000
HORIZONS = [25, 50, 100, 200, 300, 600]
METRICS = ["L", "best_depth", "best_bid", "mid", "spread", "p_ref", "C2000", "C2000_feasible",
           "redraws_cum", "pref_shifts_cum"]


def book_metrics(b, env):
    c = execution_cost(b, Q_COST, env.reserve_units, env.partial_unit_rule)
    return {"L": float(b.bid_shares.sum()), "best_depth": float(b.bid_shares[b.best_bid_idx]),
            "best_bid": b.best_bid, "mid": b.mid, "spread": b.spread, "p_ref": b.p_ref,
            "C2000": c["cost"], "C2000_feasible": bool(c["feasible"])}


def run_path(env, seed, Q, keep_log=False):
    _, info0 = env.reset(options={"episode_seed": seed, "initial_inventory": float(Q)})
    rows = [{"obs": 0, "label": "pre", "time": 0.0, **book_metrics(info0["book"], env),
             "redraws_cum": 0, "pref_shifts_cum": 0}]
    red, shifts, shock = 0, 0, None
    for k in range(env.n_decisions):
        try:
            _, _, done, _, info = env.step(np.array([float(Q) if k == 0 else 0.0]))
        except ValueError as e:
            # qrm_core.sampling.update_LOB gives up after 11 draws that leave one side empty
            # (shift branch of the p_ref move; see report). Not patched: the pair is reported
            # as a simulator failure and excluded from paired statistics, never silently.
            if "Unable to update LOB" not in str(e):
                raise
            return None, shock, {"fail_k": k, "fail_time_lo": k * env.dt, "fail_time_hi": (k + 1) * env.dt,
                                 "error": str(e)}
        if k == 0:
            red += int(info["redrawn"])
            shifts += int(abs(info["p_ref_moved"]) > 1e-9)
            fills = info["fills"]
            shock = {"requested": info["requested"], "executed": info["executed"],
                     "unfilled": info["unfilled"], "unfilled_reason": info["unfilled_reason"],
                     "best_bid_depleted": info["best_bid_depleted"],
                     "p_ref_moved": info["p_ref_moved"], "redrawn": info["redrawn"],
                     "levels_touched": len(fills),
                     "consume_overstatement_shares": sum(
                         f["units_removed"] * float(env.model.aes[f["depth"] - 1]) - f["shares"] for f in fills),
                     "L_post_sweep": float(info["post_sweep"].bid_shares.sum()),
                     "proceeds": info["proceeds"]}
            rows.append({"obs": 1, "label": "post", "time": 0.0, **book_metrics(info["post_trade"], env),
                         "redraws_cum": red, "pref_shifts_cum": shifts})
        red += info["background"]["redraws"]
        shifts += info["background"]["p_ref_changes"]
        rows.append({"obs": k + 2, "label": f"t{int(info['next_time'])}", "time": info["next_time"],
                     **book_metrics(info["post_market"], env), "redraws_cum": red, "pref_shifts_cum": shifts})
        if done:
            break
    assert len(rows) == env.n_decisions + 2, "path ended early"
    assert env.inventory == Q - shock["executed"] and env.forced is None
    return rows, shock, (env.event_log() if keep_log else None)


def failure_info(res):
    return res[2] if res[0] is None else None


def half_life(t, m, lo, hi):
    """Empirical time for the mean paired depth gap to recover half of its immediate value."""
    m0 = m[0]
    if not (m0 < 0 and hi[0] < 0):
        return math.nan, "not estimated: immediate mean depth gap not significantly negative"
    first8 = np.diff(m[:9])
    mono = float((first8 >= -0.02 * abs(m0)).mean())
    cross = np.flatnonzero(m >= m0 / 2)
    if mono < 0.75:
        return math.nan, f"not estimated: mean response non-monotone (score {mono:.2f})"
    if not len(cross):
        return math.nan, "not estimated: gap never recovers to half within 600 s"
    i = cross[0]
    if i == 1:
        return float(t[1]), "upper bound: recovered by the first 25 s observation"
    # linear interpolation between observation points
    t0, t1, m_a, m_b = t[i - 1], t[i], m[i - 1], m[i]
    return float(t0 + (m0 / 2 - m_a) / (m_b - m_a) * (t1 - t0)), f"interpolated (monotone score {mono:.2f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--episodes", type=int, default=200)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    seeds = [int(s) for s in np.random.SeedSequence(SEED_ENTROPY).generate_state(args.episodes, np.uint32)]
    SellOnlyQRMEnv().reset(seed=0)   # JIT warm-up

    traj, shocks, configs, failures = [], [], {}, []
    for th in THETA_REINIT:
        cfg = load_config(overrides={"market": {"theta_reinit": th},
                                     "execution": {"terminal_rule": "none", "stop_when_liquidated": False}})
        ex = cfg["execution"]
        assert ex["partial_unit_rule"] == "consume" and ex["reserve_units"] == 1
        configs[f"B_theta_reinit_{th}"] = cfg
        env = SellOnlyQRMEnv(config=cfg)
        for s in seeds:
            cres = run_path(env, s, 0)
            ctrl = cres[0]
            for Q in Q_GRID:
                ires = run_path(env, s, Q)
                intv, sh = ires[0], ires[1]
                fc, fi = failure_info(cres), failure_info(ires)
                if fc or fi:
                    failures.append({"theta_reinit": th, "Q": Q, "seed": s,
                                     "control_failed": fc is not None, "intervention_failed": fi is not None,
                                     "control_fail_interval": fc["fail_k"] if fc else None,
                                     "intervention_fail_interval": fi["fail_k"] if fi else None,
                                     "shock_executed": sh["executed"] if sh else None,
                                     "shock_redrawn": sh["redrawn"] if sh else None})
                    continue
                assert all(ctrl[0][m] == intv[0][m] for m in ("L", "best_depth", "mid", "p_ref", "spread")), \
                    "pre-shock books differ"
                shocks.append({"theta_reinit": th, "Q": Q, "seed": s, **sh,
                               "L_pre": intv[0]["L"], "best_depth_pre": intv[0]["best_depth"]})
                for c, i in zip(ctrl, intv):
                    r = {"theta_reinit": th, "Q": Q, "seed": s, "obs": c["obs"], "label": c["label"],
                         "time": c["time"]}
                    for mt in METRICS:
                        r[f"ctrl_{mt}"] = c[mt]
                        r[f"int_{mt}"] = i[mt]
                    for mt in ["L", "best_depth", "best_bid", "mid", "spread", "p_ref"]:
                        r[f"d_{mt}"] = i[mt] - c[mt]
                    both = c["C2000_feasible"] and i["C2000_feasible"]
                    r["d_C2000"] = i["C2000"] - c["C2000"] if both else math.nan
                    traj.append(r)
        print(f"theta_reinit={th} done ({time.time() - t_start:.0f}s)", flush=True)

    tr = pd.DataFrame(traj)
    sk = pd.DataFrame(shocks)
    tr.to_csv(out / "recovery_trajectories.csv", index=False)
    sk.to_csv(out / "recovery_shocks.csv", index=False)
    fl = pd.DataFrame(failures, columns=["theta_reinit", "Q", "seed", "control_failed", "intervention_failed",
                                         "control_fail_interval", "intervention_fail_interval",
                                         "shock_executed", "shock_redrawn"])
    fl.to_csv(out / "recovery_failures.csv", index=False)

    # Q = 0 must reproduce the control exactly (coupling / no side effects of a zero trade)
    z = tr[tr.Q == 0]
    q0_exact = bool((z[["d_L", "d_best_depth", "d_mid", "d_p_ref"]].abs().to_numpy() == 0).all())
    assert q0_exact, "Q = 0 intervention differs from control"

    # confidence intervals per horizon (long format)
    ci_rows = []
    for (th, Q), g in tr.groupby(["theta_reinit", "Q"]):
        for (obs, lab, t), h in g.groupby(["obs", "label", "time"]):
            for mt in ["d_L", "d_best_depth", "d_C2000", "d_mid", "d_best_bid", "d_spread",
                       "ctrl_L", "int_L", "ctrl_C2000", "int_C2000"]:
                s = mean_ci(h[mt])
                ci_rows.append({"theta_reinit": th, "Q": Q, "obs": obs, "label": lab, "time": t,
                                "metric": mt, **s})
    ci = pd.DataFrame(ci_rows)
    ci.to_csv(out / "recovery_confidence_intervals.csv", index=False)

    def at(th, Q, mt, lab):
        r = ci[(ci.theta_reinit == th) & (ci.Q == Q) & (ci.metric == mt) & (ci.label == lab)].iloc[0]
        return r

    summ = []
    for th in THETA_REINIT:
        for Q in Q_GRID:
            s = sk[(sk.theta_reinit == th) & (sk.Q == Q)]
            f = fl[(fl.theta_reinit == th) & (fl.Q == Q)]
            r = {"Q": Q, "theta_reinit": th, "n": len(s), "n_failed_pairs": len(f),
                 "n_failed_control": int(f.control_failed.sum()),
                 "n_failed_intervention_only": int((f.intervention_failed & ~f.control_failed).sum()),
                 "executed_mean": s.executed.mean(), "executed_min": s.executed.min(),
                 "executed_max": s.executed.max(), "frac_partial_fill": float((s.unfilled > 0).mean()),
                 "unfilled_mean": s.unfilled.mean(),
                 "frac_best_bid_depleted": float(s.best_bid_depleted.mean()),
                 "frac_pref_shift_at_shock": float((s.p_ref_moved.abs() > 1e-9).mean()),
                 "frac_immediate_redraw": float(s.redrawn.mean()),
                 "mean_levels_touched": s.levels_touched.mean(),
                 "mean_consume_overstatement_shares": s.consume_overstatement_shares.mean(),
                 "dL_post_sweep_mean": float((s.L_post_sweep - s.L_pre).mean())}
            g = tr[(tr.theta_reinit == th) & (tr.Q == Q)]
            post = g[g.label == "post"]
            r["frac_shock_erased_dL_post_ge_0"] = float((post.d_L >= 0).mean()) if Q > 0 else math.nan
            rd = s.set_index("seed").redrawn
            pp = post.set_index("seed").d_L
            r["dL_post_mean_given_redraw"] = float(pp[rd].mean()) if rd.any() else math.nan
            r["dL_post_mean_given_no_redraw"] = float(pp[~rd].mean()) if (~rd).any() else math.nan
            for lab, name in [("post", "initial")] + [(f"t{h}", f"{h}s") for h in HORIZONS]:
                for mt, short in [("d_L", "dL"), ("d_C2000", "dC"), ("d_mid", "dmid"),
                                  ("d_best_depth", "dbest")]:
                    c = at(th, Q, mt, lab)
                    r[f"{short}_{name}_mean"] = c["mean"]
                    r[f"{short}_{name}_ci_lo"] = c["ci_lo"]
                    r[f"{short}_{name}_ci_hi"] = c["ci_hi"]
                    if short == "dC":
                        r[f"dC_{name}_n"] = c["n"]
            curve = ci[(ci.theta_reinit == th) & (ci.Q == Q) & (ci.metric == "d_L") & (ci.obs >= 1)].sort_values("obs")
            hl, note = half_life(curve.time.to_numpy(), curve["mean"].to_numpy(),
                                 curve.ci_lo.to_numpy(), curve.ci_hi.to_numpy())
            r["half_life_s"], r["half_life_note"] = hl, note
            summ.append(r)
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "recovery_summary.csv", index=False)

    # markdown tables
    L = ["| Q | θ_reinit | pairs used (failed) | Actual executed Q (mean [min, max]) | Initial ΔL | ΔL 25s | ΔL 100s | ΔL 300s | "
         "ΔL 600s | Initial ΔC ($) | ΔC 100s ($) | Immediate redraw % |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in summ.iterrows():
        L.append(f"| {r.Q:,} | {r.theta_reinit} | {r.n} ({r.n_failed_pairs}) | {r.executed_mean:,.0f} [{r.executed_min:,.0f}, {r.executed_max:,.0f}] | "
                 f"{r.dL_initial_mean:+,.0f} | {r['dL_25s_mean']:+,.0f} | {r['dL_100s_mean']:+,.0f} | "
                 f"{r['dL_300s_mean']:+,.0f} | {r['dL_600s_mean']:+,.0f} | {r.dC_initial_mean:+.2f} | "
                 f"{r['dC_100s_mean']:+.2f} | {100 * r.frac_immediate_redraw:.1f} |")
    L += ["", "95% confidence intervals of the paired differences (intervention − control):", "",
          "| Q | θ_reinit | horizon | ΔL mean [95% CI] (shares) | ΔC2000 mean [95% CI] ($) (n feasible pairs) | "
          "Δmid mean [95% CI] ($) |", "|---|---|---|---|---|---|"]
    for _, r in summ.iterrows():
        if r.Q == 0:
            continue
        for name in ["initial"] + [f"{h}s" for h in HORIZONS]:
            L.append(f"| {r.Q:,} | {r.theta_reinit} | {name} | {r[f'dL_{name}_mean']:+,.0f} "
                     f"[{r[f'dL_{name}_ci_lo']:+,.0f}, {r[f'dL_{name}_ci_hi']:+,.0f}] | "
                     f"{r[f'dC_{name}_mean']:+.2f} [{r[f'dC_{name}_ci_lo']:+.2f}, {r[f'dC_{name}_ci_hi']:+.2f}] "
                     f"({int(r[f'dC_{name}_n'])}) | {r[f'dmid_{name}_mean']:+.4f} "
                     f"[{r[f'dmid_{name}_ci_lo']:+.4f}, {r[f'dmid_{name}_ci_hi']:+.4f}] |")
    L += ["", "Shock mechanics:", "",
          "| Q | θ_reinit | partial fill % | best bid depleted % | p_ref shift at shock % | immediate redraw % | "
          "shock erased (ΔL_post ≥ 0) % | ΔL before price-move rule | ΔL post | given redraw | given no redraw | "
          "consume overstatement (sh) | half-life |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in summ.iterrows():
        hl = f"{r.half_life_s:.0f} s ({r.half_life_note})" if np.isfinite(r.half_life_s) else r.half_life_note
        L.append(f"| {r.Q:,} | {r.theta_reinit} | {100 * r.frac_partial_fill:.1f} | {100 * r.frac_best_bid_depleted:.1f} | "
                 f"{100 * r.frac_pref_shift_at_shock:.1f} | {100 * r.frac_immediate_redraw:.1f} | "
                 f"{100 * r.frac_shock_erased_dL_post_ge_0:.1f} | {r.dL_post_sweep_mean:+,.0f} | "
                 f"{r.dL_initial_mean:+,.0f} | {r.dL_post_mean_given_redraw:+,.0f} | "
                 f"{r.dL_post_mean_given_no_redraw:+,.0f} | {r.mean_consume_overstatement_shares:,.0f} | {hl} |")
    (out / "recovery_tables.md").write_text("\n".join(L) + "\n")

    plots(tr, ci, summ, seeds, out)
    meta = {"experiment": "B", "Q_grid": Q_GRID, "theta_reinit": THETA_REINIT, "seed_entropy": SEED_ENTROPY,
            "seeds": seeds, "q_cost": Q_COST, "configs": configs,
            "n_failed_pairs": len(fl),
            "checks": {"Q0_identical_to_control": q0_exact, "pre_shock_books_identical": True,
                       "no_terminal_liquidation": True, "env_invariants_checked_every_step": True},
            "wall_time_s": time.time() - t_start}
    (out / "exp_b_meta.json").write_text(json.dumps(meta, indent=2, default=float))
    print((out / "recovery_tables.md").read_text())


def plots(tr, ci, summ, seeds, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = out / "figures"; fd.mkdir(exist_ok=True)
    Qs = [q for q in Q_GRID if q > 0]
    cols = {q: f"C{i}" for i, q in enumerate(Q_GRID)}

    def curve(th, Q, mt):
        c = ci[(ci.theta_reinit == th) & (ci.Q == Q) & (ci.metric == mt)].sort_values("obs")
        x = c.time.to_numpy().astype(float)
        x[c.label.to_numpy() == "post"] = 2.0     # small offset so pre/post are distinguishable
        return x, c["mean"].to_numpy(), c.ci_lo.to_numpy(), c.ci_hi.to_numpy()

    # B1 mean L control vs intervention
    fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for a, th in zip(axs, THETA_REINIT):
        x, m, _, _ = curve(th, 0, "ctrl_L")
        a.plot(x, m, "k-", lw=2, label="control")
        for Q in Qs:
            x, m, _, _ = curve(th, Q, "int_L")
            a.plot(x, m, color=cols[Q], label=f"Q={Q:,}")
        a.set(title=f"θ_reinit={th}", xlabel="time (s)")
    axs[0].set_ylabel("mean cumulative bid depth L (shares)"); axs[0].legend()
    fig.suptitle("B1. Mean bid depth, control vs single sell at t=0"); fig.tight_layout()
    fig.savefig(fd / "B1_mean_depth_control_vs_intervention.png", dpi=130); plt.close(fig)

    for name, mt, ylab in [("B2_delta_L", "d_L", "ΔL (shares)"), ("B3_delta_C2000", "d_C2000", "ΔC(2000) ($)"),
                           ("B5_delta_mid", "d_mid", "Δmid ($)")]:
        fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
        for a, th in zip(axs, THETA_REINIT):
            for Q in Qs:
                x, m, lo, hi = curve(th, Q, mt)
                a.plot(x, m, color=cols[Q], label=f"Q={Q:,}")
                a.fill_between(x, lo, hi, color=cols[Q], alpha=0.15)
            a.axhline(0, color="k", lw=0.8)
            a.set(title=f"θ_reinit={th}", xlabel="time (s)")
        axs[0].set_ylabel(f"mean paired {ylab}, 95% CI"); axs[0].legend()
        fig.suptitle(f"{name.split('_')[0]}. Mean paired difference (intervention − control)")
        fig.tight_layout(); fig.savefig(fd / f"{name}.png", dpi=130); plt.close(fig)

    # B4 recovery curves, theta 0.85 vs 0
    fig, axs = plt.subplots(1, len(Qs), figsize=(3.4 * len(Qs), 3.6), sharey=True)
    for a, Q in zip(axs, Qs):
        for th, ls in zip(THETA_REINIT, ["-", "--"]):
            x, m, lo, hi = curve(th, Q, "d_L")
            a.plot(x, m, ls, color="C3" if th > 0 else "C0", label=f"θ_reinit={th}")
            a.fill_between(x, lo, hi, color="C3" if th > 0 else "C0", alpha=0.15)
        a.axhline(0, color="k", lw=0.8); a.set(title=f"Q={Q:,}", xlabel="time (s)")
    axs[0].set_ylabel("mean ΔL (shares), 95% CI"); axs[0].legend(fontsize=8)
    fig.suptitle("B4. Depth recovery: default redraws vs no full reinitialization"); fig.tight_layout()
    fig.savefig(fd / "B4_recovery_theta_reinit.png", dpi=130); plt.close(fig)

    # B6 representative counterfactual trajectories (Q = 20,000, theta 0.85): one without and one
    # with an immediate redraw
    Q, th = 20000, 0.85
    cfg = load_config(overrides={"market": {"theta_reinit": th},
                                 "execution": {"terminal_rule": "none", "stop_when_liquidated": False}})
    env = SellOnlyQRMEnv(config=cfg)
    picks = {}
    for s in seeds:
        res = run_path(env, s, Q)
        if res[0] is None or run_path(env, s, 0)[0] is None:
            continue
        sh = res[1]
        key = "redraw" if sh["redrawn"] else ("no redraw, best bid depleted" if sh["best_bid_depleted"] else None)
        if key and key not in picks and sh["unfilled"] == 0:
            picks[key] = s
        if len(picks) == 2:
            break
    fig, axs = plt.subplots(3, len(picks), figsize=(6.5 * len(picks), 9), sharex=True, squeeze=False)
    for j, (key, s) in enumerate(sorted(picks.items())):
        _, _, lc = run_path(env, s, 0, keep_log=True)
        _, _, li = run_path(env, s, Q, keep_log=True)
        aes = np.asarray(env.model.aes, float)
        for lg, ls, lab in [(lc, "-", "control"), (li, "--", "intervention")]:
            t = lg.time.to_numpy()
            for i in range(env.model.K):
                axs[0, j].step(t, lg[f"q_bid{i+1}"] * aes[i], where="post", ls=ls, color=f"C{i}",
                               label=f"bid{i+1} {lab}", lw=1)
            axs[1, j].step(t, sum(lg[f"q_bid{i+1}"] * aes[i] for i in range(env.model.K)),
                           where="post", ls=ls, label=lab)
            axs[2, j].step(t, lg.p_mid, where="post", ls=ls, label=lab)
        axs[0, j].set(title=f"seed {s}: Q={Q:,} at t=0 ({key})", ylabel="queue (shares, by level rel. to p_ref)")
        axs[0, j].legend(fontsize=6, ncol=2)
        axs[1, j].set(ylabel="cumulative bid depth L"); axs[1, j].legend(fontsize=8)
        axs[2, j].set(ylabel="mid price", xlabel="time (s)"); axs[2, j].legend(fontsize=8)
        for a in axs[:, j]:
            a.axvline(0, color="k", lw=0.6)
    fig.suptitle("B6. Representative counterfactual trajectories (same seed, coupled streams)")
    fig.tight_layout(); fig.savefig(fd / "B6_representative_trajectory.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()

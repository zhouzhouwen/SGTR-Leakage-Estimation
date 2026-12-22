"""Figures 9 and 13-16: errors in time and handover, degraded signals, extrapolation, error envelopes and physical explanation."""
from __future__ import annotations

import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from figure_style import (COLORS, DARK, DASH, FOUR, GREY, GROUPS, GROUP_LABEL, LIGHT, MARK, RELIEF, RES, SIM, SWITCH, T, W, box,
                          event_handles, events, export, grid, jitter, minus, model_handles, near, npz, panel, style, thousands, time_axis)

FIVE = FOUR + ["handover"]


def handover_prediction(z) -> np.ndarray:
    d = int(json.loads((RES / "E1b/delta_star.json").read_text())["delta_star_s"])
    return np.where(T[None, :] < (z["relief_s"][:, None] + d), z["P_random_forest"], z["P_lstm"])


# ---------------------------------------------------------------------------------------------------- errors in time
def fig09():
    """Time-resolved errors of the raw development predictions and the RF-to-LSTM handover."""
    style()
    z = npz("oof")
    tq = pd.read_csv(RES / "E1/time_resolved_quantiles.csv")
    wm = pd.read_csv(RES / "E1/window_case_metrics.csv")
    cx = json.loads((RES / "E1/crossover.json").read_text())
    mech = json.loads((RES / "E5/mechanism.json").read_text())["after_opening"]
    Q = z["Q"].astype(float)
    E = {m: z[f"P_{m}"].astype(float) - Q for m in FOUR}
    E["handover"] = handover_prediction(z).astype(float) - Q
    fig = plt.figure(figsize=(W, 7.1))
    gs = fig.add_gridspec(3, 2, hspace=0.50, wspace=0.29, left=0.085, right=0.985, top=0.955, bottom=0.092, height_ratios=[1, 1.05, 1.02])
    a, b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    c, d = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    e = fig.add_subplot(gs[2, :])
    # a: signed error over the first 600 s
    for m in ("tcn", "lstm", "knn", "random_forest"):
        q = tq[(tq.model == m) & (tq.time_s <= 600)]
        a.plot(q.time_s, q.median_signed, color=COLORS[m], ls=DASH[m], lw=1.3, zorder=4 if m == "lstm" else 3)
        if m in ("lstm", "tcn"):
            a.fill_between(q.time_s, q.q25_signed, q.q75_signed, color=COLORS[m], alpha=0.16, lw=0, zorder=2)
    a.axhline(0, color="black", lw=0.6, zorder=1)
    a.set(xlim=(0, 600), xlabel="Time after rupture (s)", ylabel="Signed error (kg)")
    a.set_xticks(range(0, 601, 150))
    thousands(a, "y", (-750, -500, -250, 0, 250, 500, 750))
    panel(a, "a", "First 600 s", dx=-0.50)
    # b: median absolute error over the transient
    for m in FOUR:
        q = tq[tq.model == m]
        b.plot(q.time_s, np.maximum(q.median_abs, 0.1), color=COLORS[m], ls=DASH[m], lw=1.3, zorder=4 if m == "lstm" else 3)
    b.set_yscale("log")
    b.set(ylim=(0.08, 2.4e4), xlabel="Time after rupture (s)", ylabel="Median absolute error (kg)")
    b.set_yticks([0.1, 1, 10, 100, 1000], ["\u22640.1", "1", "10", "100", "1,000"])
    b.minorticks_off()
    time_axis(b, range(0, 2001, 500), inward=False)
    for name, key, y in (("Trip", "trip_range_s", 1.9e3), ("Isolation", "isolation_range_s", 4.4e3), ("Relief opening", "relief_opening_range_s", 1.02e4)):
        lo, hi = cx[key]
        b.plot([lo, hi], [y, y], color=GREY, lw=2.6, solid_capstyle="butt", zorder=2)
        b.text(hi + 35, y, name, va="center", ha="left", fontsize=9, color=DARK)
    ts = cx["crossover_t_star_s"]
    b.plot([ts, ts], [0.08, 900], color=GREY, lw=0.9, ls=SWITCH, zorder=1)
    b.text(ts + 40, 0.13, f"crossover\nat {ts} s", fontsize=9, color=DARK, va="bottom")
    panel(b, "b", "Complete transient", dx=-0.52)
    # c: mean absolute error around the relief-valve opening
    rel = z["relief_s"].astype(int)
    x = np.arange(-240, 1137)
    assert rel.max() + x[-1] <= 2000
    al = {m: np.stack([np.abs(E[m][i, r + x[0]: r + x[-1] + 1]) for i, r in enumerate(rel)]).mean(0) for m in E}
    first = int(x[(x > 0) & (al["lstm"] < al["random_forest"])][0])
    assert first == mech["first_second_lstm_below_rf"]["42"] == 241
    c.plot(x, al["handover"], color="black", lw=4.4, alpha=0.20, zorder=2, solid_capstyle="butt")
    for m in ("tcn", "knn", "random_forest", "lstm"):
        c.plot(x, al[m], color=COLORS[m], ls=DASH[m], lw=1.3, zorder=3)
    events(c, None, 0)
    c.axvline(240, color=GREY, lw=0.9, ls=SWITCH, zorder=1)
    top = 1100
    c.text(-12, top * 0.985, "opening", rotation=90, ha="right", va="top", fontsize=9, color=DARK)
    c.text(228, top * 0.985, "switch", rotation=90, ha="right", va="top", fontsize=9, color=DARK)
    c.set(xlim=(-240, 1136), ylim=(0, top), xlabel="Time after relief-valve opening (s)", ylabel="Mean absolute error (kg)")
    thousands(c, "x", (-240, 0, 240, 480, 720, 960))
    thousands(c, "y", (0, 250, 500, 750, 1000))
    panel(c, "c", "Around the relief-valve opening", dx=-0.50)
    # d: case-level gain of the handover
    tr = {m: np.abs(v).mean(1) for m, v in E.items()}
    assert near(tr["handover"].mean(), 148.9)
    lim = (60, 680)
    d.plot(lim, lim, color=GREY, lw=0.8, zorder=1)
    for m in ("random_forest", "lstm"):
        assert lim[0] > 0 and tr[m].max() < lim[1], tr[m].max()
        d.scatter(tr[m], tr["handover"], s=12, marker=MARK[m], color=COLORS[m], alpha=0.65, lw=0, zorder=3)
    better = {m: int((tr["handover"] < tr[m]).sum()) for m in ("lstm", "random_forest")}
    d.set(xlim=(0, 680), ylim=(-62, 540), xlabel="LSTM or RF trajectory MAE (kg)", ylabel="Handover trajectory MAE (kg)")
    d.set_xticks(range(0, 601, 150))
    assert tr["handover"].max() < 540
    d.set_yticks(range(0, 501, 100))
    d.text(0.985, 0.03, f"Lower than LSTM in {better['lstm']} of 150 cases\nLower than RF in {better['random_forest']} of 150 cases", transform=d.transAxes,
           ha="right", va="bottom", fontsize=9, color=DARK)
    d.annotate("equal MAE", (372, 372), xytext=(420, 372), fontsize=9, color=GREY, va="center")
    panel(d, "d", "RF-to-LSTM handover by case", dx=-0.50)
    # e: case-level MAE in cumulative windows
    wins = ["0-60", "0-300", "0-600", "0-1200", "0-2000"]
    dev, tst = wm[wm.source == "dev_raw"], wm[wm.source == "test_cummax"]
    step, floor = 0.155, 0.01
    rng = np.random.default_rng(9)
    for wi, w in enumerate(wins):
        for mi, m in enumerate(FIVE):
            x0 = wi + (mi - 2) * step
            v = np.maximum(dev[(dev.window == w) & (dev.model == m)].mae_kg.to_numpy(), floor)
            assert len(v) == 150
            e.scatter(x0 + jitter(len(v), step * 0.30, rng), v, s=2.6, color=COLORS[m], alpha=0.28, lw=0, zorder=2)
            box(e, x0, v, step * 0.36, color=COLORS[m], lw=0.9, med_lw=1.9)
            tv = np.maximum(tst[(tst.window == w) & (tst.model == m)].mae_kg.to_numpy(), floor)
            e.scatter(np.full(len(tv), x0), tv, marker="D", s=10, facecolors="white", edgecolors="black", lw=0.8, zorder=6)
    e.set_yscale("log")
    e.set_ylim(0.007, 3000)
    e.set_yticks([0.01, 0.1, 1, 10, 100, 1000], ["\u22640.01", "0.1", "1", "10", "100", "1,000"])
    e.minorticks_off()
    e.set_xticks(range(5), ["0\u201360 s", "0\u2013300 s", "0\u2013600 s", "0\u20131,200 s", "0\u20132,000 s"])
    e.set_xlim(-0.5, 4.5)
    for k in range(4):
        e.axvline(k + 0.5, color=LIGHT, lw=0.8, zorder=0)
    e.set_ylabel("MAE in window (kg)")
    panel(e, "e", "Case-level errors in cumulative windows", dx=-0.50)
    for q in (a, b, c, d, e):
        grid(q)
    h = model_handles(FOUR) + [Line2D([], [], color="black", lw=4.4, alpha=0.20, label="RF-to-LSTM (c)"),
                               Line2D([], [], color="black", lw=1.9, label="RF-to-LSTM (e)"),
                               Line2D([], [], marker="D", ls="none", mfc="white", mec="black", ms=4, label="Test cases")]
    fig.legend(handles=h, loc="lower center", ncol=7, bbox_to_anchor=(0.52, -0.004), columnspacing=1.0)
    export(fig, "fig09_time_resolved_errors")
    return fig


# --------------------------------------------------------------------------------------------------- degraded signals
def fig13():
    """Robustness of the outer-fold models to degraded SPDS inputs."""
    style()
    s = pd.read_csv(RES / "E2/robustness_summary.csv")
    s = s[s.output == "raw"]
    b2 = pd.read_csv(RES / "E2b/robustness_summary.csv")
    s = pd.concat([s, b2[b2.model == "handover_knn"]], ignore_index=True)
    order = FIVE + ["handover_knn"]
    clean = s[s.family == "clean"].set_index("model").trajectory_mae_kg_mean
    fig = plt.figure(figsize=(W, 5.9))
    top = fig.add_gridspec(1, 3, wspace=0.16, left=0.085, right=0.985, top=0.95, bottom=0.625)
    low = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.44, left=0.165, right=0.985, top=0.43, bottom=0.105)
    axes = [fig.add_subplot(top[0, 0])]
    axes += [fig.add_subplot(top[0, k], sharey=axes[0]) for k in (1, 2)]
    specs = [("noise", "Noise SD (% of signal range)", 100.0, "Random noise", (0, 1, 2, 3, 4, 5)),
             ("calibration_bias", "Bias SD (% of signal range)", 100.0, "Calibration bias", (0, 1, 2, 3, 4, 5)),
             ("delay", "Delay of all signals (s)", 1.0, "Transmission delay", (0, 15, 30, 45, 60))]
    for k, (ax, (fam, xl, scale, title, ticks)) in enumerate(zip(axes, specs)):
        for m in order:
            d = s[(s.family == fam) & (s.model == m)].copy()
            d["x"] = d.param.astype(float) * scale
            d = d.sort_values("x")
            x = np.r_[0.0, d.x]
            ax.fill_between(x, clean[m] + np.r_[0.0, d.delta_trajectory_mae_kg_ci_low], clean[m] + np.r_[0.0, d.delta_trajectory_mae_kg_ci_high],
                            color=COLORS[m], alpha=0.13, lw=0)
            ax.plot(x, np.r_[clean[m], d.trajectory_mae_kg_mean], color=COLORS[m], ls=DASH[m], marker=MARK[m], ms=3.8, mew=0, lw=1.3, zorder=3)
        ax.set_xlabel(xl)
        ax.set_xticks(ticks)
        ax.set_ylim(0, 1640)
        thousands(ax, "y", (0, 250, 500, 750, 1000, 1250, 1500))
        ax.margins(x=0.04)
        ax.tick_params(labelleft=k == 0)
        grid(ax)
        panel(ax, "abc"[k], title, dx=-0.50 if k == 0 else -0.17)
    axes[0].set_ylabel("Trajectory MAE (kg)")
    fig.legend(handles=model_handles(order, marker=True), loc="center", ncol=6, bbox_to_anchor=(0.535, 0.525), columnspacing=1.2)
    # d: failure of one signal group
    ax = fig.add_subplot(low[0, 0])
    g = s[s.family == "stuck_group"].set_index(["param", "model"]).delta_trajectory_mae_kg_mean
    M = np.array([[g[(p, m)] for m in order] for p in GROUPS])
    norm = mpl.colors.LogNorm(4, 25000)
    cmap = mpl.colors.LinearSegmentedColormap.from_list("risk", ["#FBFBFB", "#FBE3D3", "#F2AE8C", "#D4604E", "#8E1023"])
    ax.pcolormesh(np.arange(7), np.arange(7), np.maximum(M, 4.0), cmap=cmap, norm=norm, edgecolors="white", linewidth=1.0)
    for i in range(6):
        for j in range(6):
            ax.text(j + 0.5, i + 0.52, f"{M[i, j]:,.0f}", ha="center", va="center", fontsize=8.5, color="white" if M[i, j] > 1800 else "black")
    ax.set_ylim(6, 0)
    ax.set_xticks(np.arange(6) + 0.5, ["LSTM", "TCN", "RF", "kNN", "RF-to-\nLSTM", "kNN-to-\nLSTM"], linespacing=0.95)
    ax.set_yticks(np.arange(6) + 0.5, [GROUP_LABEL[p] for p in GROUPS], linespacing=0.95)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    panel(ax, "d", "Failure of a signal group: MAE increase (kg)", dx=-1.08)
    # e: failure of one signal
    ax = fig.add_subplot(low[0, 1])
    r = pd.read_csv(RES / "E2/single_signal_stuck_ranking.csv")
    rng = np.random.default_rng(13)
    floor = 0.1
    for k, m in enumerate(FIVE):
        q = r[r.model == m]
        v = q.delta_trajectory_mae_kg_mean.to_numpy()
        assert len(v) == 34
        lim = 0.5 * clean[m]
        n = int((v > lim).sum())
        assert n == int((q["class"] == "critical").sum())
        ax.scatter(k + jitter(34, 0.24, rng), np.maximum(v, floor), s=15, marker=MARK[m], color=COLORS[m], alpha=0.65, lw=0, zorder=3)
        ax.plot([k - 0.38, k + 0.38], [lim, lim], color="black", lw=1.3, zorder=4)
        ax.text(k, 2.6e4, f"{n}", ha="center", va="center", fontsize=9)
    ax.text(-0.62, 2.6e4, "n =", ha="right", va="center", fontsize=9)
    ax.set_yscale("log")
    ax.set_ylim(0.07, 5e4)
    ax.set_yticks([0.1, 1, 10, 100, 1000, 10000], ["\u22640.1", "1", "10", "100", "1,000", "10,000"])
    ax.minorticks_off()
    ax.set_xticks(range(5), ["LSTM", "TCN", "RF", "kNN", "RF-to-\nLSTM"], linespacing=0.95)
    ax.set_xlim(-0.55, 4.55)
    ax.set_ylabel("Increase in MAE (kg)")
    grid(ax)
    panel(ax, "e", "Failure of one of the 34 signals", dx=-0.58)
    export(fig, "fig13_robustness")
    return fig


# ----------------------------------------------------------------------------------------------------- action timing
def fig14():
    """Extrapolation in operator-action timing."""
    style()
    z, xp = npz("oof"), npz("extrap")
    ex = pd.read_csv(RES / "tables/E3_extrapolation_summary.csv")
    ds = pd.read_csv(RES / "tables/E3b_distance_summary.csv")
    cm = pd.read_csv(RES / "E3/e3_case_metrics.csv")
    cases = {c: i for i, c in enumerate(z["cases"])}
    fig = plt.figure(figsize=(W, 5.75))
    top = fig.add_gridspec(1, 2, wspace=0.16, left=0.075, right=0.625, top=0.95, bottom=0.625)
    top_c = fig.add_gridspec(1, 1, left=0.725, right=0.985, top=0.95, bottom=0.625)
    low = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.12], wspace=0.40, left=0.085, right=0.985, top=0.45, bottom=0.12)
    # a, b: one withheld case of each boundary level
    for k, (split, level, train_levels) in enumerate((("X1", 10, (6, 7, 8, 9)), ("X2", 6, (7, 8, 9, 10)))):
        ax = fig.add_subplot(top[0, k])
        name = f"grape-sgtr-i_03{level:02d}_b"
        i = cases[name]
        j = list(xp[f"{split}_cases"]).index(name)
        for lv in train_levels:
            ax.plot(T, z["Q"][cases[f"grape-sgtr-i_03{lv:02d}_b"]] / 1e3, color=RELIEF[lv], lw=1.0, zorder=2)
        ax.plot(T, z["Q"][i] / 1e3, color=SIM, lw=4.4, zorder=1, solid_capstyle="butt")
        for m in ("random_forest", "knn", "lstm"):
            ax.plot(T, xp[f"{split}_{m}"][j] / 1e3, color=COLORS[m], ls=DASH[m], lw=1.2, zorder=4)
        ax.set_xlim(600, 2000)
        thousands(ax, "x", (600, 1000, 1400, 1800))
        ax.set_ylim(21, 38)
        ax.set_yticks([22, 26, 30, 34, 38])
        ax.set_xlabel("Time after rupture (s)")
        ax.tick_params(labelleft=k == 0)
        if k == 0:
            ax.set_ylabel("Leakage (10\u00b3 kg)")
        grid(ax)
        panel(ax, "ab"[k], f"{level} min relief delay withheld", dx=-0.44 if k == 0 else -0.17)
    # c: error against the distance to the nearest training level
    ax = fig.add_subplot(top_c[0, 0])
    for m in FIVE:
        q = ds[(ds.level == "both") & (ds.model == m)].sort_values("distance_min")
        ax.fill_between(q.distance_min, q.trajectory_mae_ci_low, q.trajectory_mae_ci_high, color=COLORS[m], alpha=0.13, lw=0)
        ax.plot(q.distance_min, q.trajectory_mae_kg, color=COLORS[m], ls=DASH[m], marker=MARK[m], ms=4, mew=0, lw=1.3, zorder=3)
    # the handover that switches to the LSTM at the opening when the relief delay is out of range
    q = ds[(ds.level == "both") & (ds.model == "handover_checked")].sort_values("distance_min")
    checked = dict(color="black", ls=(0, (1, 1.3)), lw=1.1, marker="D", ms=4, mfc="white", mec="black", mew=0.9)
    ax.plot(q.distance_min, q.trajectory_mae_kg, markevery=slice(1, None), zorder=4, **checked)
    ax.set_xticks([0, 1, 2])
    ax.set_xlim(-0.12, 2.12)
    ax.set_yscale("log")
    ax.set_ylim(125, 2900)
    ax.set_yticks([200, 500, 1000, 2000], ["200", "500", "1,000", "2,000"])
    ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xlabel("Distance to training range (min)")
    ax.set_ylabel("Trajectory MAE (kg)")
    ax.legend(handles=[Line2D([], [], label="switch at opening", **checked)], loc="lower right", bbox_to_anchor=(1.04, -0.035),
              handlelength=1.9)
    grid(ax)
    panel(ax, "c", "Error growth", dx=-0.52)
    h = [Line2D([], [], color=SIM, lw=4.4, label="Simulator, withheld case"), Line2D([], [], color=RELIEF[8], lw=1.0, label="Training cases (a, b)")]
    fig.legend(handles=h + model_handles(FIVE, marker=True), loc="center", ncol=7, bbox_to_anchor=(0.53, 0.525), columnspacing=0.95, handlelength=1.6)
    # d: signed final error by case
    ax = fig.add_subplot(low[0, 0])
    rng = np.random.default_rng(14)
    w = 0.155
    mean_case = cm.groupby(["split", "model", "case_id"]).final_signed_error_kg.mean()
    ctrl = cm[cm.split.str.startswith("C0")].groupby(["model", "case_id"]).final_signed_error_kg.mean()
    for k, split in enumerate(("X1", "X2")):
        for mi, m in enumerate(FIVE):
            if (split, m) not in mean_case.index.droplevel(2):
                continue
            v = mean_case[(split, m)]
            x0 = k + (mi - 2) * w
            ax.scatter(x0 + jitter(len(v), w * 0.28, rng), v / 1e3, s=7, color=COLORS[m], marker=MARK[m], alpha=0.45, lw=0, zorder=2)
            ax.plot([x0 - w * 0.42, x0 + w * 0.42], [v.mean() / 1e3] * 2, color=COLORS[m], lw=2.2, solid_capstyle="butt", zorder=4)
            ax.scatter([x0], [ctrl[m].loc[v.index].mean() / 1e3], s=17, facecolors="white", edgecolors="black", lw=0.9, zorder=5)
    ax.axhline(0, color="black", lw=0.6, zorder=1)
    ax.axvline(0.5, color=LIGHT, lw=0.8, zorder=0)
    ax.set_xticks([0, 1], ["10 min withheld", "6 min withheld"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel("Signed error at 2,000 s (10\u00b3 kg)")
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: minus(f"{v:g}")))
    grid(ax)
    panel(ax, "d", "Direction of the error", dx=-0.50)
    ax.legend(handles=[Line2D([], [], color=GREY, lw=2.2, label="mean, extrapolation"),
                       Line2D([], [], marker="o", ls="none", mfc="white", mec="black", ms=4.2, label="mean, interpolation control")],
              loc="upper left", bbox_to_anchor=(-0.01, 1.02), handlelength=1.2, labelspacing=0.25, fontsize=8.5)
    # e: paired differences
    ax = fig.add_subplot(low[0, 1])
    lab = {"X1": "Relief delay\n10 min", "X2": "Relief delay\n6 min", "X3": "Isolation delay\n5 min", "X4": "Isolation delay\n1 min"}
    for k, split in enumerate(lab):
        for mi, m in enumerate(FIVE):
            q = ex[(ex.split == split) & (ex.model == m)]
            if q.empty:
                continue
            q = q.iloc[0]
            y = k + (mi - 2) * 0.15
            ax.plot([q.trajectory_mae_kg_diff_ci_low, q.trajectory_mae_kg_diff_ci_high], [y, y], color=COLORS[m], lw=1.2, zorder=3)
            ax.scatter([q.trajectory_mae_kg_diff], [y], s=20, marker=MARK[m], color=COLORS[m], lw=0, zorder=4)
        if k:
            ax.axhline(k - 0.5, color=LIGHT, lw=0.8, zorder=0)
    ax.axvline(0, color="black", lw=0.6, zorder=1)
    ax.set_ylim(3.5, -0.5)
    ax.set_yticks(range(4), list(lab.values()), linespacing=0.95)
    ax.tick_params(axis="y", length=0)
    lo = min(-200, int(100 * np.floor(ex.trajectory_mae_kg_diff_ci_low.min() / 100)))
    hi = max(900, int(100 * np.ceil(ex.trajectory_mae_kg_diff_ci_high.max() / 100)))
    step = 200 if hi - lo <= 1200 else 400
    ticks = np.arange(step * -(-lo // step), hi + 1, step)
    ax.set_xlim(lo, hi)
    ax.set_xticks(ticks, [minus(f"{v:,d}") for v in ticks])
    ax.set_xlabel("Change in trajectory MAE (kg)")
    grid(ax, "x")
    panel(ax, "e", "Extrapolation minus control", dx=-0.92)
    export(fig, "fig14_extrapolation")
    return fig


# ------------------------------------------------------------------------------------------------------ error envelope
STATIC, EVENT, ONLINE = "#8C8C8C", "#0072B2", "#7A3E9D"


def fig15():
    """Static, event-conditioned and online-updated error envelopes of the LSTM."""
    style()
    z = npz("envelope")
    s4 = pd.read_csv(RES / "E4/envelope_crossfit_summary.csv").set_index(["model", "window"])
    E = z["error"].astype(float)
    ok = {k: np.abs(E) <= z[k] for k in ("static", "event", "online60", "online300")}
    for k, c in (("static", "static_coverage"), ("event", "event_coverage")):
        assert abs(ok[k].mean() - s4.loc[("lstm", "all"), c]) < 5e-4
    fig = plt.figure(figsize=(W, 4.95))
    gs = fig.add_gridspec(2, 3, wspace=0.34, hspace=0.52, left=0.085, right=0.985, top=0.945, bottom=0.165)
    names = {c: i for i, c in enumerate(z["cases"])}
    for k, lv in enumerate((6, 10)):
        ax = fig.add_subplot(gs[0, k])
        i = names[f"grape-sgtr-i_03{lv:02d}_b"]
        ax.fill_between(T, -z["static"][i], z["static"][i], color=STATIC, alpha=0.30, lw=0, step="post", zorder=1)
        for sg in (-1, 1):
            ax.step(T, sg * z["event"][i], color=EVENT, lw=1.1, where="post", zorder=3)
        ax.plot(T, E[i], color="black", lw=0.7, zorder=4)
        events(ax, z["isolation_s"][i], z["relief_s"][i])
        time_axis(ax)
        ax.set_ylim(-1150, 1150)
        thousands(ax, "y", (-1000, -500, 0, 500, 1000))
        ax.set_xlabel("Time after rupture (s)")
        ax.tick_params(labelleft=k == 0)
        if k == 0:
            ax.set_ylabel("Signed error (kg)")
        grid(ax)
        panel(ax, "ab"[k], f"Relief delay {lv} min", dx=-0.52 if k == 0 else -0.17)
    rel, iso = z["relief_s"].astype(int), z["isolation_s"].astype(int)

    def aligned(arr, t0, lo, hi):
        return np.stack([arr[i, t + lo: t + hi] for i, t in enumerate(t0)])

    bw = 20
    ax = fig.add_subplot(gs[0, 2])
    x = np.arange(-120, 480)
    for key, col in (("static", STATIC), ("event", EVENT)):
        ax.plot(x, aligned(z[key], rel, -120, 480).mean(0), color=col, lw=1.5, zorder=3)
    events(ax, None, 0)
    ax.set(xlim=(-120, 480), ylim=(0, 900), xlabel="Time after relief opening (s)", ylabel="Mean half-width (kg)")
    ax.set_xticks([0, 120, 240, 360, 480])
    ax.set_yticks([0, 200, 400, 600, 800])
    grid(ax)
    panel(ax, "c", "Envelope width", dx=-0.50)
    for k, (t0, title, xl, lo, hi, ticks) in enumerate(((iso, "After SG isolation", "Time after SG isolation (s)", -60, 240, (-60, 0, 60, 120, 180, 240)),
                                                        (rel, "After relief opening", "Time after relief opening (s)", -120, 480, (0, 120, 240, 360, 480)))):
        ax = fig.add_subplot(gs[1, k])
        for key, col in (("static", STATIC), ("event", EVENT)):
            c = 100 * aligned(ok[key].astype(float), t0, lo, hi).reshape(len(E), -1, bw).mean((0, 2))
            ax.step(np.arange(lo, hi + 1, bw), np.r_[c, c[-1]], where="post", color=col, lw=1.5, zorder=3)
        ax.axhline(90, color="black", lw=0.8, ls=SWITCH, zorder=2)
        events(ax, 0 if k == 0 else None, None if k == 0 else 0)
        ax.set(xlim=(lo, hi), ylim=(70, 101), xlabel=xl)
        ax.set_xticks(ticks, [minus(str(v)) for v in ticks])
        ax.set_yticks([70, 80, 90, 100])
        ax.tick_params(labelleft=k == 0)
        if k == 0:
            ax.set_ylabel("Coverage (%)")
        grid(ax)
        panel(ax, "de"[k], title, dx=-0.52 if k == 0 else -0.17)
    ax = fig.add_subplot(gs[1, 2])
    rng = np.random.default_rng(15)
    for k, (key, col, mk) in enumerate((("static", STATIC, "o"), ("event", EVENT, "s"), ("online60", ONLINE, "^"), ("online300", ONLINE, "v"))):
        v = 100 * ok[key].mean(1)
        ax.scatter(k + jitter(150, 0.27, rng), v, s=8, marker=mk, color=col, alpha=0.45 if k < 3 else 0.35, lw=0, zorder=2)
        ax.plot([k - 0.33, k + 0.33], [np.median(v)] * 2, color="black", lw=1.6, solid_capstyle="butt", zorder=4)
        ax.text(k, v.min() - 2.0, f"{v.min():.1f}", ha="center", va="top", fontsize=9)
    ax.axhline(90, color="black", lw=0.8, ls=SWITCH, zorder=1)
    ax.set_xticks(range(4), ["Static", "Event", "Online\n60 s", "Online\n300 s"], linespacing=0.95)
    ax.set(xlim=(-0.55, 3.55), ylim=(20, 103), ylabel="Coverage by case (%)")
    ax.set_yticks([20, 40, 60, 80, 100])
    grid(ax)
    panel(ax, "f", "Case-level coverage", dx=-0.50)
    h = [Line2D([], [], color="black", lw=0.9, label="LSTM error"), Patch(color=STATIC, alpha=0.45, label="Static"),
         Line2D([], [], color=EVENT, lw=1.5, label="Event-conditioned"), Line2D([], [], color="black", lw=0.8, ls=SWITCH, label="Nominal 90%")]
    fig.legend(handles=h + event_handles(), loc="lower center", ncol=6, bbox_to_anchor=(0.52, -0.005), columnspacing=1.1)
    export(fig, "fig15_error_envelopes")
    return fig


# ------------------------------------------------------------------------------------------------------------- physical explanation
def fig16():
    """Physical explanation of the model ranking and of the switching delay."""
    style()
    z, p = npz("oof"), npz("physics")
    c = pd.read_csv(RES / "E5/divergence_curve.csv")
    fit = json.loads((RES / "E5/mechanism.json").read_text())["fit"]
    nz = pd.read_csv(RES / "E5/early_error_vs_noise.csv")
    sw, late = pd.read_csv(RES / "E6/switching_delay.csv"), pd.read_csv(RES / "E6/late_signed_error_by_delay.csv")
    alone = {m: float(np.abs(z[f"P_{m}"].astype(float) - z["Q"]).mean()) for m in ("lstm", "random_forest")}
    assert near(alone["lstm"], 225.4) and near(alone["random_forest"], 223.8)
    fig = plt.figure(figsize=(W, 5.35))
    gs = fig.add_gridspec(2, 3, wspace=0.42, hspace=0.50, left=0.075, right=0.985, top=0.945, bottom=0.150)
    sub = gs[0, 0].subgridspec(2, 1, hspace=0.16)
    a1, a2 = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
    b, d, e, f, h = (fig.add_subplot(gs[k]) for k in ((0, 1), (0, 2), (1, 0), (1, 1), (1, 2)))
    # a: pressure difference and leak rate after the opening, mean and range over the 150 development cases
    x, flow = p["lag"], "#5F7382"
    for ax, k, top, ticks, lab in ((a1, "dp", 5.6, (0, 2, 4), "\u0394P (MPa)"), (a2, "q", 46, (0, 20, 40), "Leak rate\n(kg s$^{-1}$)")):
        ax.fill_between(x, p[f"{k}_min"], p[f"{k}_max"], color="#C9D6DF", lw=0, zorder=2)
        ax.plot(x, p[f"{k}_mean"], color=flow, lw=1.6, zorder=3)
        ax.set(xlim=(x[0], x[-1]), ylim=(0, top))
        ax.set_yticks(ticks)
        ax.set_ylabel(lab, linespacing=0.95)
        events(ax, None, 0)
        ax.axvline(240, color=GREY, lw=0.9, ls=SWITCH, zorder=1)
        ax.set_xticks([0, 240, 480])
        grid(ax)
    fig.align_ylabels([a1, a2])
    a1.tick_params(labelbottom=False)
    on, off = float(p["prv_on"].mean()), float(p["prv_off"].mean())
    a1.plot([on, off], [5.2, 5.2], color="#B2182B", lw=3.0, solid_capstyle="butt", zorder=4)
    a1.text(262, 5.2, "PRV open", color="#B2182B", fontsize=9, va="center", ha="left")
    a2.set_xlabel("Time after opening (s)")
    panel(a1, "a", "Pressure equalization", dx=-0.50)
    # b: deviation of the leakage from the mean of one group of 25 cases
    g = (z["location"] == "inlet") & (z["core_state"] == "BOC")
    assert g.sum() == 25
    q = z["Q"][g].astype(float)
    dev = (q - q.mean(0)) / 1e3
    for i, lv in enumerate(z["relief_delay_min"][g]):
        b.plot(T, dev[i], color=RELIEF[int(lv)], lw=0.8, zorder=2)
    for sg in (-1, 1):
        b.plot(c.time_s, sg * c.divergence_kg / 1e3, color="black", lw=1.4, ls=DASH["handover"], zorder=3)
    time_axis(b)
    b.set(ylim=(-6.2, 6.2), xlabel="Time after rupture (s)", ylabel="Deviation from mean (10\u00b3 kg)")
    b.set_yticks([-6, -3, 0, 3, 6], [minus(str(v)) for v in (-6, -3, 0, 3, 6)])
    panel(b, "b", "Effect of the relief delay", dx=-0.44)
    # c: mean error against the divergence at the same time
    s, line = c.iloc[::20], np.linspace(0, c.divergence_kg.max(), 50)
    for m in FOUR:
        d.plot(s.divergence_kg / 1e3, s[f"mae_{m}_kg"], ls="none", marker=MARK[m], ms=2.8, mew=0, alpha=0.42, color=COLORS[m], zorder=2)
        d.plot(line / 1e3, fit[m]["floor_kg"] + fit[m]["share"] * line, color=COLORS[m], ls=DASH[m], lw=1.5, zorder=3)
    d.set(xlabel="Divergence D(t) (10\u00b3 kg)", ylabel="Case-mean absolute error (kg)", ylim=(-25, 1000))
    d.margins(x=0.03)
    d.set_xticks([0, 1, 2, 3])
    thousands(d, "y", (0, 250, 500, 750, 1000))
    panel(d, "c", "Error and divergence", dx=-0.56)
    # d: mean signed error later than 240 s after the opening, by relief delay
    for k, m in enumerate(FOUR):
        v = late[late.model == m].sort_values("relief_delay_min")
        xx = v.relief_delay_min + (k - 1.5) * 0.12
        e.errorbar(xx, v.signed_error_kg, yerr=[v.signed_error_kg - v.ci_low, v.ci_high - v.signed_error_kg], color=COLORS[m], ls=DASH[m], lw=1.2,
                   marker=MARK[m], ms=4, mew=0, elinewidth=0.9, zorder=3)
    e.axhline(0, color="black", lw=0.6, zorder=1)
    e.set(xlabel="Relief delay (min)", ylabel="Late signed error (kg)", ylim=(-1050, 650), xlim=(5.6, 10.4))
    e.set_xticks(range(6, 11))
    thousands(e, "y", (-1000, -500, 0, 500))
    panel(e, "d", "Late error and relief delay", dx=-0.50)
    # e: trajectory MAE of the two handovers against the switching delay
    s42 = sw[sw.seed == 42]
    for m, key in (("random_forest", "handover"), ("knn", "handover_knn")):
        v = s42[s42.early_model == m].sort_values("switching_delay_s")
        f.plot(v.switching_delay_s, v.trajectory_mae_kg, color=COLORS[key], ls=DASH[key], lw=1.5, zorder=3)
        best = v.loc[v.trajectory_mae_kg.idxmin()]
        f.plot(best.switching_delay_s, best.trajectory_mae_kg, marker=MARK[key], ms=5, mew=0, color=COLORS[key], zorder=4)
    f.axhline(alone["lstm"], color=COLORS["lstm"], lw=1.1, zorder=2)
    f.text(-110, alone["lstm"] - 2.5, "LSTM alone", color=COLORS["lstm"], fontsize=9, ha="left", va="top")
    f.plot(p["fall"], np.full(len(p["fall"]), 139.5), ls="none", marker="|", ms=6, mew=0.7, color="#5F7382", alpha=0.65, zorder=3)
    f.text(305, 141.0, "end of the\nleak-rate fall", color="#5F7382", fontsize=9, ha="left", va="center", linespacing=0.95)
    f.set(xlabel="Switching delay \u0394 (s)", ylabel="Trajectory MAE (kg)", ylim=(135, 232), xlim=(-120, 620))
    f.set_xticks([0, 240, 480])
    f.set_yticks([140, 160, 180, 200, 220])
    panel(f, "e", "Switching delay", dx=-0.44)
    # f: early error against signal noise
    for m in FOUR:
        k = nz[nz.model == m].sort_values("noise_sd")
        h.fill_between(100 * k.noise_sd, k.ci_low, k.ci_high, color=COLORS[m], alpha=0.14, lw=0)
        h.plot(100 * k.noise_sd, k.mae_0_600_kg, color=COLORS[m], ls=DASH[m], marker=MARK[m], ms=4, mew=0, lw=1.3, zorder=3)
    h.set(xlabel="Noise SD (% of signal range)", ylabel="0\u2013600 s MAE (kg)")
    h.set_xticks(range(6))
    h.margins(x=0.04)
    h.set_ylim(0, None)
    panel(h, "f", "Early error and noise", dx=-0.56)
    for ax in (b, d, e, f, h):
        grid(ax)
    r = [Line2D([], [], color=RELIEF[lv], lw=1.6, label=f"{lv}") for lv in RELIEF]
    fig.legend(handles=[Line2D([], [], ls="none", label="Relief delay (min):")] + r + [Line2D([], [], color="black", ls=(0, (2.6, 1.2)), lw=1.4, label="\u00b1D(t)")],
               loc="lower left", ncol=7, bbox_to_anchor=(0.0, 0.028), columnspacing=0.6, handlelength=1.15, handletextpad=0.3)
    fig.legend(handles=model_handles(FOUR, marker=True), loc="lower right", ncol=4, bbox_to_anchor=(0.99, 0.028))
    fig.legend(handles=[Line2D([], [], color=GREY, lw=1.0, ls=(0, (1, 1.6)), label="Relief opening"), Line2D([], [], color=GREY, lw=0.9, ls=SWITCH, label="240 s after the opening")] +
               model_handles(["handover", "handover_knn"], marker=True), loc="lower center", ncol=4, bbox_to_anchor=(0.52, -0.008))
    export(fig, "fig16_physical_explanation")
    return fig

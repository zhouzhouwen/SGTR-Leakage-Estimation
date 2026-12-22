"""Figures 5-8 and 10-12: simulator response, model comparison, test cases, error envelope and permutation importance."""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation

from figure_style import (BOC, CATEGORIES, COLORS, CROSS_VALIDATION, DARK, DISPLAY, EOC, FINAL_EVALUATION, FOUR, GREY, GROUPS,
                          GROUP_COLOR, GROUP_LABEL, LABELS, PALE, RELIEF, SIM, T, W, box, event_handles, events, export, grid, jitter,
                          minus, near, npz, panel, style, thousands, time_axis)


def fig05():
    """Final cumulative leakage and the four design factors."""
    style()
    d = pd.read_csv(FINAL_EVALUATION / "reports/simulator_development_final_mass_by_case.csv")
    y = d.final_mass_kg.to_numpy(float)
    assert len(d) == 150 and near(y.min(), 27992.5) and near(y.max(), 40039.4)
    rng = np.random.default_rng(5)
    fig = plt.figure(figsize=(W, 2.95))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.12, 1.0, 1.42, 1.42, 0.74], wspace=0.20, left=0.075, right=0.995, bottom=0.18, top=0.87)
    ax = [fig.add_subplot(gs[0, 0])]
    ax += [fig.add_subplot(gs[0, k], sharey=ax[0]) for k in range(1, 5)]
    ax[0].hist(y / 1e3, bins=np.arange(27.5, 41.0, 0.75), orientation="horizontal", color=PALE, edgecolor="white", linewidth=0.7)
    ax[0].set(xlabel="Number of cases", ylabel="Final cumulative leakage (10\u00b3 kg)", ylim=(26.6, 40.8))
    ax[0].set_yticks(range(28, 42, 2))
    ax[0].set_xticks([0, 5, 10, 15])
    panel(ax[0], "a", "Distribution", dx=-0.42)
    spec = [("rupture_position", ["inlet", "top", "outlet"], ["Inlet", "Top", "Outlet"], "Rupture location", "", 2031.4, 0.109),
            ("isolation_delay_min", [1, 2, 3, 4, 5], list("12345"), "Isolation delay", "Delay after trip (min)", 2567.4, 0.126),
            ("relief_delay_min", [6, 7, 8, 9, 10], ["6", "7", "8", "9", "10"], "Relief delay", "Delay after trip (min)", 6517.6, 0.672),
            ("core_state", ["BOC", "EOC"], ["BOC", "EOC"], "Core state", "", 903.9, 0.026)]
    ss = ((y - y.mean()) ** 2).sum()
    for a, letter, (col, levels, names, title, xl, rng_pub, eta_pub) in zip(ax[1:], "bcde", spec):
        means = []
        for k, lv in enumerate(levels):
            v = y[(d[col] == lv).to_numpy()]
            c = RELIEF[lv] if col == "relief_delay_min" else {"BOC": BOC, "EOC": EOC}.get(lv, PALE)
            a.scatter(k + jitter(len(v), 0.22, rng), v / 1e3, s=9, color=c, alpha=0.9, lw=0, zorder=2)
            means.append(v.mean())
            a.plot([k - 0.32, k + 0.32], [v.mean() / 1e3] * 2, color="black", lw=1.6, solid_capstyle="butt", zorder=4)
        a.plot(range(len(levels)), np.array(means) / 1e3, color="black", lw=0.7, zorder=3)
        eta = sum((d[col] == lv).sum() * (mm - y.mean()) ** 2 for lv, mm in zip(levels, means)) / ss
        assert near(max(means) - min(means), rng_pub) and near(eta, eta_pub, 3)
        a.text(0.04, 0.012, f"\u03b7\u00b2 = {eta:.3f}", transform=a.transAxes, va="bottom", ha="left", fontsize=9)
        a.set_xticks(range(len(levels)))
        a.set_xticklabels(names)
        a.set_xlim(-0.6, len(levels) - 0.4)
        a.set_xlabel(xl)
        a.tick_params(labelleft=False)
        panel(a, letter, title, dx=-0.17)
    for a in ax:
        grid(a)
    export(fig, "fig05_final_leakage")
    return fig


def fig06():
    """Simulator-only associations between the signals and the leakage."""
    style()
    d = pd.read_csv(FINAL_EVALUATION / "reports/simulator_signal_target_association_summary.csv").set_index("feature")
    cols = ["median_within_case_level_spearman_rho", "median_within_case_60s_change_spearman_rho",
            "cross_case_mean_signal_vs_final_mass_spearman_rho"]
    R = d[cols]
    assert near(R.loc["nuetron flux(%)", cols[0]], -0.9996, 4) and near(R.loc["L-sg(a)", cols[1]], 0.7227, 4)
    assert sorted(sum(CATEGORIES, [])) == sorted(R.index)
    fig = plt.figure(figsize=(W, 6.35))
    ax = fig.add_subplot(fig.add_gridspec(1, 1, left=0.115, right=0.50, top=0.925, bottom=0.075)[0, 0])
    gs = fig.add_gridspec(3, 1, hspace=0.52, left=0.625, right=0.99, top=0.945, bottom=0.115)
    norm, cmap = mpl.colors.Normalize(-1, 1), mpl.colormaps["RdBu_r"]
    y, ticks, names = 0.0, [], []
    for cat in CATEGORIES:
        for s in cat:
            for j, c in enumerate(cols):
                v = R.loc[s, c]
                nan = np.isnan(v)
                ax.add_patch(mpl.patches.Rectangle((j, y), 1, 1, fc="#F0F0F0" if nan else cmap(norm(v)), ec="white", lw=0.8))
                txt = ("constant" if j == 1 else "") if nan else minus(f"{round(v, 2) + 0.0:.2f}")
                ax.text(j + 0.5, y + 0.54, txt, ha="center", va="center", fontsize=8, color=GREY if nan else "white" if abs(v) > 0.62 else "black")
            ticks.append(y + 0.5)
            names.append(DISPLAY.get(s, s))
            y += 1
        y += 0.42
    ax.set_xlim(0, 3)
    ax.set_ylim(y - 0.42, 0)
    ax.set_yticks(ticks)
    ax.set_yticklabels(names)
    ax.set_xticks([])
    for j, (l1, l2) in enumerate((("Level vs", "leakage"), ("60 s change vs", "increment"), ("Case mean vs", "final leakage"))):
        for k, txt in enumerate((l2, l1)):
            ax.text(j + 0.5, 1, txt, transform=ax.get_xaxis_transform() + ScaledTranslation(0, 0.06 + 0.145 * k, fig.dpi_scale_trans),
                    ha="center", va="baseline", fontsize=9)
    ax.tick_params(length=0, pad=3)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(0, 1, "a", transform=ax.transAxes + ScaledTranslation(-0.80, 0.22, fig.dpi_scale_trans), fontsize=11.5, fontweight="bold", va="baseline")
    cax = ax.inset_axes([0.12, -0.030, 0.76, 0.013])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", ticks=[-1, -0.5, 0, 0.5, 1])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, pad=2)
    cb.set_label("Spearman \u03c1", labelpad=1)
    z = npz("signals")
    pos = {n: i for i, n in enumerate(z["names"])}
    spec = [("a-SI", 1.0, "Mean a-SI flow (kg s$^{-1}$)", "Safety-injection flow", 0.9315),
            ("L-sg(b)", 1.0, "Mean L-sg(b) (%)", "Steam generator B level", 0.8194),
            ("P-sg(b)", 1e-6, "Mean P-sg(b) (MPa)", "Steam generator B pressure", 0.7802)]
    for k, (s, scale, xl, title, pub) in enumerate(spec):
        a = fig.add_subplot(gs[k, 0])
        x, f = z["case_mean"][:, pos[s]] * scale, z["final_leakage_kg"] / 1e3
        rho = np.corrcoef(pd.Series(x).rank(), pd.Series(f).rank())[0, 1]
        assert near(rho, pub, 4)
        for lv, c in RELIEF.items():
            q = z["relief_delay_min"] == lv
            a.scatter(x[q], f[q], s=16, color=c, lw=0.3, edgecolor="white", label=f"{lv}", zorder=3)
        a.text(0.03, 0.97, f"\u03c1 = {rho:.4f}", transform=a.transAxes, va="top", ha="left", bbox={"fc": "white", "ec": "none", "pad": 1.2}, zorder=2)
        a.set(xlabel=xl, ylabel="Final leakage (10\u00b3 kg)", ylim=(27, 41))
        a.set_yticks([28, 32, 36, 40])
        a.margins(x=0.05)
        grid(a)
        panel(a, "bcd"[k], title, dx=-0.42)
    h = [Line2D([], [], ls="none", label="Relief delay (min):")] + [Line2D([], [], marker="o", ls="none", ms=5, color=c, label=str(lv)) for lv, c in RELIEF.items()]
    a.legend(handles=h, loc="upper center", ncol=6, bbox_to_anchor=(0.44, -0.29), handletextpad=0.0, columnspacing=0.55, handlelength=1.1)
    export(fig, "fig06_signal_associations")
    return fig


def _trajectories(fig, spec, cases, letters, err_lim, err_ticks, letter_dx=-0.42):
    """Two rows (leakage and signed error) and one column per case."""
    top = bot = None
    for k, (title, Q, P, ev) in enumerate(cases):
        a = fig.add_subplot(spec[0, k], sharey=top)
        b = fig.add_subplot(spec[1, k], sharex=a, sharey=bot)
        top, bot = top or a, bot or b
        a.plot(T, Q / 1e3, color=SIM, lw=4.2, solid_capstyle="round", zorder=2)
        for m in ("knn", "tcn", "random_forest", "lstm"):
            a.plot(T, P[m] / 1e3, color=COLORS[m], lw=0.9, zorder=3)
            b.plot(T, P[m] - Q, color=COLORS[m], lw=0.9, zorder=3)
            assert err_lim[0] < (P[m] - Q).min() and (P[m] - Q).max() < err_lim[1], (title, m, (P[m] - Q).min(), (P[m] - Q).max())
        b.axhline(0, color="black", lw=0.6, zorder=2)
        for ax in (a, b):
            events(ax, ev[1], ev[2])
            time_axis(ax)
            grid(ax)
        a.set_ylim(0, 40)
        a.set_yticks([0, 10, 20, 30, 40])
        b.set_ylim(*err_lim)
        thousands(b, "y", err_ticks)
        b.set_xlabel("Time after rupture (s)")
        a.tick_params(labelbottom=False, labelleft=k == 0)
        b.tick_params(labelleft=k == 0)
        if k == 0:
            a.set_ylabel("Leakage (10\u00b3 kg)")
            b.set_ylabel("Signed error (kg)")
            fig.align_ylabels([a, b])
        panel(a, letters[k], title, dx=letter_dx if k == 0 else -0.17)


def _line_legend(fig, y):
    h = [Line2D([], [], color=SIM, lw=4.2, label="Simulator")] + [Line2D([], [], color=COLORS[m], lw=1.5, label=LABELS[m]) for m in FOUR]
    fig.legend(handles=h + event_handles(), loc="lower center", ncol=7, bbox_to_anchor=(0.5, y))


def fig07():
    """Development comparison: case-level errors and three example cases (raw out-of-fold predictions)."""
    style()
    z = npz("oof")
    m0 = pd.read_csv(CROSS_VALIDATION / "reports/oof_case_metrics.csv")
    pub = {"lstm": 225.4, "tcn": 599.1, "random_forest": 223.8, "knn": 362.5}
    rng = np.random.default_rng(7)
    fig = plt.figure(figsize=(W, 4.15))
    outer = fig.add_gridspec(1, 2, width_ratios=[0.95, 3.0], wspace=0.22, left=0.075, right=0.985, top=0.92, bottom=0.185)
    ax = fig.add_subplot(outer[0, 0])
    for k, m in enumerate(FOUR):
        v = m0[m0.model == m].groupby("case_id").trajectory_mae_kg.mean().to_numpy()
        assert len(v) == 150 and near(v.mean(), pub[m]) and near(np.abs(z[f"P_{m}"] - z["Q"]).mean(), pub[m])
        ax.scatter(k + jitter(len(v), 0.27, rng), v, s=5, color=COLORS[m], alpha=0.40, lw=0, zorder=2)
        box(ax, k, v, 0.27)
        ax.plot(k, v.mean(), marker="D", ms=4.2, mfc="white", mec="black", mew=0.9, zorder=5)
    ax.set_xticks(range(4))
    ax.set_xticklabels([LABELS[m] for m in FOUR])
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(0, 1500)
    thousands(ax, "y", range(0, 1501, 250))
    ax.set_ylabel("Trajectory MAE by case (kg)")
    grid(ax)
    panel(ax, "a", "Development cases", dx=-0.47)
    cases = []
    for j, c in enumerate(["grape-sgtr-i_0308_b", "grape-sgtr-o_0308_e", "grape-sgtr-t_0308_b"]):
        i = list(z["cases"]).index(c)
        cases.append((f"Development case {j + 1}", z["Q"][i], {m: z[f"P_{m}"][i] for m in FOUR}, (z["trip_s"][i], z["isolation_s"][i], z["relief_s"][i])))
    _trajectories(fig, outer[0, 1].subgridspec(2, 3, hspace=0.14, wspace=0.17), cases, "bcd", (-2100, 2100), (-2000, -1000, 0, 1000, 2000))
    _line_legend(fig, -0.005)
    export(fig, "fig07_development_comparison")
    return fig


def fig08():
    """Test cases 1-3: cumulative-maximum-corrected predictions and signed errors."""
    style()
    z = npz("test")
    for m, v in {"lstm": 163.3, "tcn": 320.5, "random_forest": 190.2, "knn": 464.0}.items():
        assert near(np.abs(z[f"P_{m}"] - z["Q"]).mean(), v)
    cases = [(f"Test case {j + 1}", z["Q"][j], {m: z[f"P_{m}"][j] for m in FOUR}, z["events"][j]) for j in range(3)]
    fig = plt.figure(figsize=(W, 3.95))
    spec = fig.add_gridspec(2, 3, hspace=0.14, wspace=0.11, left=0.085, right=0.985, top=0.92, bottom=0.195)
    _trajectories(fig, spec, cases, "abc", (-1300, 1300), (-1000, -500, 0, 500, 1000), letter_dx=-0.52)
    _line_legend(fig, -0.005)
    export(fig, "fig08_test_cases")
    return fig


def fig10():
    """Static 90% envelope of all models and the LSTM errors of the test cases against it."""
    style()
    d = pd.read_csv(FINAL_EVALUATION / "reports/oof_cummax_empirical_absolute_error_envelope.csv")
    z = npz("test")
    pub = {"lstm": 564.8, "tcn": 1135.6, "knn": 793.6, "random_forest": 520.2}
    cov = [98.0, 91.9, 97.2]
    fig = plt.figure(figsize=(W, 2.95))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.30, left=0.085, right=0.985, top=0.88, bottom=0.265)
    a, b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    R = {}
    for m in ("tcn", "knn", "random_forest", "lstm"):
        q = d[d.model == m].sort_values("time_position").q90_absolute_error_kg.to_numpy()
        assert len(q) == 34 and near(q.mean(), pub[m])
        R[m] = q
        a.step(np.r_[np.arange(34) * 60, 2000], np.r_[q, q[-1]], where="post", color=COLORS[m], lw=1.4, label=LABELS[m])
    a.set(xlim=(0, 2000), ylim=(0, 1900), xlabel="Time after rupture (s)", ylabel="90th-percentile absolute error (kg)")
    thousands(a, "y", (0, 500, 1000, 1500))
    panel(a, "a", "Envelope by sequence position", dx=-0.52)
    r = R["lstm"][T // 60]
    b.fill_between(T, -r, r, color=COLORS["lstm"], alpha=0.13, lw=0, step="post", zorder=1)
    shades = ["#003F63", "#2E8BC0", "#7DB9DE"]
    styles = ["-", (0, (4, 1.3)), (0, (1.4, 1.0))]
    for j in range(3):
        e = z["P_lstm"][j] - z["Q"][j]
        c = 100 * np.mean(np.abs(e) <= r)
        assert near(c, cov[j])
        b.plot(T, e, color=shades[j], ls=styles[j], lw=1.2, zorder=3, label=f"{j + 1} ({c:.1f}%)")
    b.axhline(0, color="black", lw=0.6, zorder=2)
    b.set(xlim=(0, 2000), ylim=(-1100, 1100), xlabel="Time after rupture (s)", ylabel="Signed LSTM error (kg)")
    thousands(b, "y", (-1000, -500, 0, 500, 1000))
    panel(b, "b", "LSTM errors in the test cases", dx=-0.52)
    for q in (a, b):
        time_axis(q, range(0, 2001, 500), inward=False)
        grid(q)
    h, l = a.get_legend_handles_labels()
    o = [l.index(LABELS[m]) for m in FOUR]
    a.legend([h[i] for i in o], [l[i] for i in o], loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=4, columnspacing=1.0, handlelength=1.6)
    h, l = b.get_legend_handles_labels()
    b.legend([Line2D([], [], ls="none")] + h, ["Test case (coverage):"] + l, loc="upper center", bbox_to_anchor=(0.42, -0.24), ncol=4,
             columnspacing=0.8, handlelength=1.5, handletextpad=0.35)
    export(fig, "fig10_static_envelope")
    return fig


def fig11():
    """Whole-case signal-group permutation importance by model."""
    style()
    d = pd.read_csv(FINAL_EVALUATION / "reports/whole_case_group_permutation_summary.csv").set_index(["model", "group"])
    pub = {("lstm", "steam_generator_state"): 1299.8, ("lstm", "steam_and_feedwater_controls"): 850.7, ("lstm", "pressurizer"): 565.8,
           ("tcn", "steam_generator_state"): 1206.9, ("random_forest", "primary_thermal_hydraulics"): 558.5,
           ("knn", "steam_and_feedwater_controls"): 309.8}
    for k, v in pub.items():
        assert near(d.loc[k, "mean_mae_increase_kg"], v)
    fig, axes = plt.subplots(1, 4, figsize=(W, 2.75), sharey=True)
    fig.subplots_adjust(left=0.165, right=0.985, top=0.88, bottom=0.185, wspace=0.13)
    y = np.arange(len(GROUPS))[::-1]
    for k, (ax, m) in enumerate(zip(axes, FOUR)):
        v = d.loc[m].loc[GROUPS]
        ax.barh(y, v.mean_mae_increase_kg, height=0.62, color=COLORS[m], alpha=0.85 if m != "random_forest" else 0.8, zorder=2)
        ax.errorbar(v.mean_mae_increase_kg, y, xerr=v.standard_deviation_kg, fmt="none", ecolor="black", elinewidth=0.9, capsize=2.2, capthick=0.9, zorder=3)
        ax.set_xlim(0, 1650)
        thousands(ax, "x", (0, 500, 1000, 1500))
        ax.set_yticks(y)
        ax.set_yticklabels([GROUP_LABEL[g] for g in GROUPS], linespacing=0.95)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, 5.6)
        grid(ax, "x")
        panel(ax, "abcd"[k], LABELS[m], dx=-1.08 if k == 0 else -0.15)
    fig.supxlabel("Increase in trajectory MAE (kg)", x=0.575, y=0.015, fontsize=9.5)
    export(fig, "fig11_group_permutation")
    return fig


def fig12():
    """Individual permutation importance of the LSTM and its relation to the simulator-only association."""
    style()
    d = pd.read_csv(FINAL_EVALUATION / "reports/lstm_individual_permutation_summary.csv").sort_values("mean_mae_increase_kg", ascending=False).reset_index(drop=True)
    s = pd.read_csv(FINAL_EVALUATION / "reports/simulator_signal_target_association_summary.csv").set_index("feature")
    for n, v in (("L-sg(a)", 897.0), ("a-MDAFW", 391.0), ("b-MSRV", 386.6), ("P-sg(b)", 326.8), ("P-prz", 296.0), ("P-RCS(b)", 271.1)):
        assert near(d.set_index("feature").loc[n, "mean_mae_increase_kg"], v)
    fig = plt.figure(figsize=(W, 3.35))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.98], wspace=0.30, left=0.105, right=0.985, top=0.90, bottom=0.265)
    a, b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    q = d.head(12)
    y = np.arange(12)[::-1]
    a.barh(y, q.mean_mae_increase_kg, height=0.66, color=[GROUP_COLOR[g] for g in q.group], zorder=2)
    a.errorbar(q.mean_mae_increase_kg, y, xerr=q.standard_deviation_kg, fmt="none", ecolor="black", elinewidth=0.9, capsize=2.2, capthick=0.9, zorder=3)
    a.set_yticks(y)
    a.set_yticklabels([DISPLAY.get(f, f) for f in q.feature])
    a.tick_params(axis="y", length=0)
    a.set(xlim=(0, 1050), ylim=(-0.65, 11.65), xlabel="Increase in trajectory MAE (kg)")
    thousands(a, "x", (0, 250, 500, 750, 1000))
    grid(a, "x")
    panel(a, "a", "Twelve most important signals", dx=-0.72)
    rho = s.cross_case_mean_signal_vs_final_mass_spearman_rho.abs()
    lab = {"L-sg(a)": (-7, 0, "right"), "a-MDAFW": (0, 6, "center"), "b-MSRV": (0, 6, "center"), "P-sg(b)": (6, -9, "left"), "P-prz": (-6, 2, "right"),
           "P-RCS(b)": (6, -7, "left"), "a-SI": (-2, 6, "center"), "L-sg(b)": (3, -12, "left")}
    for _, r in d.iterrows():
        x = rho[r.feature]
        if np.isnan(x):
            continue
        b.scatter(x, r.mean_mae_increase_kg, s=22, color=GROUP_COLOR[r.group], lw=0.4, edgecolor="white", zorder=3)
        if r.feature in lab:
            dx, dy, ha = lab[r.feature]
            b.annotate(DISPLAY.get(r.feature, r.feature), (x, r.mean_mae_increase_kg), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center" if dy == 0 else "baseline",
                       fontsize=9, color=DARK)
    b.set(xlim=(-0.03, 1.0), ylim=(-40, 1000), xlabel="|Spearman \u03c1| of case mean and final leakage", ylabel="Increase in trajectory MAE (kg)")
    thousands(b, "y", (0, 250, 500, 750, 1000))
    grid(b)
    panel(b, "b", "Importance and simulator association", dx=-0.52)
    h = [mpl.patches.Patch(color=GROUP_COLOR[g], label=GROUP_LABEL[g].replace("-\n", "-").replace("\n", " ")) for g in
         ("steam_generator_state", "steam_and_feedwater_controls", "pressurizer", "primary_thermal_hydraulics", "inventory_and_safety_injection", "reactor_state")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01), handlelength=1.1, columnspacing=1.6)
    export(fig, "fig12_lstm_permutation")
    return fig

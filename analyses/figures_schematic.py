"""Figs. 1, 3 and 4: accident sequence and database design, sequence construction, and structure of the estimators.

The curves, signals and event times come from one development case (outputs/analyses/figure_data/schematic.npz, the case of Fig. 2c).
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

from figure_style import CATEGORIES, COLORS, GREY, LIGHT, RELIEF, W, events, export, grid, npz, panel, style, thousands

RED, HOT, COLD, WATER, STEEL = "#B2182B", "#D88C7F", "#7FA9C9", "#DCEAF3", "#4A5A68"
AUTO, OPER = "#A6A6A6", "#1F7F79"          # automatic actions, operator actions


def arrow(ax, a, b, color="black", lw=1.0, size=7, style_="-|>", rad=0.0, z=5, ls="-") -> None:
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style_, mutation_scale=size, color=color, lw=lw, ls=ls, zorder=z, shrinkA=0, shrinkB=0,
                                 connectionstyle=f"arc3,rad={rad}"))


def rbox(ax, x, y, w, h, fc="white", ec=STEEL, lw=0.9, r=0.04, z=3) -> None:
    ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}", fc=fc, ec=ec, lw=lw, zorder=z))


def valve(ax, x, y, s=0.075, fc="white", vertical=False) -> None:
    """Bow-tie valve symbol; filled when closed."""
    p = np.array([[-1, -0.8], [-1, 0.8], [1, -0.8], [1, 0.8]]) * s
    if vertical:
        p = p[:, ::-1]
    ax.add_patch(Polygon(p + [x, y], closed=True, fc=fc, ec="black", lw=0.9, zorder=6))


# ------------------------------------------------------------------------------------------------------------------ Fig. 1
def steam_generator(ax, x0: float, mirror: int, title: str, ruptured: bool) -> None:
    """U-tube steam generator; the hot (inlet) side faces the reactor. Units are inches."""
    X = lambda u: x0 + mirror * u
    yb, ys = 0.42, 1.98                                         # tube sheet, bottom of the dome cap
    shell = [(X(-0.40), yb), (X(-0.40), 1.42), (X(-0.50), 1.58), (X(-0.50), ys), (X(0.50), ys), (X(0.50), 1.58), (X(0.40), 1.42), (X(0.40), yb)]
    ax.add_patch(Polygon(shell, closed=True, fc="#F7F8F9", ec="none", zorder=1))
    ax.add_patch(Ellipse((x0, ys), 1.0, 0.34, fc="#F7F8F9", ec=STEEL, lw=1.1, zorder=0.9))
    ax.add_patch(Rectangle((x0 - 0.40, yb), 0.80, 1.0, fc=WATER, ec="none", zorder=1.1))
    ax.add_patch(Polygon([(x0 - 0.40, 1.42), (x0 - 0.45, 1.50), (x0 + 0.45, 1.50), (x0 + 0.40, 1.42)], closed=True, fc=WATER, ec="none", zorder=1.1))
    ax.plot(*zip(*shell[:4]), color=STEEL, lw=1.1, zorder=2)
    ax.plot(*zip(*shell[4:]), color=STEEL, lw=1.1, zorder=2)
    # channel head with the divider plate: hot side towards the reactor
    th = np.linspace(np.pi, 2 * np.pi, 60)
    head = np.c_[x0 + 0.40 * np.cos(th), yb + 0.26 * np.sin(th)]
    left, right = head[:30], head[30:]
    hot, cold = (right, left) if mirror < 0 else (left, right)
    for part, c in ((hot, HOT), (cold, COLD)):
        ax.add_patch(Polygon(np.vstack([[x0, yb], part, [x0, yb]]), closed=True, fc=c, ec="none", alpha=0.75, zorder=1))
    ax.plot(head[:, 0], head[:, 1], color=STEEL, lw=1.1, zorder=2)
    ax.plot([x0, x0], [yb, yb - 0.26], color=STEEL, lw=1.0, zorder=2)
    ax.plot([x0 - 0.40, x0 + 0.40], [yb, yb], color=STEEL, lw=2.4, solid_capstyle="butt", zorder=3)
    # U-tubes, coloured from the inlet (hot) to the outlet (cold) side
    cmap = mpl.colors.LinearSegmentedColormap.from_list("t", [HOT, "#B9A3A8", COLD])
    for half, top in ((0.10, 0.92), (0.24, 1.06)):
        s = np.linspace(0, np.pi, 40)
        px = np.r_[-half, -half * np.cos(s), half]
        py = np.r_[yb, top + half * np.sin(s), yb]
        m = len(px)
        for i in range(m - 1):
            ax.plot([X(px[i]), X(px[i + 1])], [py[i], py[i + 1]], color=cmap(i / (m - 2)), lw=2.6 if half > 0.2 else 1.8, solid_capstyle="round", zorder=3)
    ax.text(x0, 1.83, title, ha="center", va="center", fontsize=9, linespacing=1.0, zorder=4)
    if ruptured:
        for u, v, lab in ((-0.24, 0.66, "inlet"), (0.0, 1.30, "top"), (0.24, 0.66, "outlet")):
            ax.scatter([X(u)], [v], marker="X", s=44, color=RED, ec="white", lw=0.5, zorder=8)
            side = 1 if lab != "outlet" else -1
            ax.plot([X(u) + side * 0.07, x0 + side * 0.50], [v, v], color=RED, lw=0.7, zorder=7)
            ax.text(x0 + side * 0.53, v, lab, color=RED, fontsize=9, ha="left" if side > 0 else "right", va="center")


def fig01():
    """Ruptured and intact trains, database design and event sequence of one case."""
    style()
    z = npz("schematic")
    ev = {k[6:]: z[k] for k in z if k.startswith("event_")}
    H = 5.60
    fig = plt.figure(figsize=(W, H))
    axes = lambda x, y, w, h, **k: fig.add_axes([x / W, y / H, w / W, h / H], **k)
    # ---- a: sketch (units: inches)
    ax = axes(0.02, 2.67, 4.25, 2.80)
    ax.set(xlim=(0, 4.25), ylim=(0, 2.80))
    ax.set_aspect("equal")
    ax.axis("off")
    xa, xb, xr = 1.00, 3.20, 2.10
    steam_generator(ax, xa, -1, "Ruptured\nSG", True)
    steam_generator(ax, xb, 1, "Intact\nSG", False)
    rbox(ax, xr - 0.20, 0.03, 0.40, 0.92, fc="#EFEFEF", r=0.10)
    ax.text(xr, 0.49, "Reactor", ha="center", va="center", fontsize=9, rotation=90)
    for x0, sg, name in ((xa, 1, "Loop A"), (xb, -1, "Loop B")):
        hot = [(xr - sg * 0.21, 0.30), (x0 + sg * 0.36, 0.30)]                                      # reactor to inlet plenum
        cold = [(x0 - sg * 0.20, 0.20), (x0 - sg * 0.20, 0.09), (xr - sg * 0.21, 0.09)]              # outlet plenum to reactor
        ax.plot(*zip(*hot), color=HOT, lw=3.4, solid_capstyle="butt", zorder=0.8)
        ax.plot(*zip(*cold), color=COLD, lw=3.4, solid_capstyle="butt", solid_joinstyle="round", zorder=0.8)
        ax.text((xr - sg * 0.21 + x0 + sg * 0.40) / 2, 0.44, name, ha="center", va="center", fontsize=9)
    # steam lines: isolation valve of the ruptured SG closed, relief valve of the intact SG open
    ys = 2.33
    for x0, sg in ((xa, 1), (xb, -1)):
        ax.plot([x0, x0, xr - sg * 0.36], [2.15, ys, ys], color=STEEL, lw=1.6, solid_joinstyle="round", zorder=0.8)
    ax.text(xr, ys, "Turbine", ha="center", va="center", fontsize=9)
    ax.plot([xb, 3.80, 3.80], [ys, ys, 2.40], color=STEEL, lw=1.6, zorder=0.8)
    arrow(ax, (3.80, 2.50), (3.80, 2.78), color=STEEL, lw=1.6, size=9)
    ax.plot([xa, 0.42, 0.42], [ys, ys, 2.56], color=STEEL, lw=1.6, zorder=0.8)
    valve(ax, 0.42, 2.47, fc="black", vertical=True)
    ax.text(0.31, 2.47, "MSRV", ha="right", va="center", fontsize=9)
    valve(ax, 1.38, ys, fc="black")
    valve(ax, xb - 0.38, ys)
    valve(ax, 3.80, 2.47, vertical=True)
    for x_, ha, l1, l2 in ((1.38, "center", "MSIV closed", "1\u20135 min after trip"), (3.68, "right", "MSRV opened", "6\u201310 min after trip")):
        ax.text(x_, 2.60, l1, ha=ha, va="baseline", fontsize=9, color=OPER)
        ax.text(x_, 2.465, l2, ha=ha, va="baseline", fontsize=9, color=OPER)
    head = lambda x, y, letter, title, dx=0.30: (fig.text(x / W, y / H, letter, fontsize=11.5, fontweight="bold", va="baseline"),
                                                 fig.text((x + dx) / W, y / H, title, fontsize=10, va="baseline"))
    head(0.02, 5.47, "a", "Ruptured and intact steam generators")
    # ---- b: full-factorial grid and the test cases
    ax = axes(4.95, 3.17, 2.17, 1.88)
    for rel in range(6, 11):
        ax.scatter([rel] * 5, range(1, 6), s=62, color=RELIEF[rel], lw=0, zorder=3)
    for k, (rel, iso, lab) in enumerate(((7.5, 2.5, "inlet, BOC"), (7.5, 3.5, "top, EOC"), (6.5, 4.5, "outlet, EOC")), 1):
        ax.scatter([rel], [iso], marker="D", s=62, fc="white", ec="black", lw=1.0, zorder=4)
        ax.text(rel, iso - 0.02, str(k), ha="center", va="center", fontsize=8, zorder=5)
    ax.set(xlim=(5.5, 10.5), ylim=(0.5, 5.5), xlabel="Relief delay after trip (min)", ylabel="Isolation delay after trip (min)")
    ax.set_xticks(range(6, 11))
    ax.set_yticks(range(1, 6))
    grid(ax, "both")
    head(4.50, 5.47, "b", "Database design")
    fig.legend(handles=[Line2D([], [], marker="o", ls="none", ms=7, color=RELIEF[8], mew=0, label="6 development cases"),
                        Line2D([], [], marker="D", ls="none", ms=6.2, mfc="white", mec="black", label="Test cases 1\u20133")],
               loc="center", ncol=2, bbox_to_anchor=(5.92 / W, 5.25 / H), columnspacing=0.8, handletextpad=0.2)
    # ---- c: event sequence of one case
    x0, w = 1.62, 5.05
    top, low = axes(x0, 1.38, w, 1.08), axes(x0, 0.42, w, 0.90)
    trip = ev["trip"][0]
    rows = [("Reactor trip", [(trip, 2000, 1.0)], AUTO, None), ("Safety injection", [(*ev["si"], 1.0)], AUTO, None),
            ("Ruptured-SG isolation", [(ev["isolation"][0], 2000, 1.0)], OPER, (trip + 60, trip + 300)),
            ("Intact-SG relief valve", [(ev["relief"][0], ev["throttle"][0], 1.0), (ev["throttle"][0], 2000, 0.3)], OPER, (trip + 360, trip + 600)),
            ("Ruptured-SG relief valve", [(*ev["msrv_a"], 1.0)], AUTO, None),
            ("Pressurizer relief valve", [(*ev["prv"], 1.0)], OPER, None)]
    for k, (lab, bars, c, span) in enumerate(rows):
        for a_, b_, h in bars:
            top.add_patch(Rectangle((a_, k + 0.33 - 0.66 * h), b_ - a_, 0.66 * h, fc=c, ec="none", zorder=3))
        if span:
            top.plot(span, [k + 0.02] * 2, color="black", lw=0.9, zorder=5)
            for v in np.linspace(*span, 5):
                top.plot([v, v], [k - 0.12, k + 0.16], color="black", lw=0.9, zorder=5)
    top.set(xlim=(0, 2000), ylim=(5.55, -0.55))
    top.set_yticks(range(6), [r[0] for r in rows])
    top.tick_params(axis="y", length=0)
    top.tick_params(axis="x", labelbottom=False, length=0)
    for sp in ("left", "bottom"):
        top.spines[sp].set_visible(False)
    for k in range(6):
        top.axhline(k + 0.5, color=LIGHT, lw=0.6, zorder=0)
    t = np.arange(1, 2001)
    low.fill_between(t, 0, z["rate"][1:], color="#C9D6DF", lw=0, zorder=2)
    low.set(xlim=(0, 2000), ylim=(0, 60), xlabel="Time after rupture (s)", ylabel="Leak rate\n(kg s$^{-1}$)")
    low.set_yticks([0, 20, 40, 60])
    thousands(low, "x", (0, 500, 1000, 1500, 2000))
    right = low.twinx()
    right.plot(np.arange(2001), z["Q"] / 1e3, color="black", lw=1.5, zorder=4)
    right.set(ylim=(0, 36), ylabel="Leakage\n(10\u00b3 kg)")
    right.set_yticks([0, 12, 24, 36])
    right.spines["right"].set_visible(True)
    events(top, ev["isolation"][0], ev["relief"][0])
    events(right, ev["isolation"][0], ev["relief"][0])
    low.text(500, 9.5, "leak rate", color="#5F7382", fontsize=9, ha="center", va="center", zorder=5)
    right.text(1180, 31.2, "cumulative leakage", fontsize=9, ha="center", va="bottom", zorder=5)
    head(0.02, 2.55, "c", "Event sequence with an isolation delay of 3 min and a relief delay of 8 min")
    export(fig, "fig01_sequence_design")
    return fig


# ------------------------------------------------------------------------------------------------------------------ Fig. 3
CATEGORY_NAMES = ["Neutronics", "Coolant temperatures", "Primary pressure, level", "Charging, letdown", "Safety injection",
                  "SG pressure, level", "Valve status", "Feedwater flows", "Steam flows"]      # Table 3


def fig03():
    """Phase-shifted sampling, the input matrix of one sequence and its target."""
    style()
    z = npz("schematic")
    names = list(z["names"])
    H, POS = 5.0, 20                                              # POS: example position of the causal estimate
    fig = plt.figure(figsize=(W, H))
    axes = lambda x, y, w, h, **k: fig.add_axes([x / W, y / H, w / W, h / H], **k)
    # ---- a: observation times of the 60 sequences
    d = np.arange(60)
    t = d[:, None] + 60 * np.arange(34)[None]
    real = t <= 2000
    assert (real.sum(1)[:21] == 34).all() and (real.sum(1)[21:] == 33).all()
    left, right = axes(0.80, 3.32, 3.42, 1.32), axes(4.34, 3.32, 2.78, 1.32)
    dd = np.repeat(d[:, None], 34, 1)
    for ax in (left, right):
        ax.scatter(t[real], dd[real], s=2.6, color="#9DB4C4", lw=0, zorder=2)
        ax.scatter(t[~real], dd[~real], s=5, facecolors="none", edgecolors=RED, lw=0.5, zorder=2)
        for r in (0, 20, 59):
            ax.axhline(r, color=LIGHT, lw=0.6, zorder=0)
            m = real[r]
            ax.scatter(t[r][m], dd[r][m], s=15, color="black", lw=0, zorder=4)
            ax.scatter(t[r][~m], dd[r][~m], s=17, facecolors="white", edgecolors=RED, lw=1.1, zorder=4)
        ax.set_ylim(-4, 63)
    left.set_xlim(-12, 425)
    right.set_xlim(1748, 2103)
    thousands(left, "x", (0, 60, 120, 180, 240, 300, 360, 420))
    thousands(right, "x", (1800, 1860, 1920, 1980, 2040))
    left.set_yticks([0, 20, 40, 59])
    left.set_ylabel("Phase shift $d$ (s)")
    right.spines["left"].set_visible(False)
    right.tick_params(left=False, labelleft=False)
    right.axvline(2000, color=RED, lw=0.9, zorder=1)
    right.text(1996, 64.5, "end of transient", color=RED, fontsize=9, ha="right", va="bottom")
    right.text(2045, 40, "padded", color=RED, fontsize=9, ha="left", va="center")
    for ax, x_ in ((left, 1.0), (right, 0.0)):                    # break marks
        ax.plot([x_ - 0.012 / 1, x_ + 0.012], [-0.045, 0.045], transform=ax.transAxes, color="black", lw=0.8, clip_on=False)
    fig.text(3.96 / W, 2.97 / H, "Time after rupture (s)", ha="center", va="center", fontsize=9.5)
    panel(left, "a", "Observation times of the 60 sequences of one transient", dx=-0.72)
    # ---- b: input matrix of the sequence with d = 0
    order = [names.index(n) for c in CATEGORIES for n in c]
    X = z["scaled"][60 * np.arange(34)][:, order].T
    ax = axes(1.62, 0.55, 2.42, 1.95)
    im = ax.imshow(X, aspect="auto", cmap="Blues", vmin=0, vmax=1, extent=(0.5, 34.5, 34, 0), interpolation="nearest")
    ax.add_patch(Rectangle((POS + 0.5, 0), 34 - POS, 34, fc="white", alpha=0.62, ec="none", zorder=3))
    edges = np.cumsum([0] + [len(c) for c in CATEGORIES])
    for e in edges[1:-1]:
        ax.axhline(e, color="#A8A8A8", lw=0.6, zorder=4)
    ax.axvline(POS + 0.5, color="black", lw=1.1, zorder=5)
    ax.set_yticks((edges[:-1] + edges[1:]) / 2, CATEGORY_NAMES)
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([1, 10, 20, 34])
    ax.set_xlabel("Sequence position $t$")
    for sp in ax.spines.values():
        sp.set(visible=True, color="#A8A8A8", linewidth=0.6)
    ax.text(POS + 0.1, -0.7, f"inputs for $t$ = {POS}", ha="right", va="bottom", fontsize=9)
    cax = axes(4.12, 0.55, 0.09, 1.95)
    cb = fig.colorbar(im, cax=cax, ticks=[0, 0.5, 1])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2)
    cb.set_label("Scaled signal", labelpad=5)
    panel(ax, "b", "Input matrix, $d$ = 0 s", dx=-1.54, pad=18)
    # ---- c: target at the same times
    ax = axes(5.30, 0.55, 1.82, 1.95)
    tt = 60 * np.arange(34)
    ax.plot(np.arange(2001), z["Q"] / 1e3, color="#C9C9C9", lw=2.6, zorder=1)
    ax.scatter(tt, z["Q"][tt] / 1e3, s=13, color="#5F7382", lw=0, zorder=3)
    ax.scatter([tt[POS - 1]], [z["Q"][tt[POS - 1]] / 1e3], s=42, facecolors="white", edgecolors="black", lw=1.3, zorder=4)
    ax.annotate(f"output for $t$ = {POS}", (tt[POS - 1], z["Q"][tt[POS - 1]] / 1e3 - 1.6), (tt[POS - 1], 17.5), ha="center", va="top", fontsize=9,
                arrowprops=dict(arrowstyle="-", lw=0.8, color="black", shrinkA=1, shrinkB=1))
    ax.set(ylim=(0, 36), xlabel="Time after rupture (s)", ylabel="Cumulative leakage (10\u00b3 kg)")
    ax.set_xlim(-40, 2040)
    thousands(ax, "x", (0, 1000, 2000))
    ax.set_yticks([0, 12, 24, 36])
    grid(ax)
    panel(ax, "c", "Target at the same times", dx=-0.52, pad=18)
    export(fig, "fig03_sequence_construction")
    return fig


# ------------------------------------------------------------------------------------------------------------------ Fig. 4
def fig04():
    """Structure of the four estimators and of the handovers, with the past observations that each output uses."""
    style()
    H = 5.05
    fig = plt.figure(figsize=(W, H))
    axes = lambda x, y, w, h, **k: fig.add_axes([x / W, y / H, w / W, h / H], **k)
    head = lambda x, y, letter, title, dx=0.30: (fig.text(x / W, y / H, letter, fontsize=11.5, fontweight="bold", va="baseline"),
                                                 fig.text((x + dx) / W, y / H, title, fontsize=10, va="baseline"))
    # ---- a: LSTM unrolled over the sequence (units: inches)
    ax = axes(0.05, 2.75, 3.45, 2.05)
    ax.set(xlim=(0, 3.45), ylim=(0, 2.05))
    ax.set_aspect("equal")
    ax.axis("off")
    cols, bw, bh = [1.28, 1.84, 2.40, 3.20], 0.40, 0.26
    rows = {"x": 0.16, "l1": 0.62, "l2": 1.08, "p": 1.50, "y": 1.90}
    blue, tint = COLORS["lstm"], "#D3E5F2"
    for key, lab in (("x", "34 signals"), ("l1", "LSTM, 64 units"), ("l2", "LSTM, 64 units"), ("p", "linear projection"), ("y", "leakage")):
        ax.text(0.98, rows[key], lab, ha="right", va="center", fontsize=9)
    for x, t in zip(cols, ("1", "2", "3", "34")):
        rbox(ax, x - bw / 2, rows["x"] - bh / 2, bw, bh, fc="#EFEFEF", ec=GREY, lw=0.8, r=0.03)
        ax.text(x, rows["x"], f"$x_{{{t}}}$", ha="center", va="center", fontsize=10, zorder=6)
        for k in ("l1", "l2"):
            rbox(ax, x - bw / 2, rows[k] - bh / 2, bw, bh, fc=tint, ec=blue, lw=1.0, r=0.03)
        ax.text(x, rows["l2"], f"$h_{{{t}}}$", ha="center", va="center", fontsize=10, zorder=6)
        rbox(ax, x - 0.13, rows["p"] - 0.075, 0.26, 0.15, fc="white", ec=blue, lw=1.0, r=0.03)
        ax.text(x, rows["y"], f"$\\hat{{y}}_{{{t}}}$", ha="center", va="center", fontsize=10, zorder=6)
        for a_, b_, da, db in (("x", "l1", bh / 2, bh / 2), ("l1", "l2", bh / 2, bh / 2), ("l2", "p", bh / 2, 0.075), ("p", "y", 0.075, 0.10)):
            arrow(ax, (x, rows[a_] + da), (x, rows[b_] - db), lw=0.9, size=6)
    for k in ("l1", "l2"):
        for a_, b_ in zip(cols[:2], cols[1:3]):
            arrow(ax, (a_ + bw / 2, rows[k]), (b_ - bw / 2, rows[k]), color=blue, lw=1.1, size=6)
        arrow(ax, (cols[2] + bw / 2, rows[k]), (cols[2] + 0.31, rows[k]), color=blue, lw=1.1, size=6)
        ax.scatter([2.755, 2.80, 2.845], [rows[k]] * 3, s=3.5, color=blue, lw=0, zorder=5)
        arrow(ax, (cols[3] - 0.36, rows[k]), (cols[3] - bw / 2, rows[k]), color=blue, lw=1.1, size=6)
    head(0.02, 4.90, "a", "Many-to-many LSTM")
    # ---- b: receptive field of the causal TCN
    ax = axes(4.62, 2.86, 2.50, 1.90)
    orange, dil = COLORS["tcn"], (1, 2, 4, 8, 16)
    lev = np.arange(7)
    for k in lev:
        ax.scatter(np.arange(1, 35), np.full(34, k), s=5, color="#CFCFCF", lw=0, zorder=2)
    active = {6: {34}, 5: {34}}
    ax.plot([34, 34], [6, 5], color=orange, lw=0.9, zorder=3)
    for k in range(5, 0, -1):
        active[k - 1] = set()
        for q in active[k]:
            for j in range(3):
                src = q - j * dil[k - 1]
                if src >= 1:
                    active[k - 1].add(src)
                    ax.plot([src, q], [k - 1, k], color=orange, lw=0.45, alpha=0.75, zorder=3)
    assert active[0] == set(range(1, 35))
    for k, v in active.items():
        ax.scatter(sorted(v), [k] * len(v), s=8, color=orange, lw=0, zorder=4)
    ax.set(xlim=(0, 35), ylim=(-0.4, 6.35))
    ax.set_xticks([1, 10, 20, 34])
    ax.set_xlabel("Sequence position")
    ax.set_yticks(lev, ["34 signals"] + [f"dilation {v}" for v in dil] + ["leakage"])
    ax.tick_params(axis="y", length=0)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_visible(False)
    head(3.72, 4.90, "b", "Causal TCN")
    # ---- c: prefix-specific baselines
    ax = axes(1.03, 0.48, 2.35, 1.62)
    show = {10: "#8C8C8C", 20: "#6A6A6A", 34: COLORS["random_forest"]}
    for t in range(1, 35):
        ax.add_patch(Rectangle((0.5, t - 0.40), t, 0.80, fc=show.get(t, "#DDDDDD"), ec="none", zorder=2))
    ax.set(xlim=(0, 35), ylim=(35, 0))
    ax.set_xticks([1, 10, 20, 34])
    ax.set_yticks([1, 10, 20, 34])
    ax.set_xlabel("Input position")
    ax.set_ylabel("Estimator for position")
    ax.text(34.5, 5.2, "one RF and one kNN\nfor each position", ha="right", va="center", fontsize=9, linespacing=1.05)
    head(0.02, 2.32, "c", "Prefix-specific RF and kNN")
    # ---- d: event-triggered handover
    ax = axes(4.62, 0.48, 2.50, 1.62)
    early = {"RF": (COLORS["random_forest"], "white"), "kNN": (COLORS["knn"], "black")}
    lanes = (("RF-to-LSTM", "RF", 240, "\u0394 = 240 s"), ("kNN-to-LSTM", "kNN", 60, "\u0394 = 60 s"), ("RF-to-LSTM,\ndelay out of range", "RF", 0, "\u0394 = 0"))
    for k, (lab, m, delta, txt) in enumerate(lanes):
        c, tc = early[m]
        ax.add_patch(Rectangle((-420, k - 0.17), 420 + delta, 0.34, fc=c, ec="none", zorder=2))
        ax.add_patch(Rectangle((delta, k - 0.17), 720 - delta, 0.34, fc=blue, ec="none", zorder=2))
        ax.text(-210, k + 0.01, m, color=tc, ha="center", va="center", fontsize=9, zorder=4)
        ax.text((delta + 720) / 2 + 20, k + 0.01, "LSTM", color="white", ha="center", va="center", fontsize=9, zorder=4)
        ax.text(delta + 14, k - 0.20, txt, ha="left", va="bottom", fontsize=9, zorder=4)
    ax.axvline(0, color=GREY, lw=1.0, ls=(0, (1, 1.6)), zorder=3)
    ax.set(xlim=(-420, 720), ylim=(2.45, -0.62), xlabel="Time after relief-valve opening (s)")
    ax.set_yticks(range(3), [v[0] for v in lanes], linespacing=0.95)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xticks([-300, 0, 240, 600], ["\u2212300", "0", "240", "600"])
    head(3.72, 2.32, "d", "Event-triggered handover to the LSTM")
    export(fig, "fig04_estimators")
    return fig


if __name__ == "__main__":
    for f in (fig01, fig03, fig04):
        f()

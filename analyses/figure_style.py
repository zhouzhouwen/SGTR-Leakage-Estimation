"""Shared style and helpers of make_figures.py (plain matplotlib).

Layout: serif type, bold lower-case panel letters, regular panel titles, open left and bottom
axes, dashed lines for ruptured-SG isolation, dotted lines for the intact-SG relief-valve opening, and one fixed colour per model.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sgtr_leakage.paths import ANALYSES as RES, CROSS_VALIDATION, FIGURES as FIG, FINAL_EVALUATION

COLORS = {"lstm": "#0072B2", "tcn": "#D55E00", "knn": "#CC79A7", "random_forest": "#4D4D4D", "handover": "#000000",
          "handover_knn": "#009E73"}
LABELS = {"lstm": "LSTM", "tcn": "TCN", "knn": "kNN", "random_forest": "RF", "handover": "RF-to-LSTM", "handover_knn": "kNN-to-LSTM"}
DASH = {"lstm": "-", "tcn": (0, (5, 1.4, 1, 1.4)), "knn": (0, (3.2, 1.2)), "random_forest": "-", "handover": (0, (4.5, 1.6)),
        "handover_knn": "-"}
MARK = {"lstm": "o", "tcn": "s", "random_forest": "^", "knn": "v", "handover": "D", "handover_knn": "P"}
FOUR = ["lstm", "tcn", "random_forest", "knn"]
GREY, DARK, LIGHT, SIM = "#6B6B6B", "#333333", "#E6E6E6", "#C9C9C9"
RELIEF = {6: "#BFE0DA", 7: "#86C5BC", 8: "#4DA69D", 9: "#1F7F79", 10: "#0A4F4F"}      # relief delay, min
BOC, EOC, PALE = "#8FB6CC", "#A9A9D1", "#A9BFCC"
DISPLAY = {"nuetron flux(%)": "neutron flux", "si signal": "SI signal", "t-cold(a)": "T-cold(a)", "t-hot(a)": "T-hot(a)",
           "t-avg(a)": "T-avg(a)", "t-cold(b)": "T-cold(b)", "t-hot(b)": "T-hot(b)", "t-avg(b)": "T-avg(b)"}
CATEGORIES = [["nuetron flux(%)", "reactor trip"],
              ["t-cold(a)", "t-hot(a)", "t-avg(a)", "t-avg(b)", "t-hot(b)", "t-cold(b)"],
              ["P-RCS(b)", "PRV open", "P-prz", "L-prz"], ["charging(a)", "charging(b)", "letdown flow"],
              ["si signal", "a-SI", "b-SI"], ["P-sg(a)", "P-sg(b)", "L-sg(a)", "L-sg(b)"], ["a-MSIV", "b-MSIV", "a-MSRV", "b-MSRV"],
              ["a-MFW", "a-MDAFW", "a-TDAFW", "b-MFW", "b-MDAFW", "b-TDAFW"], ["a-MS flow", "b-MS flow"]]
GROUPS = ["reactor_state", "primary_thermal_hydraulics", "pressurizer", "inventory_and_safety_injection", "steam_generator_state",
          "steam_and_feedwater_controls"]
GROUP_LABEL = {"reactor_state": "Reactor state", "primary_thermal_hydraulics": "Primary thermal-\nhydraulics",
               "pressurizer": "Pressurizer", "inventory_and_safety_injection": "Inventory and\nsafety injection",
               "steam_generator_state": "Steam-generator\nstate", "steam_and_feedwater_controls": "Steam and\nfeedwater controls"}
GROUP_COLOR = {"reactor_state": "#9E9E9E", "primary_thermal_hydraulics": "#B07A7A", "pressurizer": "#D2A679",
               "inventory_and_safety_injection": "#C2B45B", "steam_generator_state": "#3F6E91", "steam_and_feedwater_controls": "#7FAE9B"}
T = np.arange(2001)
W = 7.2                                                         # design width, in
SWITCH = (0, (2, 1.5))                                          # line style of the 240 s switching delay


def style() -> None:
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "TeX Gyre Termes", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 9.5, "axes.labelsize": 9.5, "axes.titlesize": 10, "legend.fontsize": 9,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.direction": "out", "ytick.direction": "out", "lines.linewidth": 1.2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlepad": 6, "axes.axisbelow": True,
        "legend.frameon": False, "legend.handlelength": 1.9, "legend.handletextpad": 0.5, "legend.columnspacing": 1.3,
        "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.pad_inches": 0.03})


def panel(ax, letter: str, title: str = "", dx: float = -0.36, pad: float = 6) -> None:
    """Bold letter left of the axes and a regular title aligned with the axis."""
    if title:
        ax.set_title(title, loc="left", pad=pad)
    tr = ax.transAxes + ScaledTranslation(dx, pad / 72, ax.figure.dpi_scale_trans)
    ax.text(0, 1, letter, transform=tr, fontsize=11.5, fontweight="bold", va="baseline", ha="left")


def grid(ax, axis: str = "y") -> None:
    ax.grid(axis=axis, color=LIGHT, linewidth=0.6)


def events(ax, iso=None, rel=None) -> None:
    if iso is not None:
        ax.axvline(iso, color=GREY, lw=0.9, ls=(0, (5, 2)), zorder=1)
    if rel is not None:
        ax.axvline(rel, color=GREY, lw=1.0, ls=(0, (1, 1.6)), zorder=1)


def event_handles() -> list:
    return [Line2D([], [], color=GREY, lw=0.9, ls=(0, (5, 2)), label="SG isolation"),
            Line2D([], [], color=GREY, lw=1.0, ls=(0, (1, 1.6)), label="Relief opening")]


def model_handles(models, marker: bool = False, lw: float = 1.5) -> list:
    return [Line2D([], [], color=COLORS[m], ls=DASH[m], lw=lw, label=LABELS[m], marker=MARK[m] if marker else None, ms=4, mew=0) for m in models]


def export(fig, stem: str) -> Path:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.png", dpi=600, bbox_inches="tight")
    with Image.open(FIG / f"{stem}.png") as im:      # TIFF without an alpha channel
        im.convert("RGB").save(FIG / f"{stem}.tiff", compression="tiff_lzw", dpi=(600, 600))
    return FIG / f"{stem}.png"


def npz(name: str) -> dict:
    z = np.load(RES / "figure_data" / f"{name}.npz")
    return {k: z[k] for k in z.files}


def near(a: float, b: float, nd: int = 1) -> bool:
    """True if a rounds to the value b given in the paper."""
    return abs(round(float(a), nd) - b) < 0.6 * 10 ** (-nd)


def jitter(n: int, width: float, rng) -> np.ndarray:
    return rng.uniform(-width, width, n)


def box(ax, x, v, half, color="black", lw=0.9, med_lw=0.9, z=3) -> None:
    """Interquartile box with the median, without whiskers (the raw points are drawn beside it)."""
    q = np.quantile(v, [0.25, 0.5, 0.75])
    ax.add_patch(mpl.patches.Rectangle((x - half, q[0]), 2 * half, max(q[2] - q[0], 1e-9), fc="none", ec=color, lw=lw, zorder=z))
    ax.plot([x - half, x + half], [q[1], q[1]], color=color, lw=med_lw, solid_capstyle="butt", zorder=z + 1)


def minus(s: str) -> str:
    return s.replace("-", "\u2212")


def thousands(ax, axis: str, ticks) -> None:
    """Ticks with a thousands separator and a true minus sign."""
    lab = [minus(f"{v:,.0f}") if float(v).is_integer() else minus(f"{v:g}") for v in ticks]
    if axis == "x":
        ax.set_xticks(ticks, lab)
    else:
        ax.set_yticks(ticks, lab)


def time_axis(ax, ticks=(0, 1000, 2000), inward: bool = True) -> None:
    """Time axis 0-2,000 s; with inward=True the end labels stay inside the panel so that neighbours do not touch."""
    ax.set_xlim(0, 2000)
    thousands(ax, "x", ticks)
    if inward:
        lab = ax.get_xticklabels()
        lab[0].set_ha("left")
        lab[-1].set_ha("right")

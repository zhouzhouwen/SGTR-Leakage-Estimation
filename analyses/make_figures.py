#!/usr/bin/env python
"""Figures 1 and 3-16 of the paper (no training, no new inference).

python make_figures.py [--only fig05,fig14]     writes outputs/figures/figNN_*.svg, .pdf, .png (600 dpi) and .tiff (600 dpi, LZW)

figures_schematic.py  Figs. 1, 3 and 4: scenario and database design, sequence construction, structure of the estimators
figures_results.py    Figs. 5-8 and 10-12: simulator response, model comparison, test cases, envelope, permutation importance
figures_analyses.py   Figs. 9 and 13-16: errors in time and handover, degraded signals, extrapolation, envelopes, physical explanation
figure_style.py       shared style, colours and helpers

Source data: outputs/analyses (figure_data.py, E1 to E6, tables) and the reports of the pipeline. The functions stop if a
value differs from the one given in the paper.
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt

import figures_analyses as fa
import figures_results as fr
import figures_schematic as fs

FIGURES = {"fig01": fs.fig01, "fig03": fs.fig03, "fig04": fs.fig04, "fig05": fr.fig05, "fig06": fr.fig06, "fig07": fr.fig07, "fig08": fr.fig08,
           "fig09": fa.fig09, "fig10": fr.fig10, "fig11": fr.fig11, "fig12": fr.fig12, "fig13": fa.fig13, "fig14": fa.fig14, "fig15": fa.fig15,
           "fig16": fa.fig16}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    for k in (a.only.split(",") if a.only else FIGURES):
        fig = FIGURES[k]()
        print(k, "ok")
        plt.close(fig)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""E4b: online update of the event-conditioned envelope by adaptive conformal inference (no training).

The event-conditioned envelope of analysis_envelope.py gives, for every 30 s bin after an observed event, the distribution
of the calibration errors (four of the five outer folds). Adaptive conformal inference (Gibbs and Candes, 2021) replaces the
fixed level 1 - alpha = 0.9 by 1 - alpha_t, with alpha_(t+1) = alpha_t + gamma * (alpha - err_(t-d)) at every second. err is 1
when the reference leakage lay outside the envelope that was issued d seconds earlier. The reference is the simulated leakage,
available with a delay d. This is an idealized reference: a plant would need a mass balance of the isolated ruptured SG.
The radius is capped at the largest calibration error of the bin.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_envelope import MIN_POINTS, OUT, POS, keys_for, load, windows
from core import FINAL_EVALUATION, RESULTS, TMAX

ALPHA = 0.1
GAMMAS = (0.0005, 0.001, 0.002, 0.005)
DELAYS = (0, 60, 300)
MODELS = ("lstm", "random_forest")


def calibration(E: np.ndarray, K: np.ndarray) -> dict:
    pos = [np.sort(E[:, POS == p].ravel()) for p in range(34)]
    bins = {int(k): np.sort(E[K == k]) for k in np.unique(K)}
    return {"pos": pos, "bins": {k: v for k, v in bins.items() if v.size >= MIN_POINTS}}


def radius(cal: dict, key: int, t: int, level: float) -> float:
    v = cal["bins"].get(key)
    if v is None:
        v = cal["pos"][POS[t]]
    q = min(max(level, 0.0), 1.0) * (len(v) - 1)      # linear interpolation as in np.quantile
    i = int(q)
    return float(v[i] if i + 1 >= len(v) else v[i] + (q - i) * (v[i + 1] - v[i]))


def online(cal: dict, E: np.ndarray, K: np.ndarray, gamma: float, delay: int) -> np.ndarray:
    R = np.zeros_like(E)
    for c in range(len(E)):
        a = ALPHA
        for t in range(TMAX + 1):
            if t - 1 - delay >= 0:
                a += gamma * (ALPHA - float(E[c, t - 1 - delay] > R[c, t - 1 - delay]))
            R[c, t] = radius(cal, int(K[c, t]), t, 1.0 - a)
    return R


def main() -> None:
    ct = pd.read_csv(RESULTS / "G0" / "case_table.csv").set_index("case_id")
    ev = {c: {"trip_s": int(r.trip_s), "isolation_s": int(r.isolation_s), "relief_s": int(r.relief_s)} for c, r in ct.iterrows()}
    dev = load(FINAL_EVALUATION / "reports/oof_cummax_physical_trajectory_predictions.csv.gz")
    cases = sorted(dev["lstm"])
    folds = ct.loc[cases, "outer_fold"].astype(int).to_numpy()
    K = np.stack([keys_for(ev[c]) for c in cases])
    W = windows([ev[c] for c in cases])
    rows, keep = [], {}
    for m in MODELS:
        E = np.stack([np.abs(dev[m][c][0] - dev[m][c][1]) for c in cases])
        cal = [calibration(E[folds != f], K[folds != f]) for f in range(5)]
        for g in (0.0,) + GAMMAS:
            for d in (DELAYS if g else (0,)):
                R = np.zeros_like(E)
                for f in range(5):
                    te = folds == f
                    R[te] = online(cal[f], E[te], K[te], g, d)
                ok = E <= R
                cc = ok.mean(axis=1)
                r = {"model": m, "gamma": g, "delay_s": d, "coverage": float(ok.mean()), "halfwidth_kg": float(R.mean()),
                     "case_min": float(cc.min()), "case_q05": float(np.quantile(cc, .05)), "case_median": float(np.median(cc)),
                     "cases_below_80": int((cc < .8).sum())}
                r.update({f"{w}_coverage": float(ok[k].mean()) for w, k in W.items() if w != "all"})
                r.update({f"{w}_halfwidth_kg": float(R[k].mean()) for w, k in W.items() if w != "all"})
                rows.append(r)
                keep[(m, g, d)] = R
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "online_update_summary.csv", index=False)
    np.savez_compressed(OUT / "online_radius.npz", cases=np.array(cases),
                        **{f"{m}|{g}|{d}": v.astype(np.float32) for (m, g, d), v in keep.items() if m == "lstm"})
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

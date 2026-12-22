#!/usr/bin/env python
"""E4: static versus event-conditioned empirical 90th-percentile error envelopes.

No training. Uses the saved cumulative-maximum-corrected OOF trajectories (as
in the paper), five-fold cross-fitting for the development cases, and the
saved final-test trajectories (no new inference).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from core import FINAL_EVALUATION, RESULTS, TMAX, cummax_correct

OUT = RESULTS / "E4"
T = np.arange(TMAX + 1)
POS = np.minimum(T // 60, 33)
MODELS = ["lstm", "tcn", "random_forest", "knn", "handover"]
MIN_POINTS = 50


def load(path, col="prediction_kg") -> dict:
    df = pd.read_csv(path).sort_values(["model", "case_id", "time_s"])
    out = {}
    for (m, c), g in df.groupby(["model", "case_id"], sort=False):
        out.setdefault(m, {})[c] = (g[col].to_numpy(float), g["truth_kg"].to_numpy(float))
    return out


def keys_for(ev: dict) -> np.ndarray:
    trip, iso, rel = ev["trip_s"], ev["isolation_s"], ev["relief_s"]
    regime = np.select([T < trip, T < iso, T < rel], [0, 1, 2], 3)
    start = np.select([T < trip, T < iso, T < rel], [0, trip, iso], rel)
    return regime * 61 + np.minimum((T - start) // 30, 60)


def fit(E: np.ndarray, K: np.ndarray):
    qs = np.array([np.quantile(E[:, POS == p], 0.9) for p in range(34)])
    qe = {}
    for k in np.unique(K):
        v = E[K == k]
        if v.size >= MIN_POINTS:
            qe[int(k)] = float(np.quantile(v, 0.9))
    return qs, qe


def apply(qs, qe, K: np.ndarray):
    s = np.broadcast_to(qs[POS], K.shape)
    e = np.vectorize(lambda k: qe.get(int(k), np.nan))(K)
    fallback = np.isnan(e)
    e = np.where(fallback, s, e)
    return s, e, float(fallback.mean())


def windows(ev_list):
    w = {"all": np.ones((len(ev_list), TMAX + 1), bool)}
    w["pre_trip"] = np.stack([T < e["trip_s"] for e in ev_list])
    w["post_isolation_0_120"] = np.stack([(T >= e["isolation_s"]) & (T <= e["isolation_s"] + 120) for e in ev_list])
    w["post_relief_0_120"] = np.stack([(T >= e["relief_s"]) & (T <= e["relief_s"] + 120) for e in ev_list])
    return w


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ct = pd.read_csv(RESULTS / "G0" / "case_table.csv").set_index("case_id")
    ev = {c: {"trip_s": int(r.trip_s), "isolation_s": int(r.isolation_s), "relief_s": int(r.relief_s)} for c, r in ct.iterrows()}
    dev = load(FINAL_EVALUATION / "reports/oof_cummax_physical_trajectory_predictions.csv.gz")
    hv = pd.read_csv(RESULTS / "E1b" / "handover_oof_predictions.csv.gz").sort_values(["case_id", "time_s"])
    dev["handover"] = {c: (g.prediction_cummax_kg.to_numpy(float), g.truth_kg.to_numpy(float)) for c, g in hv.groupby("case_id")}
    test = load(FINAL_EVALUATION / "reports/final_test_physical_trajectory_predictions.csv")
    test_raw = load(FINAL_EVALUATION / "reports/supplementary_final_test_raw_predictions.csv")
    d_star = json.loads((RESULTS / "E1b" / "delta_star.json").read_text())["delta_star_s"]
    test["handover"] = {c: (cummax_correct(np.where(T < ev[c]["relief_s"] + d_star, test_raw["random_forest"][c][0], test_raw["lstm"][c][0])), o)
                        for c, (_, o) in test_raw["lstm"].items()}
    cases = sorted(dev["lstm"])
    folds = ct.loc[cases, "outer_fold"].astype(int).to_numpy()
    K = np.stack([keys_for(ev[c]) for c in cases])
    W = windows([ev[c] for c in cases])
    rows, case_rows, test_rows, tables = [], [], [], []
    for m in MODELS:
        E = np.stack([np.abs(dev[m][c][0] - dev[m][c][1]) for c in cases])
        S, Ev, fb = np.zeros_like(E), np.zeros_like(E), []
        for f in range(5):
            tr, te = folds != f, folds == f
            qs, qe = fit(E[tr], K[tr])
            s, e, rate = apply(qs, qe, K[te])
            S[te], Ev[te] = s, e
            fb.append(rate)
        for wname, mask in W.items():
            rows.append({"model": m, "window": wname, "static_coverage": float((E <= S)[mask].mean()),
                         "event_coverage": float((E <= Ev)[mask].mean()), "static_halfwidth_kg": float(S[mask].mean()),
                         "event_halfwidth_kg": float(Ev[mask].mean()), "fallback_rate": float(np.mean(fb)), "n_cases": len(cases)})
        cs, ce = (E <= S).mean(axis=1), (E <= Ev).mean(axis=1)
        case_rows.append({"model": m, "static_case_cov_min": cs.min(), "static_case_cov_median": np.median(cs),
                          "event_case_cov_min": ce.min(), "event_case_cov_median": np.median(ce)})
        qs, qe = fit(E, K)
        for kk, v in sorted(qe.items()):
            tables.append({"model": m, "regime": kk // 61, "bin_30s": kk % 61, "q90_kg": v})
        for c in sorted(test[m]):
            p, o = test[m][c]
            Et = np.abs(p - o)
            s, e, _ = apply(qs, qe, keys_for(ev[c])[None, :])
            Wt = windows([ev[c]])
            for wname, mask in Wt.items():
                test_rows.append({"model": m, "case_id": c, "window": wname, "static_coverage": float((Et <= s[0])[mask[0]].mean()),
                                  "event_coverage": float((Et <= e[0])[mask[0]].mean()), "static_halfwidth_kg": float(s[0][mask[0]].mean()),
                                  "event_halfwidth_kg": float(e[0][mask[0]].mean())})
    pd.DataFrame(rows).to_csv(OUT / "envelope_crossfit_summary.csv", index=False)
    pd.DataFrame(case_rows).to_csv(OUT / "envelope_case_coverage.csv", index=False)
    pd.DataFrame(test_rows).to_csv(OUT / "envelope_test_coverage.csv", index=False)
    pd.DataFrame(tables).to_csv(OUT / "event_envelope_table.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()

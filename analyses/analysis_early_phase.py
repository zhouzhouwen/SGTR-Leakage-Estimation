#!/usr/bin/env python
"""E1 (time-window errors) and E1b (event-triggered RF-to-LSTM handover).

No training. Uses the saved out-of-fold (OOF) and final-test trajectories. The
final-test cases are not re-run: the handover on them is a post hoc composition
of saved predictions.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from core import CROSS_VALIDATION, FINAL_EVALUATION, RESULTS, TMAX, case_metrics, cummax_correct

OUT = RESULTS / "E1"
OUTB = RESULTS / "E1b"
MODELS = ["lstm", "tcn", "random_forest", "knn"]
SEED = 20261221
B = 2000
T = np.arange(TMAX + 1)
CUM_WINDOWS = [("0-60", 60), ("0-300", 300), ("0-600", 600), ("0-1200", 1200), ("0-2000", 2000)]
DELTAS = [0, 60, 120, 180, 240, 300, 360, 480, 600]


def load_traj(path: Path, pred_col: str = "prediction_kg") -> dict:
    df = pd.read_csv(path, usecols=["model", "case_id", "time_s", pred_col, "truth_kg"])
    df = df.sort_values(["model", "case_id", "time_s"])
    out = {}
    for (model, cid), g in df.groupby(["model", "case_id"], sort=False):
        out.setdefault(model, {})[cid] = (g[pred_col].to_numpy(np.float64), g["truth_kg"].to_numpy(np.float64))
    return out


def window_rows(source: str, model: str, cid: str, p: np.ndarray, o: np.ndarray, ev: dict) -> list[dict]:
    e = p - o
    rows = []
    wins = [(name, (T >= 0) & (T <= end), end) for name, end in CUM_WINDOWS]
    wins += [("P0_pre_trip", T < ev["trip_s"], None), ("P1_trip_to_isolation", (T >= ev["trip_s"]) & (T < ev["isolation_s"]), None),
             ("P2_isolation_to_relief", (T >= ev["isolation_s"]) & (T < ev["relief_s"]), None), ("P3_after_relief", T >= ev["relief_s"], None)]
    for name, s, end in wins:
        es, os_ = e[s], o[s]
        r = {"source": source, "model": model, "case_id": cid, "window": name, "n_points": int(s.sum()),
             "mae_kg": float(np.mean(np.abs(es))), "rmse_kg": float(np.sqrt(np.mean(es ** 2))), "bias_kg": float(np.mean(es)),
             "rmae_pct": float(100 * np.abs(es).sum() / os_.sum()) if os_.sum() > 0 else np.nan,
             "max_over_kg": float(max(0.0, es.max())), "max_under_kg": float(max(0.0, -es.min()))}
        if end is not None:
            r["end_err_kg"] = float(e[end])
            r["end_rel_pct"] = float(100 * abs(e[end]) / o[end])
        rows.append(r)
    return rows


def boot_mean(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    idx = rng.integers(0, len(values), size=(B, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def handover(rf: np.ndarray, lstm: np.ndarray, relief_s: int, delta: int) -> np.ndarray:
    return np.where(T < relief_s + delta, rf, lstm)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    OUTB.mkdir(parents=True, exist_ok=True)
    ct = pd.read_csv(RESULTS / "G0" / "case_table.csv").set_index("case_id")
    ev = {c: {"trip_s": int(r.trip_s), "isolation_s": int(r.isolation_s), "relief_s": int(r.relief_s)} for c, r in ct.iterrows()}
    src = {"dev_raw": load_traj(CROSS_VALIDATION / "reports/oof_physical_trajectory_predictions.csv.gz"),
           "test_raw": load_traj(FINAL_EVALUATION / "reports/supplementary_final_test_raw_predictions.csv"),
           "test_cummax": load_traj(FINAL_EVALUATION / "reports/final_test_physical_trajectory_predictions.csv")}
    src["dev_cummax"] = load_traj(FINAL_EVALUATION / "reports/oof_cummax_physical_trajectory_predictions.csv.gz")
    dev_cases = sorted(src["dev_raw"]["lstm"])
    fold = ct.loc[dev_cases, "outer_fold"].astype(int)

    # ---------------- E1b: nested selection of the handover delay ----------------
    rf, ls = src["dev_raw"]["random_forest"], src["dev_raw"]["lstm"]
    score = {}
    for d in DELTAS:
        for c in dev_cases:
            p = handover(rf[c][0], ls[c][0], ev[c]["relief_s"], d)
            e = p - rf[c][1]
            score[(d, c)] = (float(np.mean(np.abs(e))), float(abs(e[-1])))
    sel_rows, chosen = [], {}
    for k in range(5):
        train = [c for c in dev_cases if fold[c] != k]
        stats = sorted(((np.mean([score[(d, c)][0] for c in train]), np.mean([score[(d, c)][1] for c in train]), d) for d in DELTAS))
        chosen[k] = stats[0][2]
        sel_rows.append({"outer_fold": k, "selected_delta_s": chosen[k], "train_case_macro_mae_kg": stats[0][0],
                         "train_case_macro_final_abs_error_kg": stats[0][1]})
    all_stats = sorted(((np.mean([score[(d, c)][0] for c in dev_cases]), np.mean([score[(d, c)][1] for c in dev_cases]), d) for d in DELTAS))
    delta_star = all_stats[0][2]
    grid = pd.DataFrame([{"delta_s": d, "case_macro_mae_kg": np.mean([score[(d, c)][0] for c in dev_cases]),
                          "case_macro_final_abs_error_kg": np.mean([score[(d, c)][1] for c in dev_cases])} for d in DELTAS])
    pd.DataFrame(sel_rows).to_csv(OUTB / "delta_selection.csv", index=False)
    grid.to_csv(OUTB / "delta_grid_all150.csv", index=False)
    (OUTB / "delta_star.json").write_text(json.dumps({"delta_star_s": delta_star, "fold_deltas_s": chosen}, indent=1))

    # handover trajectories for every source
    for s_name in ("dev_raw", "test_raw"):
        hv = {}
        for c, (p_rf, o) in src[s_name]["random_forest"].items():
            d = chosen[int(fold[c])] if s_name == "dev_raw" else delta_star
            hv[c] = (handover(p_rf, src[s_name]["lstm"][c][0], ev[c]["relief_s"], d), o)
        src[s_name]["handover"] = hv
        corr = s_name.replace("raw", "cummax")
        src[corr]["handover"] = {c: (cummax_correct(p), o) for c, (p, o) in hv.items()}
        hv0 = {c: (handover(src[s_name]["random_forest"][c][0], src[s_name]["lstm"][c][0], ev[c]["relief_s"], 0), o)
               for c, (_, o) in src[s_name]["random_forest"].items()}
        src[s_name]["handover_delta0"] = hv0
        src[corr]["handover_delta0"] = {c: (cummax_correct(p), o) for c, (p, o) in hv0.items()}
    rows = []
    for s_name, models in src.items():
        for m, cases in models.items():
            for c, (p, o) in cases.items():
                r = case_metrics(p, o, ev[c]["isolation_s"], ev[c]["relief_s"])
                r.update(source=s_name, model=m, case_id=c)
                rows.append(r)
    cm = pd.DataFrame(rows)
    cm.to_csv(OUTB / "table5_style_case_metrics.csv", index=False)
    cm.groupby(["source", "model"]).mean(numeric_only=True).round(4).to_csv(OUTB / "table5_style_summary.csv")
    hv_rows = [{"case_id": c, "time_s": T, "prediction_raw_kg": p, "prediction_cummax_kg": cummax_correct(p), "truth_kg": o,
                "delta_s": chosen[int(fold[c])]} for c, (p, o) in src["dev_raw"]["handover"].items()]
    pd.concat([pd.DataFrame(r) for r in hv_rows]).to_csv(OUTB / "handover_oof_predictions.csv.gz", index=False, float_format="%.6f")

    # ---------------- E1: window metrics ----------------
    wrows = []
    for s_name, models in src.items():
        for m, cases in models.items():
            for c, (p, o) in cases.items():
                wrows += window_rows(s_name, m, c, p, o, ev[c])
    wm = pd.DataFrame(wrows)
    wm.to_csv(OUT / "window_case_metrics.csv", index=False)
    rng = np.random.default_rng(SEED)
    srows = []
    for (s_name, m, w), g in wm.groupby(["source", "model", "window"], sort=False):
        for metric in ["mae_kg", "rmse_kg", "bias_kg", "rmae_pct", "end_err_kg", "end_rel_pct", "max_over_kg", "max_under_kg"]:
            v = g[metric].dropna().to_numpy(float)
            if not len(v):
                continue
            lo, hi = boot_mean(v, rng) if s_name.startswith("dev") else (np.nan, np.nan)
            srows.append({"source": s_name, "model": m, "window": w, "metric": metric, "mean": v.mean(), "ci_low": lo, "ci_high": hi,
                          "median": np.median(v), "q25": np.quantile(v, .25), "q75": np.quantile(v, .75), "q90": np.quantile(v, .9), "n_cases": len(v)})
    pd.DataFrame(srows).to_csv(OUT / "window_summary.csv", index=False)
    prow = []
    pairs = [("lstm", "random_forest"), ("lstm", "knn"), ("handover", "lstm"), ("handover", "random_forest")]
    for s_name in ("dev_raw", "dev_cummax"):
        sub = wm[wm.source == s_name]
        for w in sub.window.unique():
            for a, b in pairs:
                for metric in ("mae_kg", "bias_kg"):
                    va = sub[(sub.model == a) & (sub.window == w)].set_index("case_id")[metric]
                    vb = sub[(sub.model == b) & (sub.window == w)].set_index("case_id")[metric]
                    if metric == "bias_kg":
                        va, vb = va.abs(), vb.abs()
                    d = (va - vb.loc[va.index]).to_numpy(float)
                    idx = rng.integers(0, len(d), size=(B, len(d)))
                    bm = d[idx].mean(axis=1)
                    p = min(1.0, 2 * min(float(np.mean(bm <= 0)), float(np.mean(bm >= 0))))
                    prow.append({"source": s_name, "window": w, "comparison": f"{a}_minus_{b}",
                                 "metric": "abs_bias_kg" if metric == "bias_kg" else metric, "mean_diff": d.mean(),
                                 "ci_low": np.quantile(bm, .025), "ci_high": np.quantile(bm, .975), "p": p, "n_cases": len(d)})
    pd.DataFrame(prow).to_csv(OUT / "window_paired_bootstrap.csv", index=False)
    # Table-5 metric paired comparisons for the handover (dev raw)
    hp = []
    sub = cm[cm.source == "dev_raw"].set_index(["model", "case_id"])
    for b in ("lstm", "random_forest"):
        for metric in ("trajectory_mae_kg", "trajectory_rmse_kg", "final_absolute_error_kg", "early_0_600_mae_kg"):
            d = (sub.loc["handover"][metric] - sub.loc[b][metric]).to_numpy(float)
            bm = d[rng.integers(0, len(d), size=(B, len(d)))].mean(axis=1)
            hp.append({"comparison": f"handover_minus_{b}", "metric": metric, "mean_diff": d.mean(), "ci_low": np.quantile(bm, .025),
                       "ci_high": np.quantile(bm, .975), "p": min(1.0, 2 * min(float(np.mean(bm <= 0)), float(np.mean(bm >= 0))))})
    pd.DataFrame(hp).to_csv(OUTB / "handover_paired_bootstrap.csv", index=False)

    # ---------------- time-resolved quantiles and crossover (dev raw) ----------------
    trows = []
    med_abs = {}
    for m in MODELS + ["handover"]:
        E = np.stack([src["dev_raw"][m][c][0] - src["dev_raw"][m][c][1] for c in dev_cases])
        A = np.abs(E)
        q = np.quantile(E, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
        qa = np.quantile(A, [0.25, 0.5, 0.75], axis=0)
        med_abs[m] = qa[1]
        trows.append(pd.DataFrame({"model": m, "time_s": T, "q05_signed": q[0], "q25_signed": q[1], "median_signed": q[2],
                                   "q75_signed": q[3], "q95_signed": q[4], "q25_abs": qa[0], "median_abs": qa[1], "q75_abs": qa[2],
                                   "mean_signed": E.mean(axis=0), "mean_abs": A.mean(axis=0)}))
    pd.concat(trows).to_csv(OUT / "time_resolved_quantiles.csv", index=False)
    better = med_abs["lstm"] < med_abs["random_forest"]
    frac = np.array([better[t:t + 60].mean() for t in range(TMAX + 1)])
    t_star = int(np.flatnonzero(frac >= 0.9)[0])
    truth = np.stack([src["dev_raw"]["lstm"][c][1] for c in dev_cases])
    groups = ct.loc[dev_cases].groupby(["location", "core_state"]).groups
    t_pre = int(ct.loc[dev_cases, "isolation_s"].min()) - 1
    spread = max(float(np.ptp(truth[[dev_cases.index(c) for c in g], t_pre])) for g in groups.values())
    lstm0 = np.array([src["dev_raw"]["lstm"][c][0][0] for c in dev_cases])
    summary = {"crossover_t_star_s": t_star, "fraction_seconds_lstm_better_after_t_star": float(better[t_star:].mean()),
               "fraction_seconds_lstm_better_all": float(better.mean()),
               "relief_opening_range_s": [int(ct.loc[dev_cases, "relief_s"].min()), int(ct.loc[dev_cases, "relief_s"].max())],
               "isolation_range_s": [int(ct.loc[dev_cases, "isolation_s"].min()), int(ct.loc[dev_cases, "isolation_s"].max())],
               "trip_range_s": [int(ct.loc[dev_cases, "trip_s"].min()), int(ct.loc[dev_cases, "trip_s"].max())],
               "pre_action_groups": len(groups), "pre_action_time_s": t_pre, "max_within_group_spread_kg_at_pre_action_time": spread,
               "truth_mean_kg": {str(t): float(truth[:, t].mean()) for t in (60, 300, 600, 1200, 2000)},
               "fraction_final_mass_by_600s_mean": float((truth[:, 600] / truth[:, 2000]).mean()),
               "lstm_t0_prediction_mean_kg": float(lstm0.mean()), "lstm_t0_prediction_median_kg": float(np.median(lstm0)),
               "delta_star_s": delta_star, "fold_deltas_s": chosen}
    (OUT / "crossover.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

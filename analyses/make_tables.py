#!/usr/bin/env python
"""Tables and numbers of the analyses (no training, no new inference).

Reads the outputs of analysis_early_phase.py (E1, E1b), analysis_robustness.py (E2), analysis_handover_knn.py (E1c, E2b),
core.py --experiment E3, extrapolation_distance.py (E3b), analysis_envelope.py (E4), analysis_envelope_online.py (E4b),
analysis_mechanism.py (E5) and analysis_physics.py (E6), and writes outputs/analyses/tables/*.csv,
outputs/analyses/cited_numbers.json and outputs/analyses/summary.md.

Usage: python make_tables.py [--parts E1,E1c,E2,E2b,E3,E3b,E4,E4b,E5,E6,Fig1] [--partial]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from core import CROSS_VALIDATION, FROZEN, RESULTS, TMAX, case_metrics

OUT = RESULTS / "tables"
SEED = 20261221
B = 2000
T = np.arange(TMAX + 1)
E3_SEEDS = (42, 43, 44)
PARTIAL = False      # --partial: interim tables while refits are still running
MISSING: list[str] = []
MODELS = ["lstm", "tcn", "random_forest", "knn", "handover"]
OUT_OF_RANGE = ("X1", "X2", "H2", "L2")      # splits whose relief delay lies outside the training range
WINDOWS = ["0-60", "0-300", "0-600", "0-1200", "0-2000"]
PHASES = ["P0_pre_trip", "P1_trip_to_isolation", "P2_isolation_to_relief", "P3_after_relief"]


def boot_ci(d: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    idx = rng.integers(0, len(d), size=(B, len(d)))
    m = d[idx].mean(axis=1)
    p = min(1.0, 2 * min(float(np.mean(m <= 0)), float(np.mean(m >= 0))))
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975)), p


def part_e1(cited: dict) -> None:
    ws = pd.read_csv(RESULTS / "E1" / "window_summary.csv")
    dev = ws[ws.source == "dev_raw"].set_index(["model", "window", "metric"])
    test = ws[ws.source == "test_cummax"].set_index(["model", "window", "metric"])
    rows = []
    for win in WINDOWS:
        for label, src, metric in (("MAE (kg)", dev, "mae_kg"), ("Bias (kg)", dev, "bias_kg"),
                                   ("Relative MAE (%)", dev, "rmae_pct"), ("Test MAE (kg)", test, "mae_kg")):
            rows.append({"window": win, "metric": label, **{m: float(src.loc[(m, win, metric), "mean"]) for m in MODELS}})
    pd.DataFrame(rows).to_csv(OUT / "table6_window_errors.csv", index=False)
    s4 = []
    for win in WINDOWS + PHASES:
        for m in MODELS:
            g = dev.loc[(m, win, "mae_kg")]
            s4.append({"window": win, "model": m, "mae_mean": g["mean"], "mae_ci_low": g["ci_low"], "mae_ci_high": g["ci_high"],
                       "mae_median": g["median"], "mae_q25": g["q25"], "mae_q75": g["q75"], "mae_q90": g["q90"],
                       "bias_mean": dev.loc[(m, win, "bias_kg"), "mean"], "rmae_mean": dev.loc[(m, win, "rmae_pct"), "mean"]})
    pd.DataFrame(s4).to_csv(OUT / "S4_window_distributions.csv", index=False)
    cx = json.loads((RESULTS / "E1" / "crossover.json").read_text())
    tq = pd.read_csv(RESULTS / "E1" / "time_resolved_quantiles.csv")
    med = {m: g.sort_values("time_s").median_abs.to_numpy() for m, g in tq.groupby("model")}
    rf = med["random_forest"]
    lstm_signed = tq[tq.model == "lstm"].set_index("time_s").median_signed
    pb = pd.read_csv(RESULTS / "E1" / "window_paired_bootstrap.csv")
    pb = pb[(pb.source == "dev_raw") & (pb.metric == "mae_kg")].set_index(["window", "comparison"])
    hb = pd.read_csv(RESULTS / "E1b" / "handover_paired_bootstrap.csv").set_index(["comparison", "metric"])
    grid = pd.read_csv(RESULTS / "E1b" / "delta_grid_all150.csv").set_index("delta_s")
    t5 = pd.read_csv(RESULTS / "E1b" / "table5_style_summary.csv").set_index(["source", "model"])
    cited["E1"] = {
        "crossover": cx,
        "rf_median_abs_first_above_kg": {str(th): int(np.flatnonzero(rf > th)[0]) for th in (1, 10, 100)},
        "lstm_median_signed_kg": {str(t): float(lstm_signed.loc[t]) for t in (0, 30, 59, 60)},
        "lstm_lowest_of_four_after_t_star_fraction": float(np.mean(
            [med["lstm"][t] < min(med["random_forest"][t], med["knn"][t], med["tcn"][t]) for t in range(cx["crossover_t_star_s"], TMAX + 1)])),
        "paired_window_mae": {f"{w}|{c}": pb.loc[(w, c), ["mean_diff", "ci_low", "ci_high", "p"]].to_dict()
                              for w, c in pb.index},
        "handover_paired": {f"{c}|{m}": hb.loc[(c, m), ["mean_diff", "ci_low", "ci_high", "p"]].to_dict() for c, m in hb.index},
        "delta_grid_mae": grid.case_macro_mae_kg.to_dict(),
        "table5_style": {f"{s}|{m}": t5.loc[(s, m)].to_dict() for s, m in t5.index},
    }
    cs = pd.read_csv(RESULTS / "E1b" / "table5_style_case_metrics.csv")
    piv = cs[cs.source == "dev_raw"].pivot(index="case_id", columns="model", values="trajectory_mae_kg")
    cited["E1"]["handover_lower_mae_cases"] = {m: int((piv.handover < piv[m]).sum()) for m in ("lstm", "random_forest")}
    cited["E1"]["n_cases"] = int(len(piv))
    frozen = FROZEN
    cited["E1"]["final_epochs"] = {m: {"final": int(frozen[m]["final_epoch"]), "folds": [int(v) for v in frozen[m]["fold_candidate_best_epochs"]]}
                                   for m in ("lstm", "tcn")}
    cfg = pd.read_csv(CROSS_VALIDATION / "reports/selected_configurations.csv")
    cfg["selected_configuration"] = cfg.selected_configuration.apply(json.loads)
    cfg.to_csv(OUT / "S3_fold_configurations.csv", index=False)


def part_e2(cited: dict) -> None:
    s = pd.read_csv(RESULTS / "E2" / "robustness_summary.csv")
    s = s[s.output == "raw"]
    s.to_csv(OUT / "E2_summary_raw.csv", index=False)
    single = pd.read_csv(RESULTS / "E2" / "single_signal_stuck_ranking.csv")
    single.to_csv(OUT / "S5_single_signal_failures.csv", index=False)
    chk = json.loads((RESULTS / "E2" / "clean_check.json").read_text())
    clean = s[s.family == "clean"].set_index("model")
    e1 = pd.read_csv(RESULTS / "E1b" / "table5_style_summary.csv").set_index(["source", "model"])
    chk["handover_clean_vs_E1b_kg"] = float(clean.loc["handover", "trajectory_mae_kg_mean"] - e1.loc[("dev_raw", "handover"), "trajectory_mae_kg"])
    cols = ["trajectory_mae_kg_mean", "delta_trajectory_mae_kg_mean", "delta_trajectory_mae_kg_ci_low", "delta_trajectory_mae_kg_ci_high",
            "delta_final_absolute_error_kg_mean", "mae_0_600_kg_mean", "delta_mae_0_600_kg_mean", "delta_mae_600_2000_kg_mean", "final_signed_error_kg_mean"]
    from core import FEATURES, case_table as _ct, load_raw
    raw = load_raw()
    J = {nm: i for i, nm in enumerate(FEATURES)}
    disp = single[(single.model == "lstm") & (single["class"] == "dispensable")].param.tolist()
    ctab = _ct(raw)
    xdev = raw["x"][ctab[ctab.split == "dev"]["index"].to_numpy()]
    variation = {s_: {"cases_with_change": int(((xdev[:, :, J[s_]].max(axis=1) - xdev[:, :, J[s_]].min(axis=1)) > 1e-9).sum()),
                      "lstm_delta_mae_kg": float(single[(single.model == "lstm") & (single.param == s_)].delta_trajectory_mae_kg_mean.iloc[0])}
                 for s_ in disp}
    mae = single.pivot(index="param", columns="model", values="trajectory_mae_kg_mean")
    k = single[single.model == "knn"]
    fallback = {"rf_lower_than_knn": int((mae.random_forest < mae.knn).sum()), "n_signals": int(len(mae)),
                "exceptions": mae.index[mae.random_forest >= mae.knn].tolist(),
                "knn_max_increase_kg": float(k.delta_trajectory_mae_kg_mean.max()), "knn_max_mae_0_600_kg": float(k.mae_0_600_kg_mean.max()),
                "handover_mae_b_msrv_frozen_kg": float(mae.loc["b-MSRV", "handover"]), "rf_mae_b_msrv_frozen_kg": float(mae.loc["b-MSRV", "random_forest"])}
    cited["E2"] = {"clean_check": chk, "lstm_dispensable_signal_variation": variation, "single_signal_fallback": fallback,
                   "by_scenario": {f"{r.family}|{r.param}|{r.model}": {c: float(getattr(r, c)) for c in cols} for r in s.itertuples()},
                   "single_counts": {m: g["class"].value_counts().to_dict() for m, g in single.groupby("model")},
                   "single_critical": {m: g[g["class"] == "critical"].sort_values("delta_trajectory_mae_kg_mean", ascending=False)
                                       [["param", "delta_trajectory_mae_kg_mean", "relative_increase"]].values.tolist()
                                       for m, g in single.groupby("model")}}


def e3_metrics(splits: list[str]) -> pd.DataFrame:
    ct = pd.read_csv(RESULTS / "G0" / "case_table.csv").set_index("case_id")
    d_star = json.loads((RESULTS / "E1b" / "delta_star.json").read_text())["delta_star_s"]
    rows = []
    for split in splits:
        pred = {}
        for m in ["lstm", "tcn", "random_forest", "knn"]:
            for sd in (E3_SEEDS if m != "knn" else (42,)):
                path = RESULTS / "E3" / "predictions" / f"{split}_{m}_seed{sd}.csv.gz"
                if PARTIAL and not path.exists():
                    MISSING.append(path.name)
                    continue
                df = pd.read_csv(path).sort_values(["case_id", "time_s"])
                pred[(m, sd)] = {c: (g.prediction_raw_kg.to_numpy(float), g.truth_kg.to_numpy(float)) for c, g in df.groupby("case_id")}
        for sd in E3_SEEDS:
            if PARTIAL and not {("lstm", sd), ("random_forest", sd)} <= set(pred):
                continue
            # handover_checked switches to the LSTM at the opening when the observed relief delay is out of the training range
            for name, delta in (("handover", d_star), ("handover_checked", 0 if split in OUT_OF_RANGE else d_star)):
                pred[(name, sd)] = {c: (np.where(T < int(ct.loc[c, "relief_s"]) + delta, p_rf, pred[("lstm", sd)][c][0]), o)
                                    for c, (p_rf, o) in pred[("random_forest", sd)].items()}
        for (m, sd), cases in pred.items():
            for c, (p, o) in cases.items():
                r = case_metrics(p, o, int(ct.loc[c, "isolation_s"]), int(ct.loc[c, "relief_s"]))
                rel = int(ct.loc[c, "relief_s"])
                r["after_relief_mae_kg"] = float(np.mean(np.abs(p[rel:] - o[rel:])))
                r["post_relief_0_240_mae_kg"] = float(np.mean(np.abs(p[rel:rel + 240] - o[rel:rel + 240])))
                r.update(split=split, model=m, seed=sd, case_id=c)
                rows.append(r)
    return pd.DataFrame(rows)


def part_e3(cited: dict) -> None:
    by_seed = e3_metrics([f"C0-{k}" for k in range(5)] + ["X1", "X2", "X3", "X4"])
    by_seed.to_csv(RESULTS / "E3" / "e3_case_metrics.csv", index=False)
    by_seed = by_seed[by_seed.model.isin(MODELS)]
    seed_mean = by_seed.assign(kind=np.where(by_seed.split.str.startswith("C0"), "C0", by_seed.split))
    # case-level metrics are averaged over the training seeds before the paired case bootstrap
    cm = by_seed.drop(columns="seed").groupby(["split", "model", "case_id"], as_index=False).mean()
    ct = pd.read_csv(RESULTS / "G0" / "case_table.csv").set_index("case_id")
    c0 = cm[cm.split.str.startswith("C0")].set_index(["model", "case_id"])
    rng = np.random.default_rng(SEED)
    metrics = ["trajectory_mae_kg", "final_absolute_error_kg", "final_signed_error_kg", "final_relative_error_percent",
               "post_relief_0_120_mae_kg", "after_relief_mae_kg", "early_0_600_mae_kg"]
    rows = []
    for split, col, level in (("X1", "relief_delay_min", 10), ("X2", "relief_delay_min", 6),
                              ("X3", "isolation_delay_min", 5), ("X4", "isolation_delay_min", 1)):
        for m in MODELS:
            x = cm[(cm.split == split) & (cm.model == m)].set_index("case_id")
            if x.empty:
                continue
            assert set(ct.loc[x.index, col]) == {level}
            ctrl = c0.loc[m].loc[x.index]
            rec = {"split": split, "factor": col, "held_out_level": level, "model": m, "n_cases": len(x)}
            for k in metrics:
                d = (x[k] - ctrl[k]).to_numpy(float)
                lo, hi, p = boot_ci(d, rng)
                rec.update({f"{k}_control": float(ctrl[k].mean()), f"{k}_extrap": float(x[k].mean()),
                            f"{k}_diff": float(d.mean()), f"{k}_diff_ci_low": lo, f"{k}_diff_ci_high": hi, f"{k}_diff_p": p})
            sx = seed_mean[(seed_mean.kind == split) & (seed_mean.model == m)].set_index(["seed", "case_id"]).trajectory_mae_kg
            sc = seed_mean[(seed_mean.kind == "C0") & (seed_mean.model == m)].set_index(["seed", "case_id"]).trajectory_mae_kg
            dd = (sx - sc.loc[sx.index]).groupby(level="seed").mean()
            rec["trajectory_mae_kg_diff_by_seed"] = [float(v) for v in dd]
            rows.append(rec)
    ex = pd.DataFrame(rows)
    ex.to_csv(OUT / "E3_extrapolation_summary.csv", index=False)
    pooled = c0.groupby(level="model")[metrics].mean()
    pooled.to_csv(OUT / "E3_control_pooled.csv")
    pooled_seed = by_seed[by_seed.split.str.startswith("C0")].groupby(["model", "seed"]).trajectory_mae_kg.mean()
    old = pd.read_csv(CROSS_VALIDATION / "reports/oof_case_metrics.csv").groupby("model").trajectory_mae_kg.mean()
    obs_iso = (ct.isolation_s - ct.trip_s) - 60 * ct.isolation_delay_min
    obs_rel = (ct.relief_s - ct.trip_s) - 60 * ct.relief_delay_min
    timing = {"n_cases": int(len(ct)), "max_abs_isolation_delay_error_s": float(obs_iso.abs().max()),
              "max_abs_relief_delay_error_s": float(obs_rel.abs().max())}
    cited["E3"] = {"summary": ex.to_dict(orient="records"), "control_pooled": pooled.to_dict(orient="index"),
                   "control_pooled_by_seed": {m: [float(x) for x in g] for m, g in pooled_seed.groupby(level="model")},
                   "original_oof_trajectory_mae": old.to_dict(), "spds_timing_check": timing,
                   "complete": not MISSING, "missing": MISSING}


def part_e3b(cited: dict) -> None:
    """Relief delay withheld one or two grid steps beyond the training range: the same 30 cases at three distances."""
    n0 = len(MISSING)
    two = e3_metrics(["H2", "L2"])
    two.to_csv(RESULTS / "E3" / "e3b_case_metrics.csv", index=False)
    allm = pd.concat([pd.read_csv(RESULTS / "E3" / "e3_case_metrics.csv"), two], ignore_index=True)
    allm["kind"] = np.where(allm.split.str.startswith("C0"), "C0", allm.split)
    keys = ["trajectory_mae_kg", "final_signed_error_kg", "final_absolute_error_kg", "after_relief_mae_kg", "post_relief_0_240_mae_kg"]
    models = MODELS + ["handover_checked"]
    ct = pd.read_csv(RESULTS / "G0" / "case_table.csv").set_index("case_id")
    rng = np.random.default_rng(SEED + 5)
    rows, paired, by_seed = [], {}, {}
    value = {}
    for level, kinds in ((10, ("C0", "X1", "H2")), (6, ("C0", "X2", "L2"))):
        cases = sorted(allm[allm.kind == kinds[1]].case_id.unique())
        assert len(cases) == 30 and set(ct.loc[cases, "relief_delay_min"]) == {level}
        for m in models:
            for dist, kind in enumerate(kinds):
                g = allm[(allm.kind == kind) & (allm.model == m) & allm.case_id.isin(cases)]
                if g.empty:
                    continue
                v = g.groupby("case_id")[keys].mean().loc[cases]
                value[(level, m, dist)] = v
                lo, hi, _ = boot_ci(v.trajectory_mae_kg.to_numpy(float), rng)
                rows.append({"level": str(level), "model": m, "distance_min": dist, "n_cases": len(v), "n_seeds": int(g.seed.nunique()),
                             **{k: float(v[k].mean()) for k in keys}, "trajectory_mae_ci_low": lo, "trajectory_mae_ci_high": hi})
                by_seed[f"{level}|{m}|{dist}"] = [float(x) for x in g.groupby("seed").trajectory_mae_kg.mean()]
    for m in models:
        for dist in range(3):
            if (10, m, dist) in value and (6, m, dist) in value:
                v = pd.concat([value[(10, m, dist)], value[(6, m, dist)]])
                lo, hi, _ = boot_ci(v.trajectory_mae_kg.to_numpy(float), rng)
                rows.append({"level": "both", "model": m, "distance_min": dist, "n_cases": len(v), "n_seeds": 0,
                             **{k: float(v[k].mean()) for k in keys}, "trajectory_mae_ci_low": lo, "trajectory_mae_ci_high": hi})
        for level in (10, 6):
            for a, b in ((2, 0), (2, 1)):
                if (level, m, a) in value and (level, m, b) in value:
                    d = (value[(level, m, a)] - value[(level, m, b)]).trajectory_mae_kg.to_numpy(float)
                    lo, hi, _ = boot_ci(d, rng)
                    paired[f"{level}|{m}|{a}-{b}"] = {"mean_diff": float(d.mean()), "ci_low": lo, "ci_high": hi}
    checked = {}
    for dist in (1, 2):
        v = {m: pd.concat([value[(10, m, dist)], value[(6, m, dist)]]).trajectory_mae_kg for m in ("handover_checked", "handover", "lstm")}
        for other in ("lstm", "handover"):
            d = (v["handover_checked"] - v[other]).to_numpy(float)
            lo, hi, _ = boot_ci(d, rng)
            checked[f"{dist}|{other}"] = {"mean_diff": float(d.mean()), "ci_low": lo, "ci_high": hi, "cases_lower": int((d < 0).sum()),
                                          "n_cases": len(d)}
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "E3b_distance_summary.csv", index=False)
    cited["E3b"] = {"summary": out.to_dict(orient="records"), "paired": paired, "by_seed": by_seed, "range_check": checked,
                    "n_training_cases": {"0": 120, "1": 120, "2": 90}, "complete": len(MISSING) == n0, "missing": MISSING[n0:]}


def part_e4b(cited: dict) -> None:
    s = pd.read_csv(RESULTS / "E4" / "online_update_summary.csv")
    s.to_csv(OUT / "E4b_online_update.csv", index=False)
    cited["E4b"] = {f"{r['model']}|{r['gamma']:g}|{int(r['delay_s'])}": {k: float(v) for k, v in r.items() if k not in ("model", "gamma", "delay_s")}
                    for r in s.to_dict(orient="records")}
    # coverage of the cross-fitted LSTM envelopes 180-300 s after the relief-valve opening, when the trajectories have diverged
    z = np.load(RESULTS / "figure_data" / "envelope.npz")
    rel, err = z["relief_s"].astype(int), np.abs(z["error"].astype(float))
    pick = lambda a: np.concatenate([a[i, t + 180: t + 301] for i, t in enumerate(rel)])
    cited["E4b"]["after_relief_180_300_s"] = {f"{k}_{q}": float(100 * pick(err <= z[k]).mean() if q == "coverage_pct" else pick(z[k]).mean())
                                              for k in ("static", "event", "online60") for q in ("coverage_pct", "halfwidth_kg")}


def part_e4(cited: dict) -> None:
    s = pd.read_csv(RESULTS / "E4" / "envelope_crossfit_summary.csv")
    c = pd.read_csv(RESULTS / "E4" / "envelope_case_coverage.csv")
    t = pd.read_csv(RESULTS / "E4" / "envelope_test_coverage.csv")
    s.to_csv(OUT / "S7_envelope_coverage.csv", index=False)
    cited["E4"] = {"crossfit": s.to_dict(orient="records"), "case_coverage": c.to_dict(orient="records"),
                   "test": t.to_dict(orient="records")}


def part_e1c(cited: dict) -> None:
    s = pd.read_csv(RESULTS / "E1c" / "summary.csv").set_index(["source", "model"])
    pb = pd.read_csv(RESULTS / "E1c" / "paired_bootstrap.csv").set_index(["comparison", "metric"])
    cited["E1c"] = {"delta": json.loads((RESULTS / "E1c" / "delta_star.json").read_text()),
                    "summary": {f"{a}|{b}": s.loc[(a, b)].to_dict() for a, b in s.index},
                    "paired": {f"{c}|{m}": pb.loc[(c, m), ["mean_diff", "ci_low", "ci_high", "p"]].to_dict() for c, m in pb.index}}


def part_e2b(cited: dict) -> None:
    s = pd.read_csv(RESULTS / "E2b" / "robustness_summary.csv")
    s.to_csv(OUT / "E2b_summary_raw.csv", index=False)
    cols = [c for c in s.columns if c.endswith("_mean") or "_ci_" in c]
    cited["E2b"] = {"by_scenario": {f"{r['family']}|{r['param']}|{r['model']}": {c: float(r[c]) for c in cols} for _, r in s.iterrows()},
                    "consistency": json.loads((RESULTS / "E2b" / "consistency_with_E2.json").read_text())}


def part_e5(cited: dict) -> None:
    cited["E5"] = json.loads((RESULTS / "E5" / "mechanism.json").read_text())
    pd.DataFrame(cited["E5"]["seeds"]).to_csv(OUT / "E5_seed_summary.csv", index=False)


def part_e6(cited: dict) -> None:
    """Physical explanation of the ranking: pressure difference, leak rate, relief delay and switching delay."""
    cited["E6"] = json.loads((RESULTS / "E6" / "physics.json").read_text())
    e = pd.read_csv(RESULTS / "E6" / "late_signed_error_by_delay.csv")
    cited["E6"]["late_signed_error_by_delay_kg"] = {f"{r.model}|{int(r.relief_delay_min)}": float(r.signed_error_kg) for r in e.itertuples()}


def part_fig1(cited: dict) -> None:
    """Event times of the case in Fig. 1c and the leakage after the pressurizer relief valve closed."""
    z = np.load(RESULTS / "figure_data" / "schematic.npz")
    q, rate, end = z["Q"], z["rate"], int(z["event_prv"][1])
    assert rate[end] == rate[end + 1] == 0
    cited["Fig1"] = {"case": str(z["case"]), "events_s": {k[6:]: [int(v) for v in z[k]] for k in z.files if k.startswith("event_")},
                     "prv_close_s": end, "later_max_rate_kg_s": float(rate[end + 1:].max()),
                     "later_leakage_kg": float(q[-1] - q[end]), "later_share_pct": float(100 * (q[-1] - q[end]) / q[-1])}


def write_summary(cited: dict) -> None:
    """Short human-readable digest of the key numbers."""
    L = ["# Key results of the analyses", "", "All values come from `cited_numbers.json` (written by the same script).", ""]
    if "E1" in cited:
        e = cited["E1"]
        t5 = e["table5_style"]
        L += ["## E1/E1b early-phase errors and RF-to-LSTM handover (development raw OOF, 150 cases)", "",
              f"- Crossover: LSTM median absolute error below RF from {e['crossover']['crossover_t_star_s']} s "
              f"({100 * e['crossover']['fraction_seconds_lstm_better_after_t_star']:.1f}% of later seconds)",
              f"- Handover delay selected in all folds: {e['crossover']['delta_star_s']} s",
              f"- Trajectory MAE: LSTM {t5['dev_raw|lstm']['trajectory_mae_kg']:.1f}, RF {t5['dev_raw|random_forest']['trajectory_mae_kg']:.1f}, "
              f"handover {t5['dev_raw|handover']['trajectory_mae_kg']:.1f} kg; test (corrected) handover "
              f"{t5['test_cummax|handover']['trajectory_mae_kg']:.1f} kg", ""]
    if "E1c" in cited:
        c = cited["E1c"]
        L += ["## E1c kNN-to-LSTM handover", "",
              f"- Delay {c['delta']['delta_star_s']} s; development trajectory MAE {c['summary']['dev_raw|handover_knn']['trajectory_mae_kg']:.1f} kg; "
              f"test (corrected) {c['summary']['test_cummax|handover_knn']['trajectory_mae_kg']:.1f} kg", ""]
    if "E2" in cited:
        b = cited["E2"]["by_scenario"]
        L += ["## E2 robustness (increase in trajectory MAE, kg)", "", "| Scenario | LSTM | RF | kNN | RF-LSTM handover |", "|---|---|---|---|---|"]
        for key in ("noise|0.01", "noise|0.05", "calibration_bias|0.01", "delay|10", "delay|60", "stuck_group|pressurizer"):
            L.append(f"| {key} | " + " | ".join(f"{b[key + '|' + m]['delta_trajectory_mae_kg_mean']:.1f}" for m in ("lstm", "random_forest", "knn", "handover")) + " |")
        L += ["", f"- Single-signal failures (classes by model): {cited['E2']['single_counts']}", ""]
    if "E3" in cited:
        L += ["## E3 extrapolation (trajectory MAE, interpolation -> extrapolation, kg)", ""]
        for r in cited["E3"]["summary"]:
            L.append(f"- {r['split']} ({r['factor']} = {r['held_out_level']}), {r['model']}: {r['trajectory_mae_kg_control']:.1f} -> "
                     f"{r['trajectory_mae_kg_extrap']:.1f} (final signed {r['final_signed_error_kg_control']:+.1f} -> {r['final_signed_error_kg_extrap']:+.1f})")
        L.append("")
    if "E3b" in cited:
        L += ["## E3b distance to the nearest training level of the relief delay (trajectory MAE, kg, 10 and 6 min cases pooled)", "",
              "| Model | 0 min | 1 min | 2 min |", "|---|---|---|---|"]
        t = {(r["model"], r["distance_min"]): r["trajectory_mae_kg"] for r in cited["E3b"]["summary"] if r["level"] == "both"}
        for m in MODELS + ["handover_checked"]:
            L.append(f"| {m} | " + " | ".join(f"{t[(m, d)]:.1f}" if (m, d) in t else "-" for d in range(3)) + " |")
        L.append("")
    if "E4" in cited:
        L += ["## E4 envelopes (LSTM, cross-fitted coverage static/event-conditioned)", ""]
        for r in cited["E4"]["crossfit"]:
            if r["model"] == "lstm":
                L.append(f"- {r['window']}: {100 * r['static_coverage']:.1f}% / {100 * r['event_coverage']:.1f}%, half-width "
                         f"{r['static_halfwidth_kg']:.1f} / {r['event_halfwidth_kg']:.1f} kg")
    if "E4b" in cited:
        L += ["", "## E4b online update of the event-conditioned envelope (LSTM, gamma = 0.001 per second)", ""]
        for k in ("lstm|0|0", "lstm|0.001|60", "lstm|0.001|300"):
            r = cited["E4b"][k]
            L.append(f"- {k}: coverage {100 * r['coverage']:.1f}%, half-width {r['halfwidth_kg']:.1f} kg, minimum case coverage "
                     f"{100 * r['case_min']:.1f}%, cases below 80%: {int(r['cases_below_80'])}")
    if "E5" in cited:
        L += ["", "## E5 factors that determine the ranking (error = floor + share x divergence)", ""]
        for r in cited["E5"]["seeds"]:
            L.append(f"- {r['model']} seed {r['seed']}: floor {r['floor_kg']:.1f} kg, share {r['share']:.3f}, R2 {r['r2']:.3f}, trajectory MAE {r['trajectory_mae_kg']:.1f} kg")
    if "E6" in cited:
        e = cited["E6"]
        d = e["per_minute_of_relief_delay"]
        L += ["", "## E6 physical explanation of the ranking and of the switching delay (150 development cases)", "",
              f"- After the relief-valve opening: pressure difference {e['at_opening']['dp']['mean']:.2f} -> {e['after_240_s']['dp']['mean']:.2f} MPa, leak rate "
              f"{e['at_opening']['q']['mean']:.1f} -> {e['after_240_s']['q']['mean']:.1f} kg/s within 240 s",
              f"- End of the leak-rate fall {e['end_of_fall_s']['mean']:.1f} s after the opening ({e['end_of_fall_s']['min']:.0f} to {e['end_of_fall_s']['max']:.0f} s)",
              f"- One minute of relief delay: end of the fall {d['end_of_fall_after_rupture_s']['per_min']:+.1f} s, leakage at that time {d['leakage_at_end_of_fall_kg']['per_min']:+.1f} kg",
              "- Signed error from 240 s after the opening per minute of relief delay: " +
              ", ".join(f"{m} {e['late_signed_error_per_minute_kg'][m + '|42']['per_min']:+.1f} kg" for m in ("random_forest", "knn", "lstm", "tcn")),
              f"- Best switching delay by early model and seed: {e['best_switching_delay_s']}"]
    (RESULTS / "summary.md").write_text("\n".join(L) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="E1,E1c,E2,E2b,E3,E3b,E4,E4b,E5,E6,Fig1")
    ap.add_argument("--partial", action="store_true", help="allow missing E3 refits (interim tables only)")
    a = ap.parse_args()
    global PARTIAL
    PARTIAL = a.partial
    OUT.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "cited_numbers.json"
    cited = json.loads(path.read_text()) if path.exists() else {}
    for part in a.parts.split(","):
        {"E1": part_e1, "E1c": part_e1c, "E2": part_e2, "E2b": part_e2b, "E3": part_e3, "E3b": part_e3b, "E4": part_e4,
         "E4b": part_e4b, "E5": part_e5, "E6": part_e6, "Fig1": part_fig1}[part](cited)
    path.write_text(json.dumps(cited, indent=1, default=float))
    write_summary(cited)
    print("written", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()

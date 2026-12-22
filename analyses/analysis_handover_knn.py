#!/usr/bin/env python
"""E1c and E2b: kNN-to-LSTM handover, the noise-robust variant of the RF-to-LSTM handover of E1b.

No training. E1c selects the switching delay within each outer fold from the saved out-of-fold predictions, exactly
as E1b does for the RF-to-LSTM handover, and evaluates the saved test predictions (no new inference on test cases).
E2b repeats the E2 perturbations (without the 34 single-signal failures, which are LSTM-dominated after the switch)
for the LSTM and kNN outer-fold models and composes the kNN-to-LSTM handover from the perturbed b-MSRV trigger.

Usage: python analysis_handover_knn.py --part E1c      (seconds)
       python analysis_handover_knn.py --part E2b      (about 20-30 min with one worker)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

import analysis_robustness as rob
from analysis_early_phase import DELTAS, load_traj, window_rows
from core import (CROSS_VALIDATION, FINAL_EVALUATION, RESULTS, TMAX, case_metrics, case_table, cummax_correct,
                  fold_data, load_checkpoint, load_joblib_model, load_raw, log, make_arrays, predict_fold, prepare,
                  reconstruct, split_cases)

OUT_C = RESULTS / "E1c"
OUT_B = RESULTS / "E2b"
T = np.arange(TMAX + 1)
SEED = 20261221
B = 2000


def handover(early: np.ndarray, late: np.ndarray, relief_s: int, delta: int) -> np.ndarray:
    return np.where(T < relief_s + delta, early, late)


def boot(d: np.ndarray, rng) -> tuple[float, float, float]:
    m = d[rng.integers(0, len(d), size=(B, len(d)))].mean(axis=1)
    return float(np.quantile(m, .025)), float(np.quantile(m, .975)), min(1.0, 2 * min(float(np.mean(m <= 0)), float(np.mean(m >= 0))))


def part_e1c() -> None:
    OUT_C.mkdir(parents=True, exist_ok=True)
    ct = pd.read_csv(RESULTS / "G0" / "case_table.csv").set_index("case_id")
    ev = {c: {"trip_s": int(r.trip_s), "isolation_s": int(r.isolation_s), "relief_s": int(r.relief_s)} for c, r in ct.iterrows()}
    dev = load_traj(CROSS_VALIDATION / "reports/oof_physical_trajectory_predictions.csv.gz")
    test = load_traj(FINAL_EVALUATION / "reports/supplementary_final_test_raw_predictions.csv")
    cases = sorted(dev["lstm"])
    fold = ct.loc[cases, "outer_fold"].astype(int)
    score = {(d, c): float(np.mean(np.abs(handover(dev["knn"][c][0], dev["lstm"][c][0], ev[c]["relief_s"], d) - dev["lstm"][c][1])))
             for d in DELTAS for c in cases}
    chosen = {}
    for k in range(5):
        tr = [c for c in cases if fold[c] != k]
        chosen[k] = min(DELTAS, key=lambda d: (np.mean([score[(d, c)] for c in tr]), d))
    star = min(DELTAS, key=lambda d: (np.mean([score[(d, c)] for c in cases]), d))
    pd.DataFrame([{"outer_fold": k, "selected_delta_s": v} for k, v in chosen.items()]).to_csv(OUT_C / "delta_selection.csv", index=False)
    pd.DataFrame([{"delta_s": d, "case_macro_mae_kg": np.mean([score[(d, c)] for c in cases])} for d in DELTAS]).to_csv(
        OUT_C / "delta_grid_all150.csv", index=False)
    (OUT_C / "delta_star.json").write_text(json.dumps({"delta_star_s": star, "fold_deltas_s": chosen}, indent=1))
    rf_star = json.loads((RESULTS / "E1b" / "delta_star.json").read_text())
    traj = {"dev_raw": {}, "test_raw": {}}
    for c in cases:
        traj["dev_raw"].setdefault("handover_knn", {})[c] = (handover(dev["knn"][c][0], dev["lstm"][c][0], ev[c]["relief_s"], chosen[int(fold[c])]), dev["lstm"][c][1])
        traj["dev_raw"].setdefault("handover", {})[c] = (handover(dev["random_forest"][c][0], dev["lstm"][c][0], ev[c]["relief_s"],
                                                                   int(rf_star["fold_deltas_s"][str(int(fold[c]))])), dev["lstm"][c][1])
        for m in ("lstm", "random_forest", "knn"):
            traj["dev_raw"].setdefault(m, {})[c] = dev[m][c]
    for c in sorted(test["lstm"]):
        traj["test_raw"].setdefault("handover_knn", {})[c] = (handover(test["knn"][c][0], test["lstm"][c][0], ev[c]["relief_s"], star), test["lstm"][c][1])
        traj["test_raw"].setdefault("handover", {})[c] = (handover(test["random_forest"][c][0], test["lstm"][c][0], ev[c]["relief_s"],
                                                                    rf_star["delta_star_s"]), test["lstm"][c][1])
        for m in ("lstm", "random_forest", "knn"):
            traj["test_raw"].setdefault(m, {})[c] = test[m][c]
    rows, wrows = [], []
    for s_name in ("dev_raw", "test_raw"):
        for m, cs in traj[s_name].items():
            for c, (p, o) in cs.items():
                for out_name, pp in ((s_name, p), (s_name.replace("raw", "cummax"), cummax_correct(p))):
                    r = case_metrics(pp, o, ev[c]["isolation_s"], ev[c]["relief_s"])
                    r.update(source=out_name, model=m, case_id=c)
                    rows.append(r)
                    wrows += window_rows(out_name, m, c, pp, o, ev[c])
    cm = pd.DataFrame(rows)
    cm.to_csv(OUT_C / "case_metrics.csv", index=False)
    cm.groupby(["source", "model"]).mean(numeric_only=True).to_csv(OUT_C / "summary.csv")
    wm = pd.DataFrame(wrows)
    wm.groupby(["source", "model", "window"]).mean(numeric_only=True).to_csv(OUT_C / "window_summary.csv")
    rng = np.random.default_rng(SEED)
    sub = cm[cm.source == "dev_raw"].set_index(["model", "case_id"])
    pr = []
    for b in ("lstm", "handover", "random_forest", "knn"):
        for metric in ("trajectory_mae_kg", "trajectory_rmse_kg", "final_absolute_error_kg", "early_0_600_mae_kg"):
            d = (sub.loc["handover_knn"][metric] - sub.loc[b][metric]).to_numpy(float)
            lo, hi, p = boot(d, rng)
            pr.append({"comparison": f"handover_knn_minus_{b}", "metric": metric, "mean_diff": d.mean(), "ci_low": lo, "ci_high": hi, "p": p})
    pd.DataFrame(pr).to_csv(OUT_C / "paired_bootstrap.csv", index=False)
    print(json.dumps({"fold_deltas": chosen, "delta_star": star}), "\n",
          cm.groupby(["source", "model"])[["trajectory_mae_kg", "early_0_600_mae_kg", "final_absolute_error_kg"]].mean().round(2))


def load_lstm_knn(k: int) -> dict:
    base = CROSS_VALIDATION / f"artifacts/cv/fold_{k}"
    m = {}
    m["lstm"], _ = load_checkpoint(base / "lstm" / "refit/seed_42/best_checkpoint.pt")
    m["knn"] = load_joblib_model(base / "knn/model.joblib")
    return m


def run_fold(k: int, scen: list[dict], delta_knn: int, delta_rf: int) -> list[dict]:
    import torch
    torch.set_num_threads(1)
    raw = load_raw()
    ct = case_table(raw)
    _, sc, _, _ = fold_data(raw, ct, k)
    rob.SC_RANGE = sc["x_rng"]
    _, ev_cases = split_cases(ct, f"C0-{k}")
    index = {str(c): i for i, c in enumerate(raw["case_ids"])}
    models = load_lstm_knn(k)
    jb = rob.J["b-MSRV"]
    rows = []
    t0 = time.perf_counter()
    for s in scen:
        xo = {c: rob.perturb(raw["x"][index[c]], s, index[c]) for c in ev_cases}
        pev = prepare(make_arrays(raw, ev_cases, xo), sc)
        preds = predict_fold(models, pev, names=("lstm", "knn"))
        traj = {m: reconstruct(v, pev) for m, v in preds.items()}
        for c in ev_cases:
            hit = np.flatnonzero(xo[c][:, jb] >= 0.5)
            opening = int(hit[0]) if hit.size else 10 ** 9
            traj.setdefault("handover_knn", {})[c] = (np.where(T < opening + delta_knn, traj["knn"][c][0], traj["lstm"][c][0]), traj["lstm"][c][1])
        for m, cases in traj.items():
            for c, (p, o) in cases.items():
                for kind, pp in (("raw", p), ("cummax", cummax_correct(p))):
                    r = rob.metrics(pp, o)
                    r.update(scenario=s["id"], family=s["family"], param=str(s["param"]), repeat=s["repeat"], fold=k, model=m,
                             case_id=c, output=kind)
                    rows.append(r)
    log(f"E2b fold {k}: {len(scen)} scenarios in {time.perf_counter() - t0:.0f}s", OUT_B / "log.txt")
    return rows


def part_e2b(workers: int) -> None:
    OUT_B.mkdir(parents=True, exist_ok=True)
    scen = [s for s in rob.scenarios() if s["family"] != "stuck_signal"]
    dk = {int(k): int(v) for k, v in json.loads((OUT_C / "delta_star.json").read_text())["fold_deltas_s"].items()}
    dr = {int(k): int(v) for k, v in json.loads((RESULTS / "E1b" / "delta_star.json").read_text())["fold_deltas_s"].items()}
    log(f"E2b: {len(scen)} scenarios x 5 folds, workers={workers}", OUT_B / "log.txt")
    rows = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        for f in as_completed([ex.submit(run_fold, k, scen, dk[k], dr[k]) for k in range(5)]):
            rows += f.result()
    df = pd.DataFrame(rows)
    df.to_csv(OUT_B / "robustness_case_metrics.csv.gz", index=False, float_format="%.4f")
    rng = np.random.default_rng(SEED)
    raw = df[df.output == "raw"]
    per = raw.groupby(["family", "param", "model", "case_id"], as_index=False).mean(numeric_only=True)
    base = per[per.family == "clean"].set_index(["model", "case_id"])
    out = []
    for (fam, par, m), g in per.groupby(["family", "param", "model"]):
        g = g.set_index("case_id")
        bm = base.loc[m].loc[g.index]
        rec = {"family": fam, "param": par, "model": m, "n_cases": len(g)}
        for metric in ("trajectory_mae_kg", "mae_0_600_kg", "mae_600_2000_kg", "final_absolute_error_kg"):
            d = (g[metric] - bm[metric]).to_numpy(float)
            lo, hi, _ = boot(d, rng)
            rec.update({f"{metric}_mean": float(g[metric].mean()), f"delta_{metric}_mean": float(d.mean()),
                        f"delta_{metric}_ci_low": lo, f"delta_{metric}_ci_high": hi})
        out.append(rec)
    pd.DataFrame(out).to_csv(OUT_B / "robustness_summary.csv", index=False)
    e2 = pd.read_csv(RESULTS / "E2" / "robustness_case_metrics.csv.gz")
    e2 = e2[(e2.output == "raw") & e2.model.isin(["lstm", "knn"]) & (e2.family != "stuck_signal")]
    mrg = raw[raw.model.isin(["lstm", "knn"])].merge(e2, on=["scenario", "model", "case_id"], suffixes=("", "_e2"))
    (OUT_B / "consistency_with_E2.json").write_text(json.dumps(
        {"rows_compared": int(len(mrg)), "max_abs_diff_trajectory_mae_kg": float((mrg.trajectory_mae_kg - mrg.trajectory_mae_kg_e2).abs().max())}, indent=1))
    log("E2b done", OUT_B / "log.txt")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    if a.part in ("E1c", "all"):
        part_e1c()
    if a.part in ("E2b", "all"):
        part_e2b(a.workers)


if __name__ == "__main__":
    main()

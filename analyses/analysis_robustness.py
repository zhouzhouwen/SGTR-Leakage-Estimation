#!/usr/bin/env python
"""E2: robustness of the frozen fold models to degraded SPDS inputs (no training).

The seed-42 outer-fold models of the four estimators are evaluated on their own
30 outer cases (150 development cases in total). Perturbations are applied to
the 1 s physical input signals before phase construction. Targets and the
clean outer-training scalers stay unchanged. The handover estimate uses the
switching trigger observed in the perturbed b-MSRV signal.

Usage: python analysis_robustness.py --workers 3
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from core import (BINARY_SIGNALS, CROSS_VALIDATION, FEATURES, GROUPS, RESULTS, TMAX, case_table, cummax_correct,
                  fold_data, load_fold_models, load_raw, log, make_arrays, predict_fold, prepare, reconstruct,
                  split_cases)

OUT = RESULTS / "E2"
J = {n: i for i, n in enumerate(FEATURES)}
CONT = [J[n] for n in FEATURES if n not in BINARY_SIGNALS]
T = np.arange(TMAX + 1)


def scenarios() -> list[dict]:
    s = [{"id": "S0", "family": "clean", "param": 0.0, "repeat": 0}]
    for p in (0.005, 0.01, 0.02, 0.05):
        s += [{"id": f"S1-{p}-r{r}", "family": "noise", "param": p, "repeat": r, "seed": 101 + r} for r in range(5)]
    for p in (0.01, 0.02, 0.05):
        s += [{"id": f"S2-{p}-r{r}", "family": "calibration_bias", "param": p, "repeat": r, "seed": 201 + r} for r in range(5)]
    for a in (2, 5, 10):
        for sign in (1, -1):
            s.append({"id": f"S2L{'+' if sign > 0 else '-'}{a}", "family": "lsg_a_bias", "param": sign * a, "repeat": 0})
    s += [{"id": f"S3-{n}", "family": "stuck_signal", "param": n, "repeat": 0} for n in FEATURES]
    s += [{"id": f"S3G-{g}", "family": "stuck_group", "param": g, "repeat": 0} for g in GROUPS]
    s += [{"id": f"S4-{d}", "family": "delay", "param": d, "repeat": 0} for d in (10, 30, 60)]
    return s


def perturb(x: np.ndarray, sc: dict, case_index: int) -> np.ndarray:
    x = x.copy()
    rng_scale = np.asarray(SC_RANGE, dtype=np.float64)
    f, p = sc["family"], sc["param"]
    if f == "noise":
        rng = np.random.default_rng([sc["seed"], case_index])
        x[:, CONT] += rng.normal(0.0, 1.0, size=(x.shape[0], len(CONT))) * (p * rng_scale[CONT])
    elif f == "calibration_bias":
        rng = np.random.default_rng([sc["seed"], case_index])
        x[:, CONT] += (rng.normal(0.0, 1.0, size=len(CONT)) * (p * rng_scale[CONT]))[None, :]
    elif f == "lsg_a_bias":
        x[:, J["L-sg(a)"]] += float(p)
    elif f == "stuck_signal":
        x[:, J[p]] = x[0, J[p]]
    elif f == "stuck_group":
        idx = [J[n] for n in GROUPS[p]]
        x[:, idx] = x[0, idx]
    elif f == "delay":
        x = x[np.maximum(T - int(p), 0)]
    return x


SC_RANGE = None


def metrics(p: np.ndarray, o: np.ndarray) -> dict:
    e = p - o
    return {"trajectory_mae_kg": float(np.mean(np.abs(e))), "trajectory_rmse_kg": float(np.sqrt(np.mean(e ** 2))),
            "final_absolute_error_kg": float(abs(e[-1])), "final_signed_error_kg": float(e[-1]),
            "mae_0_600_kg": float(np.mean(np.abs(e[:601]))), "mae_600_2000_kg": float(np.mean(np.abs(e[600:])))}


def run_task(k: int, scen_list: list[dict], delta: int) -> list[dict]:
    import torch
    torch.set_num_threads(1)
    global SC_RANGE
    raw = load_raw()
    ct = case_table(raw)
    _, sc, _, _ = fold_data(raw, ct, k)
    SC_RANGE = sc["x_rng"]
    _, ev_cases = split_cases(ct, f"C0-{k}")
    index = {str(c): i for i, c in enumerate(raw["case_ids"])}
    models = load_fold_models(k)
    rows = []
    t0 = time.perf_counter()
    for s in scen_list:
        xo = {c: perturb(raw["x"][index[c]], s, index[c]) for c in ev_cases}
        pev = prepare(make_arrays(raw, ev_cases, xo), sc)
        preds = predict_fold(models, pev)
        traj = {m: reconstruct(v, pev) for m, v in preds.items()}
        for c in ev_cases:
            hit = np.flatnonzero(xo[c][:, J["b-MSRV"]] >= 0.5)
            trig = int(hit[0]) + delta if hit.size else 10 ** 9
            traj.setdefault("handover", {})[c] = (np.where(T < trig, traj["random_forest"][c][0], traj["lstm"][c][0]), traj["lstm"][c][1])
        for m, cases in traj.items():
            for c, (p, o) in cases.items():
                for kind, pp in (("raw", p), ("cummax", cummax_correct(p))):
                    r = metrics(pp, o)
                    r.update(scenario=s["id"], family=s["family"], param=str(s["param"]), repeat=s["repeat"],
                             fold=k, model=m, case_id=c, output=kind)
                    rows.append(r)
    log(f"E2 fold {k}: {len(scen_list)} scenarios in {time.perf_counter() - t0:.0f}s", OUT / "log.txt")
    return rows


def summarize(df: pd.DataFrame) -> None:
    rng = np.random.default_rng(20261221)
    base = df[df.family == "clean"].set_index(["model", "case_id", "output"])
    per_case = df.groupby(["family", "param", "model", "case_id", "output"], as_index=False).mean(numeric_only=True)
    rows = []
    for (fam, par, m, out), g in per_case.groupby(["family", "param", "model", "output"]):
        g = g.set_index("case_id")
        b = base.xs((m, out), level=("model", "output")).loc[g.index]
        rec = {"family": fam, "param": par, "model": m, "output": out, "n_cases": len(g)}
        for metric in ("trajectory_mae_kg", "final_absolute_error_kg", "mae_0_600_kg", "mae_600_2000_kg"):
            d = (g[metric] - b[metric]).to_numpy(float)
            bm = d[rng.integers(0, len(d), size=(2000, len(d)))].mean(axis=1)
            rec[f"{metric}_mean"] = float(g[metric].mean())
            rec[f"delta_{metric}_mean"] = float(d.mean())
            rec[f"delta_{metric}_ci_low"] = float(np.quantile(bm, .025))
            rec[f"delta_{metric}_ci_high"] = float(np.quantile(bm, .975))
        rec["final_signed_error_kg_mean"] = float(g["final_signed_error_kg"].mean())
        rows.append(rec)
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "robustness_summary.csv", index=False)
    single = summ[(summ.family == "stuck_signal") & (summ.output == "raw")].copy()
    clean = summ[(summ.family == "clean") & (summ.output == "raw")].set_index("model")["trajectory_mae_kg_mean"]
    single["clean_mae_kg"] = single.model.map(clean)
    single["relative_increase"] = single["delta_trajectory_mae_kg_mean"] / single["clean_mae_kg"]
    single["class"] = np.where(single.relative_increase > 0.5, "critical",
                               np.where(single.relative_increase < 0.05, "dispensable", "intermediate"))
    single.sort_values(["model", "delta_trajectory_mae_kg_mean"], ascending=[True, False]).to_csv(OUT / "single_signal_stuck_ranking.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--chunks", type=int, default=2)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    deltas = pd.read_csv(RESULTS / "E1b" / "delta_selection.csv").set_index("outer_fold")["selected_delta_s"].to_dict()
    scen = scenarios()
    tasks = [(k, scen[j::a.chunks], int(deltas[k])) for k in range(5) for j in range(a.chunks)]
    log(f"E2: {len(scen)} scenarios x 5 folds, {len(tasks)} tasks, workers={a.workers}", OUT / "log.txt")
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(run_task, *t) for t in tasks]
        for f in as_completed(futs):
            rows += f.result()
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "robustness_case_metrics.csv.gz", index=False, float_format="%.4f")
    clean = df[(df.family == "clean") & (df.output == "raw")]
    g1 = pd.read_csv(RESULTS / "G1" / "inference_reproduction.csv")
    old = pd.read_csv(CROSS_VALIDATION / "reports/oof_case_metrics.csv").set_index(["model", "case_id"])["trajectory_mae_kg"]
    chk = clean[clean.model != "handover"].set_index(["model", "case_id"])["trajectory_mae_kg"]
    (OUT / "clean_check.json").write_text(json.dumps({"max_abs_diff_vs_original_oof_kg": float((chk - old.loc[chk.index]).abs().max()),
                                                      "g1a_all_pass": bool(g1["pass"].all())}, indent=1))
    summarize(df)
    log("E2 done", OUT / "log.txt")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""E5: what determines the ranking of the models (no training, saved predictions only).

(a) Error versus trajectory divergence. D(t) is the pooled within-group standard deviation of the simulated cumulative
    leakage over the 25 cases that share rupture location and core state, i.e. the spread caused by the action timings.
    The case-mean absolute error at each second is described by floor + share * D(t).
(b) Repetition over the three saved training seeds (42, 43, 44), including both handover estimators with their frozen delays.
(c) 0-600 s error versus signal noise, from the E2 and E2b case metrics.
(d) MAE before and after the frozen 240 s switching delay, counted from the relief-valve opening, the second at which the
    mean LSTM error falls below the RF error, and the paired LSTM-minus-RF differences for each training seed.
The three final-test cases are not used.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from core import CROSS_VALIDATION, RESULTS, TMAX, case_table, cummax_correct, fold_data, load_raw, reconstruct

OUT = RESULTS / "E5"
SEED, B = 20261222, 2000
T = np.arange(TMAX + 1)
SEEDS = (42, 43, 44)
MODELS = ["lstm", "tcn", "random_forest", "knn"]


def ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    xm, ym = x.mean(), y.mean()
    b = float(((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum())
    a = float(ym - b * xm)
    return a, b, float(1 - ((y - a - b * x) ** 2).sum() / ((y - ym) ** 2).sum())


def divergence(Q: np.ndarray, g: np.ndarray, sel: list[np.ndarray] | None = None) -> np.ndarray:
    sel = sel or [np.flatnonzero(g == k) for k in range(g.max() + 1)]
    return np.sqrt(np.mean([Q[s].var(axis=0, ddof=1) for s in sel], axis=0))


def load_all():
    raw = load_raw()
    ct = case_table(raw)
    dv = ct[ct.split == "dev"].set_index("case_id").sort_index()
    ix = {c: i for i, c in enumerate(dv.index)}
    P = {(m, s): np.full((len(dv), TMAX + 1), np.nan) for m in MODELS for s in (SEEDS if m != "knn" else (42,))}
    Q = np.full((len(dv), TMAX + 1), np.nan)
    for k in range(5):
        *_, pev = fold_data(raw, ct, k)
        base = CROSS_VALIDATION / f"artifacts/cv/fold_{k}"
        for m, s in P:
            f = base / m / ("outer_prediction_scaled.npz" if s == 42 else f"refit/seed_{s}/outer_prediction_scaled.npz")
            for c, (p, o) in reconstruct(np.load(f)["prediction"], pev).items():
                P[(m, s)][ix[c]], Q[ix[c]] = p, o
    assert not np.isnan(Q).any() and not any(np.isnan(v).any() for v in P.values())
    return dv, P, Q


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dv, P, Q = load_all()
    old = pd.read_csv(CROSS_VALIDATION / "reports/stochastic_seed_stability_summary.csv").set_index(["model", "seed"]).trajectory_mae_kg
    check = max(abs(np.abs(P[k] - Q).mean() - old.loc[k]) for k in P if k[0] != "knn")
    g = dv.groupby(["location", "core_state"]).ngroup().to_numpy()
    D = divergence(Q, g)
    rel = dv.relief_s.to_numpy(int)
    d_rf = json.loads((RESULTS / "E1b/delta_star.json").read_text())["delta_star_s"]
    d_kn = json.loads((RESULTS / "E1c/delta_star.json").read_text())["delta_star_s"]
    for s in SEEDS:
        P[("handover", s)] = np.where(T[None] < rel[:, None] + d_rf, P[("random_forest", s)], P[("lstm", s)])
        P[("handover_knn", s)] = np.where(T[None] < rel[:, None] + d_kn, P[("knn", 42)], P[("lstm", s)])
    AE = {k: np.abs(v - Q) for k, v in P.items()}

    alt = {"divergence": D, "time": T.astype(float), "mean_leakage": Q.mean(0), "leak_rate": np.gradient(Q.mean(0))}
    after = T[None] >= rel[:, None]
    rows = []
    for (m, s), A in AE.items():
        a, b, r2 = ols(D, A.mean(0))
        r = {"model": m, "seed": s, "floor_kg": a, "share": b, "r2": r2, "trajectory_mae_kg": A.mean(),
             "mae_0_600_kg": A[:, :601].mean(), "after_relief_mae_kg": np.mean([A[i][after[i]].mean() for i in range(len(A))]),
             "final_absolute_error_kg": A[:, -1].mean()}
        r.update({f"r2_{k}": ols(x, A.mean(0))[2] for k, x in alt.items()})
        rows.append(r)
    seeds = pd.DataFrame(rows)
    seeds.to_csv(OUT / "seed_summary.csv", index=False)

    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(g == k) for k in range(g.max() + 1)]
    boot = {m: [] for m in MODELS}
    for _ in range(B):
        sel = [rng.choice(s, len(s)) for s in groups]
        d, al = divergence(Q, g, sel), np.concatenate(sel)
        for m in MODELS:
            boot[m].append(ols(d, AE[(m, 42)][al].mean(0)))
    fit = {}
    for m in MODELS:
        q = np.quantile(np.array(boot[m]), [0.025, 0.975], axis=0)
        r = seeds[(seeds.model == m) & (seeds.seed == 42)].iloc[0]
        fit[m] = {"floor_kg": r.floor_kg, "floor_ci": q[:, 0].tolist(), "share": r["share"], "share_ci": q[:, 1].tolist(), "r2": r.r2,
                  "r2_alternatives": {k: float(r[f"r2_{k}"]) for k in alt}}
    l, f = AE[("lstm", 42)].mean(0), AE[("random_forest", 42)].mean(0)
    last = int(np.flatnonzero(f <= l)[-1]) + 1
    pd.DataFrame({"time_s": T, "divergence_kg": D, **{f"mae_{m}_kg": AE[(m, 42)].mean(0) for m in MODELS}}).to_csv(OUT / "divergence_curve.csv", index=False)

    # (d) how the advantage of the LSTM develops after the opening; a separate generator keeps the earlier intervals unchanged
    rng2 = np.random.default_rng([SEED, 1])
    after_opening = {}
    for name, a, b in (("before_switch", 0, d_rf), ("after_switch", d_rf, None)):
        part = lambda k: np.array([AE[k][i][rel[i] + a: (rel[i] + b if b else TMAX + 1)].mean() for i in range(len(Q))])
        w = {m: part((m, 42)) for m in MODELS}
        d = w["lstm"] - w["random_forest"]
        bm = d[rng2.integers(0, len(d), (B, len(d)))].mean(1)
        after_opening[name] = {"start_s": a, "end_s": b, "mae_kg": {m: float(v.mean()) for m, v in w.items()},
                               "lstm_minus_rf": {"mean_diff": float(d.mean()), "ci_low": float(np.quantile(bm, .025)),
                                                 "ci_high": float(np.quantile(bm, .975))},
                               "lstm_minus_rf_by_seed": [float((part(("lstm", s)) - part(("random_forest", s))).mean()) for s in SEEDS]}

    # The same windows for the cumulative-maximum-corrected predictions (a causal running maximum)
    AC = {m: np.abs(np.stack([cummax_correct(p) for p in P[(m, 42)]]) - Q) for m in MODELS}
    corrected = {}
    for name, a, b in (("before_switch", 0, d_rf), ("after_switch", d_rf, None)):
        w = {m: np.array([A[i][rel[i] + a: (rel[i] + b if b else TMAX + 1)].mean() for i in range(len(Q))]) for m, A in AC.items()}
        d = w["lstm"] - w["random_forest"]
        bm = d[rng2.integers(0, len(d), (B, len(d)))].mean(1)
        corrected[name] = {"mae_kg": {m: float(v.mean()) for m, v in w.items()},
                           "lstm_minus_rf": {"mean_diff": float(d.mean()), "ci_low": float(np.quantile(bm, .025)),
                                             "ci_high": float(np.quantile(bm, .975))}}
    corrected["trajectory_mae_kg"] = {m: float(A.mean()) for m, A in AC.items()}
    corrected["final_absolute_error_kg"] = {m: float(A[:, -1].mean()) for m, A in AC.items()}
    released = {str(d): {"mean_0_600_kg": float(np.mean([np.mean(q[:601] - q[np.maximum(T[:601] - d, 0)]) for q in Q])),
                         "mean_0_2000_kg": float(np.mean([np.mean(q - q[np.maximum(T - d, 0)]) for q in Q]))} for d in (10, 30, 60)}
    trip = dv.groupby(["location", "core_state"]).trip_s.agg(lambda x: float(x.max() - x.min()))
    # First second after the opening at which the case-mean LSTM error is below that of the RF (all cases observed to +1,100 s)
    horizon = 1100
    assert horizon <= TMAX - rel.max()
    al_mean = lambda k: np.mean([AE[k][i][rel[i]: rel[i] + horizon + 1] for i in range(len(Q))], axis=0)
    after_opening["first_second_lstm_below_rf"] = {str(s): int(np.flatnonzero(al_mean(("lstm", s)) < al_mean(("random_forest", s)))[0])
                                                   for s in SEEDS}
    # Paired LSTM-minus-RF differences for every training seed
    paired = {}
    for s in SEEDS:
        a_l, a_r = AE[("lstm", s)], AE[("random_forest", s)]
        for name, d in (("trajectory_mae_kg", a_l.mean(1) - a_r.mean(1)), ("final_absolute_error_kg", a_l[:, -1] - a_r[:, -1])):
            bm = d[rng2.integers(0, len(d), (B, len(d)))].mean(1)
            paired[f"{s}|{name}"] = {"mean_diff": float(d.mean()), "ci_low": float(np.quantile(bm, .025)),
                                     "ci_high": float(np.quantile(bm, .975))}

    nz = pd.read_csv(RESULTS / "E2/robustness_case_metrics.csv.gz")
    nz = nz[(nz.output == "raw") & nz.family.isin(["clean", "noise"])].assign(param=lambda x: x.param.astype(float))
    nk = pd.read_csv(RESULTS / "E2b/robustness_case_metrics.csv.gz")
    nk = nk[nk.family.isin(["clean", "noise"]) & (nk.model == "handover_knn")]
    if "output" in nk:
        nk = nk[nk.output == "raw"]
    nk = nk.assign(param=nk.param.astype(float))
    nrows, percase = [], {}
    for (m, p), x in pd.concat([nz, nk]).groupby(["model", "param"]):
        v = x.groupby("case_id").mae_0_600_kg.mean().sort_index()
        assert len(v) == 150
        percase[(m, p)] = v.to_numpy()
        bm = v.to_numpy()[rng.integers(0, 150, (B, 150))].mean(1)
        nrows.append({"model": m, "noise_sd": p, "mae_0_600_kg": v.mean(), "ci_low": np.quantile(bm, .025), "ci_high": np.quantile(bm, .975)})
    noise = pd.DataFrame(nrows)
    noise.to_csv(OUT / "early_error_vs_noise.csv", index=False)
    pair = {}
    for p in sorted({k[1] for k in percase}):
        for m in ("random_forest", "knn"):
            d = percase[(m, p)] - percase[("lstm", p)]
            bm = d[rng.integers(0, 150, (B, 150))].mean(1)
            pair[f"{m}|{p}"] = {"mean_diff": d.mean(), "ci_low": np.quantile(bm, .025), "ci_high": np.quantile(bm, .975)}
    res = {"reconstruction_check_max_abs_diff_kg": float(check), "fit": fit,
           "divergence_kg": {str(t): float(D[t]) for t in (231, 600, 979, 1000, 2000)},
           "after_opening": after_opening, "after_opening_corrected": corrected, "leakage_released_during_delay": released,
           "trip_time_range_within_group_s": {"max": float(trip.max()), "groups_with_spread_over_1s": int((trip > 1).sum())},
           "lstm_minus_rf_by_seed": paired,
           "mean_error_crossover_s": last, "divergence_at_mean_error_crossover_kg": float(D[last]),
           "fitted_crossover_divergence_kg": (fit["lstm"]["floor_kg"] - fit["random_forest"]["floor_kg"]) / (fit["random_forest"]["share"] - fit["lstm"]["share"]),
           "seeds": seeds.to_dict(orient="records"), "early_noise": noise.to_dict(orient="records"), "early_noise_minus_lstm": pair}
    (OUT / "mechanism.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k not in ("seeds", "early_noise")}, indent=1, default=float))
    print(seeds.round(3).to_string())
    print(noise.round(1).to_string())


if __name__ == "__main__":
    main()

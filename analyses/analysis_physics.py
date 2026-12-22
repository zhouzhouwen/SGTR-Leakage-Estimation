#!/usr/bin/env python
"""E6: physical explanation of the model ranking and of the switching delay (no training, saved predictions only).

(a) Pressure difference between the primary side and the ruptured SG, leak rate and valve times after the opening of the
    intact-SG relief valve. The leak-rate fall ends at the first second at which the 11 s mean leak rate is below 10% of the mean
    leak rate in the last minute before the opening.
(b) Effect of the relief delay on the end of this fall, on the leakage and on the signed errors of the models. Slopes are
    within-group least-squares slopes; a group shares rupture location and core state. Intervals come from 2,000 bootstrap
    resamples of the cases within groups.
(c) Trajectory MAE of the two handovers against the switching delay for the three saved training seeds.
The 150 development cases are used. The three final-test cases are not used.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from analysis_mechanism import SEEDS, T, load_all
from core import FEATURES, RESULTS, load_raw

OUT = RESULTS / "E6"
SEED, B = 20261223, 2000
J = {n: i for i, n in enumerate(FEATURES)}
BEFORE, AFTER = 60, 600                    # window around the opening for the time histories, s
HALF, FRACTION = 5, 0.10                   # half-width of the moving mean of the leak rate, s, and limit for the end of the fall
SWITCH = {"random_forest": range(0, 601, 30), "knn": range(-120, 601, 30)}


def stats(v) -> dict:
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}


def moving_mean(q: np.ndarray, half: int = HALF) -> np.ndarray:
    k = np.ones(2 * half + 1)
    return np.apply_along_axis(lambda v: np.convolve(v, k, "same") / np.convolve(np.ones_like(v), k, "same"), 1, q)


class Within:
    """Within-group regression of case values on the relief delay, with bootstrap intervals."""

    def __init__(self, g: np.ndarray, x: np.ndarray):
        self.g, self.x = g, x.astype(float)
        self.groups = [np.flatnonzero(g == k) for k in range(g.max() + 1)]
        rng = np.random.default_rng(SEED)
        self.boot = [np.concatenate([rng.choice(s, len(s)) for s in self.groups]) for _ in range(B)]

    def _fit(self, y: np.ndarray, sel: np.ndarray) -> tuple[float, float]:
        d = pd.DataFrame({"g": self.g[sel], "x": self.x[sel], "y": y[sel]})
        c = d[["x", "y"]] - d.groupby("g")[["x", "y"]].transform("mean")
        b = float((c.x * c.y).sum() / (c.x ** 2).sum())
        return b, float(1 - ((c.y - b * c.x) ** 2).sum() / (c.y ** 2).sum())

    def __call__(self, y) -> dict:
        y = np.asarray(y, float)
        b, r2 = self._fit(y, np.arange(len(y)))
        q = np.quantile([self._fit(y, s)[0] for s in self.boot], [0.025, 0.975])
        return {"per_min": b, "ci_low": float(q[0]), "ci_high": float(q[1]), "r2": r2}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dv, P, Q = load_all()
    raw = load_raw()
    pos = {str(c): i for i, c in enumerate(raw["case_ids"])}
    x = raw["x"][[pos[c] for c in dv.index]]
    n, rel = len(dv), dv.relief_s.to_numpy(int)
    assert n == 150 and np.allclose(raw["Q"][[pos[c] for c in dv.index]], Q, atol=0.5)
    case = np.arange(n)
    q = np.diff(Q, axis=1, prepend=0.0)
    dp = (x[..., J["P-RCS(b)"]] - x[..., J["P-sg(a)"]]) / 1e6
    hot, prv = x[..., J["t-hot(b)"]], x[..., J["PRV open"]] >= 0.5

    # (a) time histories relative to the opening, valve times and end of the leak-rate fall
    lag = np.arange(-BEFORE, AFTER + 1)
    at = lambda v: np.stack([v[i, rel[i] + lag] for i in range(n)])
    A = {"dp": at(dp), "q": at(moving_mean(q)), "hot": at(hot)}
    open_ = [np.flatnonzero(prv[i, rel[i]:]) for i in range(n)]
    assert all(len(o) and np.all(np.diff(o) == 1) for o in open_) and not any(prv[i, :rel[i]].any() for i in range(n))
    prv_on, prv_off = np.array([o[0] for o in open_]), np.array([o[-1] + 1 for o in open_])
    q0 = np.array([q[i, rel[i] - 60: rel[i]].mean() for i in range(n)])
    fall = np.array([np.flatnonzero(moving_mean(q[i:i + 1])[0, rel[i]:] < FRACTION * q0[i])[0] for i in range(n)])
    k0, k240 = BEFORE, BEFORE + 240
    res = {"leak_rate_before_opening_kg_s": stats(q0),
           "pressurizer_relief_opening_s": stats(prv_on), "pressurizer_relief_closing_s": stats(prv_off),
           "pressure_difference_at_closing_mpa": stats(dp[case, rel + prv_off]),
           "end_of_fall_s": stats(fall), "share_fall_ended_by_240_s": float((fall <= 240).mean()),
           "at_opening": {k: stats(v[:, k0]) for k, v in A.items()}, "after_240_s": {k: stats(v[:, k240]) for k, v in A.items()},
           "after_600_s": {k: stats(v[:, -1]) for k, v in A.items()},
           "released_share_at_240_s": stats(Q[case, rel + 240] / Q[:, -1])}

    # (b) effect of the relief delay, by within-group regression
    g = dv.groupby(["location", "core_state"]).ngroup().to_numpy()
    reg = Within(g, dv.relief_delay_min.to_numpy())
    AE = {k: np.abs(v - Q) for k, v in P.items()}
    late = {k: np.array([(P[k][i] - Q[i])[rel[i] + 240:].mean() for i in range(n)]) for k in P}
    res["per_minute_of_relief_delay"] = {
        "end_of_fall_after_rupture_s": reg(rel + fall), "pressurizer_relief_opening_after_opening_s": reg(prv_on),
        "hot_leg_temperature_at_opening_c": reg(hot[case, rel]),
        "leakage_at_end_of_fall_kg": reg(Q[case, rel + fall]), "leakage_after_fall_kg": reg(Q[:, -1] - Q[case, rel + fall]), "final_leakage_kg": reg(Q[:, -1])}
    res["late_signed_error_per_minute_kg"] = {f"{m}|{s}": reg(v) for (m, s), v in late.items()}
    rng = np.random.default_rng([SEED, 1])
    rows = []
    for m in ("lstm", "random_forest", "knn", "tcn"):
        for lv in range(6, 11):
            v = late[(m, 42)][dv.relief_delay_min.to_numpy() == lv]
            assert len(v) == 30
            bm = v[rng.integers(0, 30, (B, 30))].mean(1)
            rows.append({"model": m, "relief_delay_min": lv, "signed_error_kg": v.mean(), "ci_low": np.quantile(bm, .025), "ci_high": np.quantile(bm, .975)})
    pd.DataFrame(rows).to_csv(OUT / "late_signed_error_by_delay.csv", index=False)
    res["mean_absolute_error_after_opening_kg"] = {
        m: {str(t): float(np.mean([AE[(m, 42)][i, rel[i] + t: rel[i] + t + 60].mean() for i in range(n)])) for t in (0, 240, 600)}
        for m in ("lstm", "random_forest", "knn", "tcn")}       # means over one sampling period of 60 s

    # (c) trajectory MAE against the switching delay
    rows = []
    for early, grid in SWITCH.items():
        for s in SEEDS:
            pe, pl = P[(early, s if early != "knn" else 42)], P[("lstm", s)]
            for d in grid:
                rows.append({"early_model": early, "seed": s, "switching_delay_s": d,
                             "trajectory_mae_kg": np.abs(np.where(T[None] < rel[:, None] + d, pe, pl) - Q).mean()})
    sw = pd.DataFrame(rows)
    sw.to_csv(OUT / "switching_delay.csv", index=False)
    res["best_switching_delay_s"] = {f"{m}|{s}": int(v.loc[v.trajectory_mae_kg.idxmin()].switching_delay_s) for (m, s), v in sw.groupby(["early_model", "seed"])}
    res["switching_mae_kg"] = {f"{r.early_model}|{r.seed}|{r.switching_delay_s}": float(r.trajectory_mae_kg) for r in sw.itertuples() if r.switching_delay_s in (0, 60, 240, 600)}
    res["mae_as_seconds_of_leakage"] = {m: float(AE[(m, 42)].mean() / q0.mean()) for m in ("lstm", "random_forest")}
    res["mae_as_seconds_of_leakage"]["handover"] = res["switching_mae_kg"]["random_forest|42|240"] / float(q0.mean())

    np.savez_compressed(RESULTS / "figure_data" / "physics.npz", lag=lag, fall=fall, prv_on=prv_on, prv_off=prv_off, relief_delay_min=dv.relief_delay_min.to_numpy(),
                        **{f"{k}_{w}": f(v, axis=0) for k, v in A.items() for w, f in (("mean", np.mean), ("min", np.min), ("max", np.max))})
    (OUT / "physics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

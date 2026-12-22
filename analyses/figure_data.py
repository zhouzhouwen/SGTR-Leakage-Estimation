#!/usr/bin/env python
"""Source data of the figures: compact copies of the saved predictions (no training, no new inference).

outputs/analyses/figure_data/oof.npz       raw development out-of-fold trajectories (seed 42), simulated leakage, case design, events
outputs/analyses/figure_data/test.npz      saved cumulative-maximum-corrected predictions of Test cases 1-3
outputs/analyses/figure_data/extrap.npz    refit predictions of the relief-delay tests, averaged over the available training seeds
outputs/analyses/figure_data/envelope.npz  corrected LSTM errors with the cross-fitted static, event-conditioned and online envelopes
outputs/analyses/figure_data/signals.npz   trajectory mean of every SPDS signal in the 150 development cases (python figure_data.py --signals)
outputs/analyses/figure_data/schematic.npz leak rate, scaled signals and event times of one development case for Figs. 1 and 3 (--schematic)
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import analysis_envelope as env
from analysis_mechanism import MODELS, load_all
from core import FEATURES, FINAL_EVALUATION, RESULTS, load_raw

OUT = RESULTS / "figure_data"
TEST = ["grape-sgtr-i_025075_b", "grape-sgtr-t_035075_e", "grape-sgtr-o_045065_e"]     # Test cases 1, 2, 3 (Table 2)


def signals() -> None:
    """Case means of the raw signals for the association panels (development cases only)."""
    OUT.mkdir(parents=True, exist_ok=True)
    ct = pd.read_csv(RESULTS / "G0/case_table.csv")
    dv = ct[ct.split == "dev"]
    raw = load_raw()
    pos = {str(c): i for i, c in enumerate(raw["case_ids"])}
    sel = [pos[c] for c in dv.case_id]
    np.savez_compressed(OUT / "signals.npz", cases=np.array(dv.case_id, dtype=str), names=np.array(FEATURES, dtype=str),
                        case_mean=raw["x"][sel].mean(axis=1), final_leakage_kg=raw["Q"][sel, -1],
                        relief_delay_min=dv.relief_delay_min.to_numpy(float))


EXAMPLE = "grape-sgtr-i_0308_b"      # inlet rupture, beginning of cycle, delays of 3 and 8 min: the case of Fig. 2c


def schematic() -> None:
    """Leak rate, scaled signals and event times of the example development case."""
    OUT.mkdir(parents=True, exist_ok=True)
    ct = pd.read_csv(RESULTS / "G0/case_table.csv").set_index("case_id")
    raw = load_raw()
    pos = {str(c): i for i, c in enumerate(raw["case_ids"])}
    dev = [pos[c] for c in ct.index[ct.split == "dev"]]
    assert ct.loc[EXAMPLE, "split"] == "dev" and len(dev) == 150
    x, q = raw["x"][pos[EXAMPLE]], raw["Q"][pos[EXAMPLE]]
    lo, hi = raw["x"][dev].min(axis=(0, 1)), raw["x"][dev].max(axis=(0, 1))
    span = np.where(hi - lo < 1e-12, 1.0, hi - lo)
    on = lambda name, level: np.flatnonzero(x[:, FEATURES.index(name)] >= level)
    relief = x[:, FEATURES.index("b-MSRV")]
    ev = {"trip": [on("reactor trip", 0.5)[0]] * 2, "si": [on("a-SI", 1e-6)[0], on("a-SI", 1e-6)[-1]],
          "isolation": [int(ct.loc[EXAMPLE, "isolation_s"])] * 2, "relief": [int(ct.loc[EXAMPLE, "relief_s"])] * 2,
          "throttle": [np.flatnonzero((np.arange(2001) > ct.loc[EXAMPLE, "relief_s"]) & (relief < 0.9))[0]] * 2,
          "prv": [on("PRV open", 0.5)[0], on("PRV open", 0.5)[-1]], "msrv_a": [on("a-MSRV", 1e-6)[0], on("a-MSRV", 1e-6)[-1]]}
    np.savez_compressed(OUT / "schematic.npz", case=np.array(EXAMPLE), names=np.array(FEATURES, dtype=str), scaled=((x - lo) / span).astype(np.float32),
                        Q=q, rate=np.diff(q, prepend=q[0]), **{f"event_{k}": np.array(v, dtype=float) for k, v in ev.items()})
    print("schematic", {k: [int(a) for a in v] for k, v in ev.items()})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if "--signals" in sys.argv:
        return signals()
    if "--schematic" in sys.argv:
        return schematic()
    signals()
    schematic()
    dv, P, Q = load_all()
    design = {k: dv[k].to_numpy() for k in ("isolation_delay_min", "relief_delay_min", "trip_s", "isolation_s", "relief_s", "outer_fold")}
    design = {k: v.astype(float) for k, v in design.items()}
    design.update(location=dv.location.to_numpy(dtype=str), core_state=dv.core_state.to_numpy(dtype=str), cases=np.array(dv.index, dtype=str))
    np.savez_compressed(OUT / "oof.npz", Q=Q.astype(np.float32), **{f"P_{m}": P[(m, 42)].astype(np.float32) for m in MODELS}, **design)

    ct = pd.read_csv(RESULTS / "G0/case_table.csv").set_index("case_id")
    t = env.load(FINAL_EVALUATION / "reports/final_test_physical_trajectory_predictions.csv")
    np.savez_compressed(OUT / "test.npz", cases=np.array(TEST), Q=np.stack([t["lstm"][c][1] for c in TEST]).astype(np.float32),
                        **{f"P_{m}": np.stack([t[m][c][0] for c in TEST]).astype(np.float32) for m in MODELS},
                        events=ct.loc[TEST, ["trip_s", "isolation_s", "relief_s"]].to_numpy(float))

    arr, have = {}, []
    for split in ("X1", "X2", "H2", "L2"):
        for m in MODELS:
            files = sorted((RESULTS / "E3/predictions").glob(f"{split}_{m}_seed*.csv.gz"))
            if not files:
                continue
            piv = [pd.read_csv(f).pivot(index="case_id", columns="time_s", values="prediction_raw_kg").sort_index() for f in files]
            arr[f"{split}_{m}"] = np.mean([p.to_numpy() for p in piv], axis=0).astype(np.float32)
            arr[f"{split}_cases"] = np.array(piv[0].index, dtype=str)
            have.append(f"{split}_{m}:{len(files)}")
    np.savez_compressed(OUT / "extrap.npz", **arr)

    ev = {c: {"trip_s": int(r.trip_s), "isolation_s": int(r.isolation_s), "relief_s": int(r.relief_s)} for c, r in ct.iterrows()}
    dev = env.load(FINAL_EVALUATION / "reports/oof_cummax_physical_trajectory_predictions.csv.gz")
    cases = sorted(dev["lstm"])
    folds = ct.loc[cases, "outer_fold"].astype(int).to_numpy()
    K = np.stack([env.keys_for(ev[c]) for c in cases])
    err = np.stack([dev["lstm"][c][0] - dev["lstm"][c][1] for c in cases])
    S, Ev = np.zeros_like(err), np.zeros_like(err)
    for f in range(5):
        tr, te = folds != f, folds == f
        S[te], Ev[te], _ = env.apply(*env.fit(np.abs(err[tr]), K[tr]), K[te])
    on = np.load(env.OUT / "online_radius.npz")
    assert list(on["cases"]) == cases
    np.savez_compressed(OUT / "envelope.npz", cases=np.array(cases), error=err.astype(np.float32), static=S.astype(np.float32),
                        event=Ev.astype(np.float32), online60=on["lstm|0.001|60"], online300=on["lstm|0.001|300"],
                        isolation_s=ct.loc[cases, "isolation_s"].to_numpy(float), relief_s=ct.loc[cases, "relief_s"].to_numpy(float),
                        trip_s=ct.loc[cases, "trip_s"].to_numpy(float))
    print("extrapolation files:", have)
    for f in sorted(OUT.glob("*.npz")):
        print(f.name, round(f.stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()

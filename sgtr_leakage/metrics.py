"""Reconstruction of the 1 s trajectories and case-level error metrics."""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from .data import CaseMetadata, PreparedArrays, Scalers


def reconstruct_case_trajectories(
    prediction_scaled: np.ndarray,
    arrays: PreparedArrays,
    scalers: Scalers,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    prediction = scalers.inverse_y(prediction_scaled)
    truth = scalers.inverse_y(arrays.y)
    result: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for case_id in sorted(set(arrays.case_ids.tolist())):
        rows = np.flatnonzero(arrays.case_ids == case_id)
        time = arrays.time_s[rows][arrays.mask[rows]]
        pred = prediction[rows, :, 0][arrays.mask[rows]]
        observed = truth[rows, :, 0][arrays.mask[rows]]
        order = np.argsort(time)
        time, pred, observed = time[order], pred[order], observed[order]
        if len(time) != 2001 or not np.array_equal(time, np.arange(2001)):
            raise ValueError(f"Physical-time reconstruction failed for {case_id}")
        result[case_id] = (time, pred, observed)
    return result


def _window_mae(
    time: np.ndarray,
    prediction: np.ndarray,
    truth: np.ndarray,
    start: int,
    stop: int,
) -> float:
    selected = (time >= start) & (time <= stop)
    if not selected.any():
        return float("nan")
    return float(np.mean(np.abs(prediction[selected] - truth[selected])))


def case_metrics(
    trajectories: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    metadata: Mapping[str, CaseMetadata],
    model_name: str,
    outer_fold: int | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for case_id, (time, prediction, truth) in trajectories.items():
        error = prediction - truth
        meta = metadata[case_id]
        final_truth = float(truth[-1])
        rows.append(
            {
                "model": model_name,
                "outer_fold": outer_fold,
                "seed": seed,
                "case_id": case_id,
                "location": meta.location,
                "isolation_delay_min": meta.isolation_delay_min,
                "relief_delay_min": meta.relief_delay_min,
                "core_state": meta.core_state,
                "trajectory_mae_kg": float(np.mean(np.abs(error))),
                "trajectory_rmse_kg": float(np.sqrt(np.mean(error**2))),
                "trajectory_r2": float(r2_score(truth, prediction)),
                "final_absolute_error_kg": float(abs(error[-1])),
                "final_relative_error_percent": float(
                    100.0 * abs(error[-1]) / max(abs(final_truth), 1e-12)
                ),
                "early_0_600_mae_kg": _window_mae(time, prediction, truth, 0, 600),
                "post_isolation_0_120_mae_kg": _window_mae(
                    time,
                    prediction,
                    truth,
                    meta.isolation_time_s,
                    meta.isolation_time_s + 120,
                ),
                "post_relief_0_120_mae_kg": _window_mae(
                    time,
                    prediction,
                    truth,
                    meta.relief_time_s,
                    meta.relief_time_s + 120,
                ),
                "maximum_underestimation_kg": float(max(0.0, -error.min())),
                "maximum_overestimation_kg": float(max(0.0, error.max())),
                "final_signed_error_kg": float(error[-1]),
                "final_truth_kg": final_truth,
                "final_prediction_kg": float(prediction[-1]),
            }
        )
    return pd.DataFrame(rows)


def selection_score(
    prediction_scaled: np.ndarray,
    arrays: PreparedArrays,
    scalers: Scalers,
    metadata: Mapping[str, CaseMetadata],
) -> tuple[float, float]:
    trajectories = reconstruct_case_trajectories(prediction_scaled, arrays, scalers)
    metrics = case_metrics(trajectories, metadata, "selection")
    return (
        float(metrics["trajectory_mae_kg"].mean()),
        float(metrics["final_absolute_error_kg"].mean()),
    )


def bootstrap_summary(
    case_frame: pd.DataFrame,
    *,
    repetitions: int,
    seed: int,
) -> pd.DataFrame:
    metric_columns = [
        "trajectory_mae_kg",
        "trajectory_rmse_kg",
        "trajectory_r2",
        "final_absolute_error_kg",
        "final_relative_error_percent",
        "early_0_600_mae_kg",
        "post_isolation_0_120_mae_kg",
        "post_relief_0_120_mae_kg",
        "maximum_underestimation_kg",
        "maximum_overestimation_kg",
    ]
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for model_name, part in case_frame.groupby("model", sort=False):
        for metric in metric_columns:
            values = part[metric].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            bootstrap = np.empty(repetitions, dtype=float)
            for repeat in range(repetitions):
                bootstrap[repeat] = rng.choice(values, size=len(values), replace=True).mean()
            rows.append(
                {
                    "model": model_name,
                    "metric": metric,
                    "mean": float(values.mean()),
                    "standard_deviation": float(values.std(ddof=1)),
                    "ci95_lower": float(np.quantile(bootstrap, 0.025)),
                    "ci95_upper": float(np.quantile(bootstrap, 0.975)),
                    "n_physical_cases": len(values),
                    "bootstrap_repetitions": repetitions,
                }
            )
    return pd.DataFrame(rows)


def oof_error_envelope(
    prediction_frame: pd.DataFrame, quantile: float = 0.9
) -> pd.DataFrame:
    frame = prediction_frame.copy()
    frame["absolute_error_kg"] = (
        frame["prediction_kg"] - frame["truth_kg"]
    ).abs()
    return (
        frame.groupby(["model", "time_position"], as_index=False)
        .agg(
            q90_absolute_error_kg=("absolute_error_kg", lambda x: np.quantile(x, quantile)),
            mean_absolute_error_kg=("absolute_error_kg", "mean"),
            n_physical_time_points=("absolute_error_kg", "size"),
        )
        .assign(
            quantile=quantile,
            terminology="empirical out-of-fold absolute-error envelope",
        )
    )


def trajectory_prediction_frame(
    trajectories: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    model_name: str,
    outer_fold: int,
) -> pd.DataFrame:
    rows = []
    for case_id, (time, prediction, truth) in trajectories.items():
        phase_position = time // 60
        for t, position, pred, observed in zip(time, phase_position, prediction, truth):
            rows.append(
                {
                    "model": model_name,
                    "outer_fold": outer_fold,
                    "case_id": case_id,
                    "time_s": int(t),
                    "time_position": int(min(position, 33)),
                    "prediction_kg": float(pred),
                    "truth_kg": float(observed),
                    "signed_error_kg": float(pred - observed),
                }
            )
    return pd.DataFrame(rows)

"""Out-of-fold metrics, paired bootstrap comparison and seed stability."""
from __future__ import annotations

import json
import platform
from importlib.metadata import version
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .config import atomic_json
from .engine import collect_cv_artifacts
from .metrics import bootstrap_summary
from .paths import CROSS_VALIDATION


def selected_configuration_table(
    artifacts_root: Path, models: Sequence[str]
) -> pd.DataFrame:
    rows = []
    for fold in range(5):
        for model_name in models:
            run = json.loads(
                (
                    artifacts_root / "cv" / f"fold_{fold}" / model_name / "run.json"
                ).read_text(encoding="utf-8")
            )
            selected = run["selected"]
            candidate = selected.get("candidate")
            rows.append(
                {
                    "model": model_name,
                    "outer_fold": fold,
                    "selected_configuration": json.dumps(
                        candidate, sort_keys=True, ensure_ascii=False
                    ),
                    "selected_epoch": selected.get("best_epoch", ""),
                    "inner_trajectory_mae_kg": selected.get(
                        "best_validation_trajectory_mae_kg",
                        selected.get("validation_case_macro_trajectory_mae_kg"),
                    ),
                    "inner_final_abs_error_kg": selected.get(
                        "best_validation_final_abs_error_kg",
                        selected.get("validation_case_macro_final_abs_error_kg"),
                    ),
                    "fitted_parameters": run["fitted_parameter_count"],
                    "total_tree_nodes": run.get("total_tree_nodes", ""),
                    "single_case_inference_ms": run[
                        "single_physical_case_inference_time_ms"
                    ],
                    "fold_total_training_and_selection_time_s": run["elapsed_time_s"],
                }
            )
    return pd.DataFrame(rows)


def evaluate_cross_validation(
    *,
    config: Mapping[str, Any],
    models: Sequence[str],
) -> dict[str, pd.DataFrame]:
    """Collect the out-of-fold predictions and write metrics, bootstrap intervals and selected configurations."""
    artifacts_root = CROSS_VALIDATION / "artifacts"
    reports_root = CROSS_VALIDATION / "reports"
    reports_root.mkdir(parents=True, exist_ok=True)
    case_frame, prediction_frame, stability = collect_cv_artifacts(
        artifacts_root, models, n_folds=5
    )
    if case_frame.groupby("model")["case_id"].nunique().to_dict() != {
        model: 150 for model in models
    }:
        raise ValueError("OOF coverage is not exactly 150 physical cases per model")
    if case_frame.groupby(["model", "case_id"]).size().max() != 1:
        raise ValueError("A physical case appears more than once in primary OOF metrics")
    summary = bootstrap_summary(
        case_frame,
        repetitions=int(config["evaluation"]["bootstrap_repetitions"]),
        seed=int(config["evaluation"]["bootstrap_seed"]),
    )
    paired_rows = []
    paired_rng = np.random.default_rng(
        int(config["evaluation"]["bootstrap_seed"]) + 17
    )
    for metric in (
        "trajectory_mae_kg",
        "trajectory_rmse_kg",
        "final_absolute_error_kg",
    ):
        paired = case_frame.pivot(
            index="case_id", columns="model", values=metric
        )[["lstm", "random_forest"]].dropna()
        differences = (
            paired["lstm"].to_numpy() - paired["random_forest"].to_numpy()
        )
        bootstrap_means = np.empty(
            int(config["evaluation"]["bootstrap_repetitions"]), dtype=float
        )
        for index in range(len(bootstrap_means)):
            bootstrap_means[index] = float(
                paired_rng.choice(differences, size=len(differences), replace=True).mean()
            )
        p_value = min(
            1.0,
            2.0
            * min(
                float(np.mean(bootstrap_means <= 0.0)),
                float(np.mean(bootstrap_means >= 0.0)),
            ),
        )
        paired_rows.append(
            {
                "comparison": "lstm_minus_random_forest",
                "metric": metric,
                "mean_paired_difference_kg": float(differences.mean()),
                "ci95_lower_kg": float(np.quantile(bootstrap_means, 0.025)),
                "ci95_upper_kg": float(np.quantile(bootstrap_means, 0.975)),
                "two_sided_bootstrap_p": p_value,
                "n_paired_cases": int(len(differences)),
                "bootstrap_repetitions": int(len(bootstrap_means)),
            }
        )
    paired_comparison = pd.DataFrame(paired_rows)
    selected = selected_configuration_table(artifacts_root, models)
    case_frame.to_csv(reports_root / "oof_case_metrics.csv", index=False)
    prediction_frame.to_csv(
        reports_root / "oof_physical_trajectory_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    summary.to_csv(reports_root / "oof_metric_summary.csv", index=False)
    paired_comparison.to_csv(
        reports_root / "lstm_vs_random_forest_paired_bootstrap.csv", index=False
    )
    selected.to_csv(reports_root / "selected_configurations.csv", index=False)
    if "random_forest" in models:
        random_forest_score_frames = []
        for fold in range(5):
            frame = pd.read_csv(
                artifacts_root
                / "cv"
                / f"fold_{fold}"
                / "random_forest"
                / "selection"
                / "selection_scores.csv"
            )
            frame.insert(0, "outer_fold", fold)
            random_forest_score_frames.append(frame)
        pd.concat(random_forest_score_frames, ignore_index=True).to_csv(
            reports_root / "random_forest_candidate_scores.csv", index=False
        )
        selected[selected["model"] == "random_forest"].to_csv(
            reports_root / "random_forest_selected_fold_configurations.csv",
            index=False,
        )
    atomic_json(
        reports_root / "software_environment.json",
        {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {
                name: version(name)
                for name in (
                    "numpy",
                    "pandas",
                    "scipy",
                    "scikit-learn",
                    "torch",
                    "matplotlib",
                    "joblib",
                )
            },
        },
    )
    if not stability.empty:
        stability.to_csv(
            reports_root / "stochastic_seed_stability_case_metrics.csv", index=False
        )
        seed_summary = (
            stability.groupby(["model", "seed"], as_index=False)
            .agg(
                trajectory_mae_kg=("trajectory_mae_kg", "mean"),
                final_absolute_error_kg=("final_absolute_error_kg", "mean"),
            )
        )
        seed_summary.to_csv(
            reports_root / "stochastic_seed_stability_summary.csv", index=False
        )
        seed_summary[seed_summary["model"] == "random_forest"].to_csv(
            reports_root / "random_forest_seed_stability_summary.csv", index=False
        )
        deep_stability = stability[stability["model"].isin(["lstm", "tcn"])]
        deep_stability.to_csv(
            reports_root / "deep_seed_stability_case_metrics.csv", index=False
        )
        seed_summary[seed_summary["model"].isin(["lstm", "tcn"])].to_csv(
            reports_root / "deep_seed_stability_summary.csv", index=False
        )
    else:
        seed_summary = pd.DataFrame()
    return {
        "case_metrics": case_frame,
        "predictions": prediction_frame,
        "summary": summary,
        "paired_comparison": paired_comparison,
        "selected": selected,
        "seed_summary": seed_summary,
    }

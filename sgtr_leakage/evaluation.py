"""Error envelope, monotonicity, one-time final test, permutation importance and simulator-only signal associations."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd

from .config import atomic_json
from .data import DatasetBundle, PreparedArrays, Scalers, fit_scalers, prepare_arrays
from .engine import (
    DEEP_MODELS,
    MODEL_NAMES,
    choose_device,
    load_deep_checkpoint,
    predict_deep,
    train_deep_once,
)
from .knn import fit_prefix_knn, predict_prefix_knn
from .metrics import (
    case_metrics,
    oof_error_envelope,
    reconstruct_case_trajectories,
    trajectory_prediction_frame,
)
from .paths import CROSS_VALIDATION, FINAL_EVALUATION
from .random_forest import (
    fit_prefix_random_forest,
    load_random_forest_config,
    predict_prefix_random_forest,
)


FINAL_UNLOCK_PHRASE = "I_UNDERSTAND_FINAL_TEST_IS_ONE_TIME"


def cumulative_max_trajectories(
    trajectories: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]]
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    return {
        case_id: (
            time,
            np.maximum.accumulate(np.maximum(prediction, 0.0)),
            truth,
        )
        for case_id, (time, prediction, truth) in trajectories.items()
    }


def run_oof_uncertainty_and_monotonicity(
    config: Mapping[str, Any]
) -> dict[str, pd.DataFrame]:
    """Cumulative-maximum correction, monotonicity audit and position-wise 90th-percentile error envelope."""
    reports = FINAL_EVALUATION / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(
        CROSS_VALIDATION / "reports" / "oof_physical_trajectory_predictions.csv.gz"
    )
    observed_models = tuple(raw["model"].drop_duplicates())
    if set(observed_models) != set(MODEL_NAMES):
        raise ValueError(
            "The final evaluation requires exactly the four models; "
            f"observed={sorted(observed_models)}, expected={sorted(MODEL_NAMES)}"
        )
    processed_parts = []
    audit_rows = []
    for (model_name, case_id), part in raw.groupby(["model", "case_id"], sort=False):
        part = part.sort_values("time_s").copy()
        raw_prediction = part["prediction_kg"].to_numpy()
        truth = part["truth_kg"].to_numpy()
        differences = np.diff(raw_prediction)
        processed_prediction = np.maximum.accumulate(np.maximum(raw_prediction, 0.0))
        part["raw_prediction_kg"] = raw_prediction
        part["prediction_kg"] = processed_prediction
        part["signed_error_kg"] = processed_prediction - truth
        processed_parts.append(part)
        audit_rows.append(
            {
                "model": model_name,
                "case_id": case_id,
                "raw_monotonicity_violation_count": int(np.count_nonzero(differences < -1e-9)),
                "raw_maximum_single_step_drop_kg": float(
                    max(0.0, -differences.min()) if differences.size else 0.0
                ),
                "raw_trajectory_mae_kg": float(np.mean(np.abs(raw_prediction - truth))),
                "cummax_trajectory_mae_kg": float(
                    np.mean(np.abs(processed_prediction - truth))
                ),
                "cummax_minus_raw_mae_kg": float(
                    np.mean(np.abs(processed_prediction - truth))
                    - np.mean(np.abs(raw_prediction - truth))
                ),
            }
        )
    processed = pd.concat(processed_parts, ignore_index=True)
    audit = pd.DataFrame(audit_rows)
    envelope = oof_error_envelope(
        processed, float(config["evaluation"]["oof_envelope_quantile"])
    )
    width = (
        envelope.groupby("model", as_index=False)
        .agg(mean_q90_absolute_error_kg=("q90_absolute_error_kg", "mean"))
    )
    width["mean_symmetric_envelope_width_kg"] = (
        2.0 * width["mean_q90_absolute_error_kg"]
    )
    monotonicity_summary = (
        audit.groupby("model", as_index=False)
        .agg(
            cases_with_raw_decline=(
                "raw_monotonicity_violation_count",
                lambda values: int(np.count_nonzero(np.asarray(values) > 0)),
            ),
            total_raw_declines=("raw_monotonicity_violation_count", "sum"),
            maximum_raw_drop_kg=("raw_maximum_single_step_drop_kg", "max"),
            mean_cummax_minus_raw_mae_kg=("cummax_minus_raw_mae_kg", "mean"),
        )
    )
    processed.to_csv(
        reports / "oof_cummax_physical_trajectory_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    audit.to_csv(reports / "oof_raw_monotonicity_case_audit.csv", index=False)
    monotonicity_summary.to_csv(
        reports / "oof_raw_monotonicity_summary.csv", index=False
    )
    envelope.to_csv(
        reports / "oof_cummax_empirical_absolute_error_envelope.csv", index=False
    )
    width.to_csv(reports / "oof_empirical_envelope_width.csv", index=False)
    return {
        "processed_predictions": processed,
        "monotonicity": monotonicity_summary,
        "envelope": envelope,
        "width": width,
    }


def freeze_global_configurations(
    config: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """Configuration with the lowest mean inner-validation error over the five folds, for the final refits."""
    cv_root = CROSS_VALIDATION / "artifacts" / "cv"
    random_forest_config = load_random_forest_config()
    frozen: dict[str, dict[str, Any]] = {}
    for model_name in MODEL_NAMES:
        score_frames = []
        if model_name in DEEP_MODELS:
            for fold in range(5):
                frame = pd.read_csv(
                    cv_root
                    / f"fold_{fold}"
                    / model_name
                    / "selection"
                    / "selection_scores.csv"
                )
                frame["outer_fold"] = fold
                score_frames.append(frame)
            scores = pd.concat(score_frames, ignore_index=True)
            aggregate = (
                scores.groupby("candidate_index", as_index=False)
                .agg(
                    mean_inner_trajectory_mae_kg=(
                        "best_validation_trajectory_mae_kg",
                        "mean",
                    ),
                    mean_inner_final_abs_error_kg=(
                        "best_validation_final_abs_error_kg",
                        "mean",
                    ),
                )
                .sort_values(
                    [
                        "mean_inner_trajectory_mae_kg",
                        "mean_inner_final_abs_error_kg",
                        "candidate_index",
                    ]
                )
            )
            candidate_index = int(aggregate.iloc[0]["candidate_index"])
            candidate = dict(config["models"][model_name]["candidates"][candidate_index])
            epochs = []
            for fold in range(5):
                result = json.loads(
                    (
                        cv_root
                        / f"fold_{fold}"
                        / model_name
                        / "selection"
                        / f"candidate_{candidate_index:02d}"
                        / "result.json"
                    ).read_text(encoding="utf-8")
                )
                epochs.append(int(result["best_epoch"]))
            frozen[model_name] = {
                "candidate_index": candidate_index,
                "candidate": candidate,
                "final_epoch": max(1, int(round(float(np.median(epochs))))),
                "fold_candidate_best_epochs": epochs,
                "selection_rule": (
                    "lowest five-fold mean inner-validation case-macro trajectory "
                    "MAE; final absolute error then index as ties"
                ),
            }
        elif model_name == "knn":
            for fold in range(5):
                frame = pd.read_csv(
                    cv_root
                    / f"fold_{fold}"
                    / model_name
                    / "selection"
                    / "selection_scores.csv"
                )
                score_frames.append(frame)
            scores = pd.concat(score_frames, ignore_index=True)
            aggregate = (
                scores.groupby("candidate_index", as_index=False)
                .agg(
                    mean_inner_trajectory_mae_kg=(
                        "validation_case_macro_trajectory_mae_kg",
                        "mean",
                    ),
                    mean_inner_final_abs_error_kg=(
                        "validation_case_macro_final_abs_error_kg",
                        "mean",
                    ),
                )
                .sort_values(
                    [
                        "mean_inner_trajectory_mae_kg",
                        "mean_inner_final_abs_error_kg",
                        "candidate_index",
                    ]
                )
            )
            candidate_index = int(aggregate.iloc[0]["candidate_index"])
            frozen[model_name] = {
                "candidate_index": candidate_index,
                "candidate": dict(config["models"]["knn"]["candidates"][candidate_index]),
                "selection_rule": "lowest five-fold mean inner-validation metrics",
            }
        else:
            for fold in range(5):
                frame = pd.read_csv(
                    cv_root
                    / f"fold_{fold}"
                    / model_name
                    / "selection"
                    / "selection_scores.csv"
                )
                score_frames.append(frame)
            scores = pd.concat(score_frames, ignore_index=True)
            aggregate = (
                scores.groupby("candidate_index", as_index=False)
                .agg(
                    mean_inner_trajectory_mae_kg=(
                        "validation_case_macro_trajectory_mae_kg",
                        "mean",
                    ),
                    mean_inner_final_abs_error_kg=(
                        "validation_case_macro_final_abs_error_kg",
                        "mean",
                    ),
                )
                .sort_values(
                    [
                        "mean_inner_trajectory_mae_kg",
                        "mean_inner_final_abs_error_kg",
                        "candidate_index",
                    ]
                )
            )
            candidate_index = int(aggregate.iloc[0]["candidate_index"])
            frozen[model_name] = {
                "candidate_index": candidate_index,
                "candidate": dict(
                    random_forest_config["candidates"][candidate_index]
                ),
                "stability_seeds": list(
                    random_forest_config["stability_seeds"]
                ),
                "random_forest_config_digest": random_forest_config[
                    "_digest"
                ],
                "selection_rule": "lowest five-fold mean inner-validation metrics",
            }
    return frozen


def run_final_test_once(
    *,
    bundle: DatasetBundle,
    config: Mapping[str, Any],
    frozen: Mapping[str, Mapping[str, Any]],
) -> dict[str, pd.DataFrame]:
    if len(bundle.metadata) != 153:
        raise ValueError("Final evaluation requires exactly 150 + 3 loaded cases")
    final_cases = list(config["project"]["final_test_cases"])
    if any(bundle.metadata[case].split != "prespecified_offgrid_final_test" for case in final_cases):
        raise ValueError("Final-case identity check failed")
    artifacts = FINAL_EVALUATION / "artifacts" / "final"
    reports = FINAL_EVALUATION / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    marker = artifacts / "FINAL_TEST_EXECUTED.json"
    if marker.exists():
        raise RuntimeError(
            f"Final test marker already exists: {marker}. Refusing a second execution."
        )
    development_cases = sorted(
        case_id
        for case_id, meta in bundle.metadata.items()
        if meta.split == "development_grid"
    )
    scalers = fit_scalers(bundle, development_cases)
    development = prepare_arrays(bundle, development_cases, scalers)
    final = prepare_arrays(bundle, final_cases, scalers)
    device = choose_device()
    primary_predictions: dict[str, np.ndarray] = {}
    stability_frames = []
    random_forest_config = load_random_forest_config()

    for model_name in MODEL_NAMES:
        model_root = artifacts / model_name
        model_root.mkdir(parents=True, exist_ok=True)
        if model_name in DEEP_MODELS:
            selected = frozen[model_name]
            for seed in config["training"]["stability_seeds"]:
                result = train_deep_once(
                    model_name=model_name,
                    candidate=selected["candidate"],
                    train=development,
                    validation=None,
                    validation_scalers=scalers,
                    metadata=bundle.metadata,
                    config=config,
                    output_dir=model_root / f"seed_{seed}",
                    device=device,
                    seed=int(seed),
                    epoch_limit=int(selected["final_epoch"]),
                    early_stopping=False,
                )
                model = load_deep_checkpoint(
                    Path(result["checkpoint"]), config, device
                )
                prediction = predict_deep(
                    model,
                    final,
                    device,
                    int(config["training"]["batch_size"]),
                )
                trajectories = cumulative_max_trajectories(
                    reconstruct_case_trajectories(prediction, final, scalers)
                )
                metrics = case_metrics(
                    trajectories, bundle.metadata, model_name, seed=int(seed)
                )
                stability_frames.append(metrics)
                if int(seed) == int(config["training"]["selection_seed"]):
                    primary_predictions[model_name] = prediction
        elif model_name == "knn":
            model = fit_prefix_knn(
                development,
                frozen[model_name]["candidate"],
                int(config["models"]["knn"]["block_size"]),
            )
            primary_predictions[model_name] = predict_prefix_knn(model, final)
            joblib.dump(
                {"model": model, "scalers": scalers.to_dict(), "frozen": frozen[model_name]},
                model_root / "model.joblib",
                compress=3,
            )
        else:
            for seed_value in random_forest_config["stability_seeds"]:
                seed = int(seed_value)
                model = fit_prefix_random_forest(
                    development,
                    frozen[model_name]["candidate"],
                    seed=seed,
                    n_jobs=int(random_forest_config["n_jobs"]),
                )
                prediction = predict_prefix_random_forest(model, final)
                trajectories = cumulative_max_trajectories(
                    reconstruct_case_trajectories(prediction, final, scalers)
                )
                stability_frames.append(
                    case_metrics(
                        trajectories,
                        bundle.metadata,
                        model_name,
                        seed=seed,
                    )
                )
                seed_root = model_root / f"seed_{seed}"
                seed_root.mkdir(parents=True, exist_ok=True)
                joblib.dump(
                    {
                        "model": model,
                        "scalers": scalers.to_dict(),
                        "frozen": frozen[model_name],
                        "seed": seed,
                        "random_forest_config_digest": random_forest_config[
                            "_digest"
                        ],
                    },
                    seed_root / "model.joblib",
                    compress=3,
                )
                if seed == int(config["training"]["selection_seed"]):
                    primary_predictions[model_name] = prediction

    case_frames = []
    prediction_frames = []
    raw_case_frames = []
    raw_prediction_frames = []
    for model_name, prediction in primary_predictions.items():
        raw_trajectories = reconstruct_case_trajectories(prediction, final, scalers)
        raw_case_frames.append(
            case_metrics(raw_trajectories, bundle.metadata, model_name)
        )
        raw_prediction_frames.append(
            trajectory_prediction_frame(raw_trajectories, model_name, outer_fold=-1)
        )
        trajectories = cumulative_max_trajectories(raw_trajectories)
        case_frames.append(case_metrics(trajectories, bundle.metadata, model_name))
        prediction_frames.append(
            trajectory_prediction_frame(trajectories, model_name, outer_fold=-1)
        )
    case_frame = pd.concat(case_frames, ignore_index=True)
    prediction_frame = pd.concat(prediction_frames, ignore_index=True)
    raw_case_frame = pd.concat(raw_case_frames, ignore_index=True)
    raw_prediction_frame = pd.concat(raw_prediction_frames, ignore_index=True)
    envelope = pd.read_csv(
        reports / "oof_cummax_empirical_absolute_error_envelope.csv"
    )
    coverage = prediction_frame.copy()
    coverage["absolute_error_kg"] = (
        coverage["prediction_kg"] - coverage["truth_kg"]
    ).abs()
    coverage = coverage.merge(
        envelope[["model", "time_position", "q90_absolute_error_kg"]],
        on=["model", "time_position"],
        how="left",
        validate="many_to_one",
    )
    coverage["envelope_lower_kg"] = np.maximum(
        0.0, coverage["prediction_kg"] - coverage["q90_absolute_error_kg"]
    )
    coverage["envelope_upper_kg"] = (
        coverage["prediction_kg"] + coverage["q90_absolute_error_kg"]
    )
    coverage["covered"] = (
        (coverage["truth_kg"] >= coverage["envelope_lower_kg"])
        & (coverage["truth_kg"] <= coverage["envelope_upper_kg"])
    )
    coverage_summary = (
        coverage.groupby(["model", "case_id"], as_index=False)
        .agg(
            empirical_q90_envelope_coverage=("covered", "mean"),
            n_time_points=("covered", "size"),
        )
    )
    metric_summary, coverage_by_model = summarize_final_test_outputs(
        case_frame,
        coverage_summary,
    )
    case_frame.to_csv(reports / "final_test_case_metrics.csv", index=False)
    prediction_frame.to_csv(
        reports / "final_test_physical_trajectory_predictions.csv", index=False
    )
    coverage.to_csv(reports / "final_test_envelope_pointwise_coverage.csv", index=False)
    coverage_summary.to_csv(
        reports / "final_test_envelope_coverage_summary.csv", index=False
    )
    metric_summary.to_csv(
        reports / "final_test_metric_summary.csv", index=False
    )
    coverage_by_model.to_csv(
        reports / "final_test_envelope_coverage_by_model.csv", index=False
    )
    raw_case_frame.to_csv(
        reports / "supplementary_final_test_raw_case_metrics.csv", index=False
    )
    raw_prediction_frame.to_csv(
        reports / "supplementary_final_test_raw_predictions.csv", index=False
    )
    if stability_frames:
        stochastic_stability = pd.concat(stability_frames, ignore_index=True)
        stochastic_stability.to_csv(
            reports / "final_test_stochastic_seed_stability.csv", index=False
        )
        stochastic_stability[
            stochastic_stability["model"].isin(DEEP_MODELS)
        ].to_csv(reports / "final_test_deep_seed_stability.csv", index=False)
    atomic_json(
        marker,
        {
            "status": "executed_once",
            "final_cases": final_cases,
            "models": list(MODEL_NAMES),
            "selection_frozen_before_access": True,
            "reexecution_blocked_by_marker": True,
        },
    )
    return {
        "case_metrics": case_frame,
        "predictions": prediction_frame,
        "coverage": coverage_summary,
        "metric_summary": metric_summary,
        "coverage_by_model": coverage_by_model,
    }


def summarize_final_test_outputs(
    case_metrics: pd.DataFrame,
    coverage: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_units = {
        "trajectory_mae_kg": "kg",
        "trajectory_rmse_kg": "kg",
        "trajectory_r2": "dimensionless",
        "final_absolute_error_kg": "kg",
        "final_relative_error_percent": "%",
        "early_0_600_mae_kg": "kg",
        "post_isolation_0_120_mae_kg": "kg",
        "post_relief_0_120_mae_kg": "kg",
        "maximum_underestimation_kg": "kg",
        "maximum_overestimation_kg": "kg",
        "final_signed_error_kg": "kg",
    }
    rows = []
    for model_name in MODEL_NAMES:
        part = case_metrics[case_metrics["model"] == model_name]
        if len(part) != 3:
            raise RuntimeError(
                f"Final-test summary requires three cases for {model_name}"
            )
        for metric, unit in metric_units.items():
            values = part[metric].to_numpy(dtype=np.float64)
            rows.append(
                {
                    "model": model_name,
                    "metric": metric,
                    "unit": unit,
                    "n_cases": int(values.size),
                    "mean": float(values.mean()),
                    "standard_deviation": float(values.std(ddof=1)),
                    "minimum": float(values.min()),
                    "maximum": float(values.max()),
                }
            )
    metric_summary = pd.DataFrame(rows)
    coverage_by_model = (
        coverage.groupby("model", as_index=False)
        .agg(
            mean_empirical_q90_envelope_coverage=(
                "empirical_q90_envelope_coverage",
                "mean",
            ),
            minimum_case_coverage=(
                "empirical_q90_envelope_coverage",
                "min",
            ),
            maximum_case_coverage=(
                "empirical_q90_envelope_coverage",
                "max",
            ),
            n_cases=("case_id", "nunique"),
        )
    )
    return metric_summary, coverage_by_model


def load_existing_final_outputs() -> dict[str, pd.DataFrame] | None:
    marker = FINAL_EVALUATION / "artifacts" / "final" / "FINAL_TEST_EXECUTED.json"
    reports = FINAL_EVALUATION / "reports"
    paths = {
        "case_metrics": reports / "final_test_case_metrics.csv",
        "predictions": reports / "final_test_physical_trajectory_predictions.csv",
        "coverage": reports / "final_test_envelope_coverage_summary.csv",
    }
    if not marker.exists():
        return None
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise RuntimeError(
            "Final-test marker exists but required reports are missing: "
            + ", ".join(missing)
        )
    outputs = {name: pd.read_csv(path) for name, path in paths.items()}
    if len(outputs["case_metrics"]) != len(MODEL_NAMES) * 3:
        raise RuntimeError("Existing final-test case metrics are incomplete")
    if set(outputs["case_metrics"]["model"]) != set(MODEL_NAMES):
        raise RuntimeError("Existing final-test reports do not contain the four models")
    metric_summary, coverage_by_model = summarize_final_test_outputs(
        outputs["case_metrics"],
        outputs["coverage"],
    )
    metric_summary.to_csv(
        reports / "final_test_metric_summary.csv", index=False
    )
    coverage_by_model.to_csv(
        reports / "final_test_envelope_coverage_by_model.csv", index=False
    )
    outputs["metric_summary"] = metric_summary
    outputs["coverage_by_model"] = coverage_by_model
    return outputs


def _copy_arrays(arrays: PreparedArrays) -> PreparedArrays:
    return PreparedArrays(
        x=arrays.x.copy(),
        y=arrays.y,
        mask=arrays.mask,
        lengths=arrays.lengths,
        time_s=arrays.time_s,
        case_ids=arrays.case_ids,
        phases=arrays.phases,
    )


def permute_whole_cases(
    arrays: PreparedArrays,
    feature_indices: Sequence[int],
    rng: np.random.Generator,
) -> PreparedArrays:
    permuted = _copy_arrays(arrays)
    cases = sorted(set(arrays.case_ids.tolist()))
    donors = cases.copy()
    rng.shuffle(donors)
    while len(cases) > 1 and any(a == b for a, b in zip(cases, donors)):
        rng.shuffle(donors)
    for target, donor in zip(cases, donors):
        target_rows = np.flatnonzero(arrays.case_ids == target)
        donor_rows = np.flatnonzero(arrays.case_ids == donor)
        target_order = target_rows[np.argsort(arrays.phases[target_rows])]
        donor_order = donor_rows[np.argsort(arrays.phases[donor_rows])]
        permuted.x[np.ix_(target_order, np.arange(34), feature_indices)] = arrays.x[
            np.ix_(donor_order, np.arange(34), feature_indices)
        ]
    return permuted


def _load_fold_predictor(
    model_name: str,
    model_root: Path,
    config: Mapping[str, Any],
) -> Callable[[PreparedArrays], np.ndarray]:
    if model_name in DEEP_MODELS:
        device = choose_device()
        model = load_deep_checkpoint(
            model_root
            / "refit"
            / f"seed_{config['training']['selection_seed']}"
            / "best_checkpoint.pt",
            config,
            device,
        )
        return lambda arrays: predict_deep(
            model,
            arrays,
            device,
            int(config["training"]["batch_size"]),
        )
    if model_name == "random_forest":
        artifact = joblib.load(
            model_root
            / "refit"
            / f"seed_{config['training']['selection_seed']}"
            / "model.joblib"
        )
        return lambda arrays: predict_prefix_random_forest(artifact["model"], arrays)
    artifact = joblib.load(model_root / "model.joblib")
    artifact["model"].block_size = max(512, int(artifact["model"].block_size))
    return lambda arrays: predict_prefix_knn(artifact["model"], arrays)


def run_group_permutation(
    *,
    bundle: DatasetBundle,
    config: Mapping[str, Any],
    repeats: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if len(bundle.metadata) != 150:
        raise ValueError("Permutation analysis must use development cases only")
    cv_root = CROSS_VALIDATION / "artifacts" / "cv"
    report_root = FINAL_EVALUATION / "reports"
    report_root.mkdir(parents=True, exist_ok=True)
    group_rows = []
    individual_rows = []
    interpretation_model = "lstm"
    rng = np.random.default_rng(20260602)
    feature_lookup = {name: index for index, name in enumerate(bundle.feature_names)}
    for fold in range(5):
        fold_definition = json.loads(
            (cv_root / f"fold_{fold}" / "fold_definition.json").read_text(
                encoding="utf-8"
            )
        )
        evaluation_cases = fold_definition["outer_evaluation_cases"]
        for model_name in MODEL_NAMES:
            print(
                f"[permutation] fold={fold} model={model_name} starting",
                flush=True,
            )
            model_root = cv_root / f"fold_{fold}" / model_name
            run = json.loads((model_root / "run.json").read_text(encoding="utf-8"))
            scalers = Scalers.from_dict(run["scalers"])
            arrays = prepare_arrays(bundle, evaluation_cases, scalers)
            predict = _load_fold_predictor(model_name, model_root, config)
            baseline_prediction = predict(arrays)
            baseline_metrics = case_metrics(
                cumulative_max_trajectories(
                    reconstruct_case_trajectories(
                        baseline_prediction, arrays, scalers
                    )
                ),
                bundle.metadata,
                model_name,
            )
            baseline_mae = float(baseline_metrics["trajectory_mae_kg"].mean())
            for group, names in config["feature_groups"].items():
                indices = [feature_lookup[name] for name in names]
                repeat_seeds = rng.integers(
                    0, np.iinfo(np.uint32).max, size=repeats, dtype=np.uint32
                )

                def evaluate_group_repeat(seed: int) -> float:
                    perturbed = permute_whole_cases(
                        arrays, indices, np.random.default_rng(seed)
                    )
                    prediction = predict(perturbed)
                    metrics = case_metrics(
                        cumulative_max_trajectories(
                            reconstruct_case_trajectories(
                                prediction, perturbed, scalers
                            )
                        ),
                        bundle.metadata,
                        model_name,
                    )
                    return float(metrics["trajectory_mae_kg"].mean())

                if model_name == "knn":
                    permuted_maes = joblib.Parallel(
                        n_jobs=min(4, repeats), prefer="threads"
                    )(
                        joblib.delayed(evaluate_group_repeat)(int(seed))
                        for seed in repeat_seeds
                    )
                else:
                    permuted_maes = [
                        evaluate_group_repeat(int(seed)) for seed in repeat_seeds
                    ]
                for repeat, permuted_mae in enumerate(permuted_maes):
                    group_rows.append(
                        {
                            "model": model_name,
                            "outer_fold": fold,
                            "repeat": repeat,
                            "group": group,
                            "baseline_trajectory_mae_kg": baseline_mae,
                            "permuted_trajectory_mae_kg": permuted_mae,
                            "mae_increase_kg": permuted_mae - baseline_mae,
                        }
                    )
                print(
                    f"[permutation] fold={fold} model={model_name} "
                    f"group={group} complete",
                    flush=True,
                )
            if model_name == interpretation_model:
                for feature_number, (feature, index) in enumerate(
                    feature_lookup.items(), start=1
                ):
                    for repeat in range(repeats):
                        perturbed = permute_whole_cases(arrays, [index], rng)
                        prediction = predict(perturbed)
                        metrics = case_metrics(
                            cumulative_max_trajectories(
                                reconstruct_case_trajectories(
                                    prediction, perturbed, scalers
                                )
                            ),
                            bundle.metadata,
                            model_name,
                        )
                        individual_rows.append(
                            {
                                "model": model_name,
                                "outer_fold": fold,
                                "repeat": repeat,
                                "feature": feature,
                                "mae_increase_kg": float(
                                    metrics["trajectory_mae_kg"].mean() - baseline_mae
                                ),
                            }
                        )
                    if feature_number % 5 == 0 or feature_number == len(feature_lookup):
                        print(
                            f"[permutation] fold={fold} model={model_name} "
                            f"individual_features={feature_number}/{len(feature_lookup)}",
                            flush=True,
                        )
            print(
                f"[permutation] fold={fold} model={model_name} complete",
                flush=True,
            )
    group_frame = pd.DataFrame(group_rows)
    individual_frame = pd.DataFrame(individual_rows)
    expected_group_rows = (
        5 * len(MODEL_NAMES) * len(config["feature_groups"]) * repeats
    )
    expected_individual_rows = 5 * len(feature_lookup) * repeats
    if len(group_frame) != expected_group_rows:
        raise RuntimeError(
            f"Incomplete group permutation grid: {len(group_frame)} != "
            f"{expected_group_rows}"
        )
    if len(individual_frame) != expected_individual_rows:
        raise RuntimeError(
            f"Incomplete LSTM individual permutation grid: "
            f"{len(individual_frame)} != {expected_individual_rows}"
        )
    if set(individual_frame["model"]) != {interpretation_model}:
        raise RuntimeError("Individual permutation must contain LSTM only")
    if (
        group_frame.groupby(["model", "outer_fold", "group"]).size() != repeats
    ).any():
        raise RuntimeError("A group-permutation model/fold/group cell is incomplete")
    if (
        individual_frame.groupby(["outer_fold", "feature"]).size() != repeats
    ).any():
        raise RuntimeError("An individual-permutation fold/feature cell is incomplete")
    group_frame.to_csv(
        report_root / "whole_case_group_permutation_importance.csv", index=False
    )
    individual_frame.to_csv(
        report_root / "supplementary_s2_individual_permutation_importance.csv",
        index=False,
    )
    group_summary = (
        group_frame.groupby(["model", "group"], as_index=False)
        .agg(
            mean_mae_increase_kg=("mae_increase_kg", "mean"),
            standard_deviation_kg=("mae_increase_kg", "std"),
            q025_kg=("mae_increase_kg", lambda values: float(np.quantile(values, 0.025))),
            q975_kg=("mae_increase_kg", lambda values: float(np.quantile(values, 0.975))),
        )
    )
    group_summary.to_csv(
        report_root / "whole_case_group_permutation_summary.csv", index=False
    )
    feature_to_group = {
        feature: group
        for group, features in config["feature_groups"].items()
        for feature in features
    }
    individual_summary = (
        individual_frame.groupby(["model", "feature"], as_index=False)
        .agg(
            mean_mae_increase_kg=("mae_increase_kg", "mean"),
            standard_deviation_kg=("mae_increase_kg", "std"),
            q025_kg=("mae_increase_kg", lambda values: float(np.quantile(values, 0.025))),
            q975_kg=("mae_increase_kg", lambda values: float(np.quantile(values, 0.975))),
        )
        .sort_values("mean_mae_increase_kg", ascending=False)
    )
    individual_summary["group"] = individual_summary["feature"].map(feature_to_group)
    individual_summary["individual_rank"] = np.arange(1, len(individual_summary) + 1)
    individual_summary = individual_summary.merge(
        group_summary[group_summary["model"] == interpretation_model][
            ["group", "mean_mae_increase_kg"]
        ].rename(columns={"mean_mae_increase_kg": "group_mean_mae_increase_kg"}),
        on="group",
        how="left",
        validate="many_to_one",
    )
    individual_summary.to_csv(
        report_root / "lstm_individual_permutation_summary.csv", index=False
    )
    return group_frame, individual_frame


def simulator_leakage_frame(bundle: DatasetBundle) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "case_id": case_id,
                "split": meta.split,
                "rupture_position": meta.location,
                "isolation_delay_min": meta.isolation_delay_min,
                "relief_delay_min": meta.relief_delay_min,
                "core_state": meta.core_state,
                "final_mass_kg": meta.final_mass_kg,
            }
            for case_id, meta in bundle.metadata.items()
        ]
    )


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    if x.size < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return float("nan")
    x_rank = pd.Series(x).rank(method="average").to_numpy(dtype=np.float64)
    y_rank = pd.Series(y).rank(method="average").to_numpy(dtype=np.float64)
    return float(np.corrcoef(x_rank, y_rank)[0, 1])


def _bootstrap_median_ci(
    values: np.ndarray,
    *,
    repetitions: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    valid = np.asarray(values, dtype=np.float64)
    valid = valid[np.isfinite(valid)]
    if valid.size < 2:
        return float("nan"), float("nan")
    indices = rng.integers(0, valid.size, size=(repetitions, valid.size))
    statistics = np.median(valid[indices], axis=1)
    lower, upper = np.quantile(statistics, [0.025, 0.975])
    return float(lower), float(upper)


def _bootstrap_spearman_ci(
    x: np.ndarray,
    y: np.ndarray,
    *,
    repetitions: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    if x.size < 3:
        return float("nan"), float("nan")
    statistics = np.empty(repetitions, dtype=np.float64)
    for repeat in range(repetitions):
        indices = rng.integers(0, x.size, size=x.size)
        statistics[repeat] = _safe_spearman(x[indices], y[indices])
    statistics = statistics[np.isfinite(statistics)]
    if statistics.size < max(20, repetitions // 2):
        return float("nan"), float("nan")
    lower, upper = np.quantile(statistics, [0.025, 0.975])
    return float(lower), float(upper)


def _reconstruct_simulator_case_frame(
    bundle: DatasetBundle,
    case_id: str,
) -> pd.DataFrame:
    rows = np.flatnonzero(bundle.case_ids == case_id)
    if rows.size != 60:
        raise ValueError(f"Expected 60 phase sequences for {case_id}")
    times = bundle.time_s[rows]
    valid = bundle.mask[rows]
    frame = pd.DataFrame(
        bundle.x[rows][valid],
        columns=bundle.feature_names,
    )
    frame.insert(0, "time_s", times[valid].astype(np.int32))
    frame["cumulative_leakage_kg"] = bundle.y[rows, :, 0][valid].astype(
        np.float64
    )
    frame = frame.sort_values("time_s").reset_index(drop=True)
    expected_time = np.arange(2001, dtype=np.int32)
    if len(frame) != 2001 or not np.array_equal(
        frame["time_s"].to_numpy(), expected_time
    ):
        raise ValueError(f"Physical-time reconstruction failed for {case_id}")
    return frame


def run_simulator_signal_target_analysis(
    bundle: DatasetBundle,
    *,
    bootstrap_repetitions: int = 2000,
    bootstrap_seed: int = 20260603,
    change_lag_s: int = 60,
) -> dict[str, pd.DataFrame]:
    if len(bundle.metadata) != 150:
        raise ValueError("Signal-target analysis must use 150 development cases only")
    if len(bundle.feature_names) != 34:
        raise ValueError("Signal-target analysis requires exactly 34 SPDS signals")
    reports = FINAL_EVALUATION / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    case_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for case_id in bundle.development_cases:
        meta = bundle.metadata[case_id]
        frame = _reconstruct_simulator_case_frame(bundle, case_id)
        target = frame["cumulative_leakage_kg"].to_numpy(dtype=np.float64)
        target_change = target[change_lag_s:] - target[:-change_lag_s]
        for feature in bundle.feature_names:
            values = frame[feature].to_numpy(dtype=np.float64)
            level_rho = _safe_spearman(values, target)
            change_rho = _safe_spearman(
                values[change_lag_s:] - values[:-change_lag_s],
                target_change,
            )
            signal_mean = float(values.mean())
            signal_final = float(values[-1])
            case_rows.append(
                {
                    "case_id": case_id,
                    "feature": feature,
                    "location": meta.location,
                    "isolation_delay_min": meta.isolation_delay_min,
                    "relief_delay_min": meta.relief_delay_min,
                    "core_state": meta.core_state,
                    "within_case_level_spearman_rho": level_rho,
                    "within_case_60s_change_spearman_rho": change_rho,
                    "trajectory_mean_signal": signal_mean,
                    "final_signal": signal_final,
                    "final_cumulative_leakage_kg": float(target[-1]),
                }
            )
    case_frame = pd.DataFrame(case_rows)
    if len(case_frame) != 150 * 34:
        raise RuntimeError("Incomplete case-wise signal-target analysis")
    for feature_index, feature in enumerate(bundle.feature_names):
        part = case_frame[case_frame["feature"] == feature]
        level_values = part["within_case_level_spearman_rho"].to_numpy()
        change_values = part[
            "within_case_60s_change_spearman_rho"
        ].to_numpy()
        feature_mean = part["trajectory_mean_signal"].to_numpy()
        final_mass = part["final_cumulative_leakage_kg"].to_numpy()
        rng = np.random.default_rng(bootstrap_seed + feature_index * 17)
        level_ci = _bootstrap_median_ci(
            level_values,
            repetitions=bootstrap_repetitions,
            rng=rng,
        )
        change_ci = _bootstrap_median_ci(
            change_values,
            repetitions=bootstrap_repetitions,
            rng=rng,
        )
        cross_case_rho = _safe_spearman(feature_mean, final_mass)
        cross_case_ci = _bootstrap_spearman_ci(
            feature_mean,
            final_mass,
            repetitions=bootstrap_repetitions,
            rng=rng,
        )
        summary_rows.append(
            {
                "feature": feature,
                "n_cases": int(len(part)),
                "n_valid_level_cases": int(np.isfinite(level_values).sum()),
                "median_within_case_level_spearman_rho": float(
                    np.nanmedian(level_values)
                )
                if np.isfinite(level_values).any()
                else float("nan"),
                "level_rho_bootstrap_ci_lower": level_ci[0],
                "level_rho_bootstrap_ci_upper": level_ci[1],
                "n_valid_60s_change_cases": int(np.isfinite(change_values).sum()),
                "median_within_case_60s_change_spearman_rho": float(
                    np.nanmedian(change_values)
                )
                if np.isfinite(change_values).any()
                else float("nan"),
                "change_rho_bootstrap_ci_lower": change_ci[0],
                "change_rho_bootstrap_ci_upper": change_ci[1],
                "cross_case_mean_signal_vs_final_mass_spearman_rho": cross_case_rho,
                "cross_case_rho_bootstrap_ci_lower": cross_case_ci[0],
                "cross_case_rho_bootstrap_ci_upper": cross_case_ci[1],
                "interpretation": (
                    "simulator-only descriptive association; not model importance "
                    "and not a causal effect"
                ),
            }
        )
    summary = pd.DataFrame(summary_rows)
    if len(summary) != 34 or summary["feature"].nunique() != 34:
        raise RuntimeError("Signal-target summary must contain 34 unique features")
    metric_columns = [
        "median_within_case_level_spearman_rho",
        "median_within_case_60s_change_spearman_rho",
        "cross_case_mean_signal_vs_final_mass_spearman_rho",
    ]
    ranking_parts = []
    metric_labels = {
        metric_columns[0]: "within-case signal level vs cumulative leakage",
        metric_columns[1]: "within-case 60 s signal change vs 60 s leakage increment",
        metric_columns[2]: "cross-case trajectory-mean signal vs final leakage",
    }
    for metric in metric_columns:
        part = summary[["feature", metric]].copy()
        part = part[np.isfinite(part[metric])]
        part["absolute_rho"] = part[metric].abs()
        part = part.sort_values(
            ["absolute_rho", "feature"], ascending=[False, True]
        ).head(12)
        part.insert(0, "association_measure", metric_labels[metric])
        part = part.rename(columns={metric: "spearman_rho"})
        ranking_parts.append(part)
    top = pd.concat(ranking_parts, ignore_index=True)
    case_frame.to_csv(
        reports / "simulator_signal_target_casewise_associations.csv", index=False
    )
    summary.to_csv(
        reports / "simulator_signal_target_association_summary.csv", index=False
    )
    top.to_csv(
        reports / "simulator_signal_target_top_associations.csv", index=False
    )
    return {"casewise": case_frame, "summary": summary, "top": top}


def run_simulator_data_analysis(
    bundle: DatasetBundle
) -> dict[str, pd.DataFrame]:
    if len(bundle.metadata) != 150:
        raise ValueError("Simulator development analysis must use 150 cases only")
    reports = FINAL_EVALUATION / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    case_frame = simulator_leakage_frame(bundle)
    development = case_frame[case_frame["split"] == "development_grid"].copy()
    factors = (
        "rupture_position",
        "isolation_delay_min",
        "relief_delay_min",
        "core_state",
    )
    marginal_parts = []
    effect_rows = []
    grand_mean = float(development["final_mass_kg"].mean())
    total_ss = float(
        np.square(development["final_mass_kg"].to_numpy() - grand_mean).sum()
    )
    for factor in factors:
        summary = (
            development.groupby(factor, as_index=False)
            .agg(
                n_cases=("final_mass_kg", "size"),
                mean_final_mass_kg=("final_mass_kg", "mean"),
                standard_deviation_kg=("final_mass_kg", "std"),
                median_final_mass_kg=("final_mass_kg", "median"),
                minimum_final_mass_kg=("final_mass_kg", "min"),
                maximum_final_mass_kg=("final_mass_kg", "max"),
            )
            .rename(columns={factor: "level"})
        )
        summary.insert(0, "factor", factor)
        marginal_parts.append(summary)
        means = summary["mean_final_mass_kg"].to_numpy()
        between_ss = 0.0
        for _, row in summary.iterrows():
            between_ss += float(row["n_cases"]) * (
                float(row["mean_final_mass_kg"]) - grand_mean
            ) ** 2
        effect_rows.append(
            {
                "factor": factor,
                "marginal_mean_range_kg": float(means.max() - means.min()),
                "eta_squared_unadjusted": (
                    float(between_ss / total_ss) if total_ss > 0 else float("nan")
                ),
                "interpretation": (
                    "descriptive marginal association in the balanced simulator design; "
                    "not a model-derived causal effect"
                ),
            }
        )
    marginal = pd.concat(marginal_parts, ignore_index=True)
    effects = pd.DataFrame(effect_rows).sort_values(
        "eta_squared_unadjusted", ascending=False
    )
    development.to_csv(
        reports / "simulator_development_final_mass_by_case.csv", index=False
    )
    marginal.to_csv(
        reports / "simulator_factor_marginal_summary.csv", index=False
    )
    effects.to_csv(
        reports / "simulator_factor_descriptive_effects.csv", index=False
    )
    signal_target = run_simulator_signal_target_analysis(bundle)
    return {
        "cases": development,
        "marginal": marginal,
        "effects": effects,
        "signal_casewise": signal_target["casewise"],
        "signal_summary": signal_target["summary"],
        "signal_top": signal_target["top"],
    }

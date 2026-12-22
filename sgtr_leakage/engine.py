"""Nested selection, training and refits of the four models in five case-level folds."""
from __future__ import annotations

import gc
import json
import random
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from .config import atomic_json, config_digest, stable_digest
from .data import (
    DatasetBundle,
    PreparedArrays,
    Scalers,
    case_sets_for_fold,
    fit_scalers,
    prepare_arrays,
)
from .knn import fit_prefix_knn, predict_knn_candidates, predict_prefix_knn
from .metrics import (
    case_metrics,
    reconstruct_case_trajectories,
    selection_score,
    trajectory_prediction_frame,
)
from .models import build_deep_model, masked_mse, parameter_count
from .random_forest import (
    fit_prefix_random_forest,
    load_random_forest_config,
    predict_prefix_random_forest,
    random_forest_complexity,
)


MODEL_NAMES = ("lstm", "tcn", "knn", "random_forest")
DEEP_MODELS = ("lstm", "tcn")
STOCHASTIC_MODELS = ("lstm", "tcn", "random_forest")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _torch_save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def predict_deep(
    model: torch.nn.Module,
    arrays: PreparedArrays,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    output = np.zeros_like(arrays.y, dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(arrays.x), batch_size):
            stop = min(start + batch_size, len(arrays.x))
            x = torch.from_numpy(arrays.x[start:stop]).to(device)
            output[start:stop] = model(x).detach().cpu().numpy()
    return output


def train_deep_once(
    *,
    model_name: str,
    candidate: Mapping[str, Any],
    train: PreparedArrays,
    validation: PreparedArrays | None,
    validation_scalers: Scalers,
    metadata: Mapping[str, Any],
    config: Mapping[str, Any],
    output_dir: Path,
    device: torch.device,
    seed: int,
    epoch_limit: int,
    early_stopping: bool,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "result.json"
    checkpoint_path = output_dir / "best_checkpoint.pt"
    if result_path.exists() and checkpoint_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))
    seed_everything(seed)
    dilations = config["models"]["tcn"]["dilations"]
    model = build_deep_model(
        model_name, candidate, input_size=34, dilations=dilations
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(candidate["learning_rate"]),
        weight_decay=float(candidate["weight_decay"]),
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    dataset = TensorDataset(
        torch.from_numpy(train.x),
        torch.from_numpy(train.y),
        torch.from_numpy(train.mask),
    )
    loader = DataLoader(
        dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=True,
        num_workers=int(config["training"]["num_workers"]),
        generator=generator,
    )
    best_primary = float("inf")
    best_secondary = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    log_rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for epoch in range(1, epoch_limit + 1):
        model.train()
        batch_losses = []
        for x_cpu, y_cpu, mask_cpu in loader:
            x = x_cpu.to(device)
            y = y_cpu.to(device)
            mask = mask_cpu.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x)
            loss = masked_mse(prediction, y, mask)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{model_name} produced non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(config["training"]["gradient_clip_norm"])
            )
            optimizer.step()
            batch_losses.append(float(loss.detach().cpu()))
        train_loss = float(np.mean(batch_losses))
        primary = float("nan")
        secondary = float("nan")
        validation_masked_mse = float("nan")
        improved = False
        if validation is not None:
            validation_prediction = predict_deep(
                model,
                validation,
                device,
                int(config["training"]["batch_size"]),
            )
            primary, secondary = selection_score(
                validation_prediction, validation, validation_scalers, metadata
            )
            squared_error = (
                validation_prediction[:, :, 0] - validation.y[:, :, 0]
            ) ** 2
            validation_masked_mse = float(
                squared_error[validation.mask].mean()
            )
            improved = (primary, secondary) < (best_primary, best_secondary)
        else:
            improved = True
        if improved:
            best_primary = primary
            best_secondary = secondary
            best_epoch = epoch
            best_state = _cpu_state_dict(model)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        log_rows.append(
            {
                "epoch": epoch,
                "training_masked_mse_scaled": train_loss,
                "validation_masked_mse_scaled": validation_masked_mse,
                "validation_case_macro_trajectory_mae_kg": primary,
                "validation_case_macro_final_abs_error_kg": secondary,
                "is_best": improved,
            }
        )
        if (
            early_stopping
            and validation is not None
            and epochs_without_improvement >= int(config["training"]["patience"])
        ):
            break
    if best_state is None:
        best_state = _cpu_state_dict(model)
        best_epoch = epoch_limit
    model.load_state_dict(best_state)
    checkpoint = {
        "format_version": 1,
        "model_name": model_name,
        "candidate": dict(candidate),
        "state_dict": best_state,
        "seed": seed,
        "best_epoch": best_epoch,
        "parameter_count": parameter_count(model),
        "config_digest": config_digest(config),
    }
    _torch_save(checkpoint_path, checkpoint)
    pd.DataFrame(log_rows).to_csv(output_dir / "loss_log.csv", index=False)
    result = {
        "model": model_name,
        "candidate": dict(candidate),
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_executed": len(log_rows),
        "best_validation_trajectory_mae_kg": best_primary,
        "best_validation_final_abs_error_kg": best_secondary,
        "parameter_count": parameter_count(model),
        "training_time_s": time.perf_counter() - started,
        "checkpoint": str(checkpoint_path),
    }
    atomic_json(result_path, result)
    del model, optimizer, loader
    if device.type == "mps":
        torch.mps.empty_cache()
    gc.collect()
    return result


def load_deep_checkpoint(
    path: Path, config: Mapping[str, Any], device: torch.device
) -> torch.nn.Module:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = build_deep_model(
        checkpoint["model_name"],
        checkpoint["candidate"],
        input_size=34,
        dilations=config["models"]["tcn"]["dilations"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device)


def select_deep_candidate(
    *,
    model_name: str,
    train: PreparedArrays,
    validation: PreparedArrays,
    validation_scalers: Scalers,
    bundle: DatasetBundle,
    config: Mapping[str, Any],
    output_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    candidates = config["models"][model_name]["candidates"]
    rows = []
    for index, candidate in enumerate(candidates):
        result = train_deep_once(
            model_name=model_name,
            candidate=candidate,
            train=train,
            validation=validation,
            validation_scalers=validation_scalers,
            metadata=bundle.metadata,
            config=config,
            output_dir=output_dir / f"candidate_{index:02d}",
            device=device,
            seed=int(config["training"]["selection_seed"]),
            epoch_limit=int(config["training"]["max_epochs"]),
            early_stopping=True,
        )
        rows.append({"candidate_index": index, **result})
    scores = pd.DataFrame(rows).sort_values(
        [
            "best_validation_trajectory_mae_kg",
            "best_validation_final_abs_error_kg",
            "candidate_index",
        ]
    )
    scores.to_csv(output_dir / "selection_scores.csv", index=False)
    selected = scores.iloc[0].to_dict()
    atomic_json(output_dir / "selected_candidate.json", selected)
    return selected


def refit_deep_members(
    *,
    model_name: str,
    selected: Mapping[str, Any],
    outer_train: PreparedArrays,
    outer_evaluation: PreparedArrays,
    outer_scalers: Scalers,
    bundle: DatasetBundle,
    config: Mapping[str, Any],
    output_dir: Path,
    device: torch.device,
    outer_fold: int,
) -> tuple[np.ndarray, pd.DataFrame, float]:
    seed_metrics = []
    primary_prediction: np.ndarray | None = None
    primary_inference_time_s = float("nan")
    for seed in config["training"]["stability_seeds"]:
        member_dir = output_dir / f"seed_{seed}"
        result = train_deep_once(
            model_name=model_name,
            candidate=selected["candidate"],
            train=outer_train,
            validation=None,
            validation_scalers=outer_scalers,
            metadata=bundle.metadata,
            config=config,
            output_dir=member_dir,
            device=device,
            seed=int(seed),
            epoch_limit=int(selected["best_epoch"]),
            early_stopping=False,
        )
        model = load_deep_checkpoint(
            Path(result["checkpoint"]), config=config, device=device
        )
        inference_started = time.perf_counter()
        prediction = predict_deep(
            model,
            outer_evaluation,
            device,
            int(config["training"]["batch_size"]),
        )
        inference_time_s = time.perf_counter() - inference_started
        np.savez_compressed(
            member_dir / "outer_prediction_scaled.npz", prediction=prediction
        )
        trajectories = reconstruct_case_trajectories(
            prediction, outer_evaluation, outer_scalers
        )
        metrics = case_metrics(
            trajectories,
            bundle.metadata,
            model_name,
            outer_fold=outer_fold,
            seed=int(seed),
        )
        metrics.to_csv(member_dir / "outer_case_metrics.csv", index=False)
        seed_metrics.append(metrics)
        if int(seed) == int(config["training"]["selection_seed"]):
            primary_prediction = prediction
            primary_inference_time_s = inference_time_s
        del model
        if device.type == "mps":
            torch.mps.empty_cache()
    if primary_prediction is None:
        raise RuntimeError("Selection seed is absent from stability seeds")
    return (
        primary_prediction,
        pd.concat(seed_metrics, ignore_index=True),
        primary_inference_time_s,
    )


def select_knn(
    train: PreparedArrays,
    validation: PreparedArrays,
    scalers: Scalers,
    bundle: DatasetBundle,
    config: Mapping[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    knn_config = config["models"]["knn"]
    candidates = knn_config["candidates"]
    predictions = predict_knn_candidates(
        train, validation, candidates, int(knn_config["block_size"])
    )
    rows = []
    for index, prediction in predictions.items():
        primary, secondary = selection_score(
            prediction, validation, scalers, bundle.metadata
        )
        rows.append(
            {
                "candidate_index": index,
                "candidate": dict(candidates[index]),
                "validation_case_macro_trajectory_mae_kg": primary,
                "validation_case_macro_final_abs_error_kg": secondary,
            }
        )
    frame = pd.DataFrame(rows).sort_values(
        [
            "validation_case_macro_trajectory_mae_kg",
            "validation_case_macro_final_abs_error_kg",
            "candidate_index",
        ]
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    serializable = frame.copy()
    serializable["candidate"] = serializable["candidate"].map(json.dumps)
    serializable.to_csv(output_dir / "selection_scores.csv", index=False)
    selected = frame.iloc[0].to_dict()
    atomic_json(output_dir / "selected_candidate.json", selected)
    return selected


def select_random_forest(
    train: PreparedArrays,
    validation: PreparedArrays,
    scalers: Scalers,
    bundle: DatasetBundle,
    rf_config: Mapping[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, candidate in enumerate(rf_config["candidates"]):
        candidate_dir = output_dir / f"candidate_{index:02d}"
        result_path = candidate_dir / "result.json"
        if result_path.exists():
            result = json.loads(result_path.read_text(encoding="utf-8"))
        else:
            candidate_dir.mkdir(parents=True, exist_ok=True)
            started = time.perf_counter()
            model = fit_prefix_random_forest(
                train,
                candidate,
                seed=int(rf_config["selection_seed"]),
                n_jobs=int(rf_config["n_jobs"]),
            )
            prediction = predict_prefix_random_forest(model, validation)
            primary, secondary = selection_score(
                prediction, validation, scalers, bundle.metadata
            )
            result = {
                "model": "random_forest",
                "candidate_index": index,
                "candidate": dict(candidate),
                "seed": int(rf_config["selection_seed"]),
                "validation_case_macro_trajectory_mae_kg": primary,
                "validation_case_macro_final_abs_error_kg": secondary,
                "training_and_validation_time_s": time.perf_counter() - started,
                **random_forest_complexity(model),
                "random_forest_config_digest": rf_config["_digest"],
            }
            atomic_json(result_path, result)
            del model, prediction
            gc.collect()
        rows.append(result)
    frame = pd.DataFrame(rows).sort_values(
        [
            "validation_case_macro_trajectory_mae_kg",
            "validation_case_macro_final_abs_error_kg",
            "candidate_index",
        ]
    )
    serializable = frame.copy()
    serializable["candidate"] = serializable["candidate"].map(json.dumps)
    serializable.to_csv(output_dir / "selection_scores.csv", index=False)
    selected = frame.iloc[0].to_dict()
    atomic_json(output_dir / "selected_candidate.json", selected)
    return selected


def refit_random_forest_members(
    *,
    selected: Mapping[str, Any],
    outer_train: PreparedArrays,
    outer_evaluation: PreparedArrays,
    outer_scalers: Scalers,
    bundle: DatasetBundle,
    rf_config: Mapping[str, Any],
    output_dir: Path,
    outer_fold: int,
    outer_train_cases: Sequence[str],
) -> tuple[np.ndarray, pd.DataFrame, float, dict[str, int]]:
    seed_metrics = []
    primary_prediction: np.ndarray | None = None
    primary_inference_time_s = float("nan")
    primary_complexity: dict[str, int] | None = None
    for seed_value in rf_config["stability_seeds"]:
        seed = int(seed_value)
        member_dir = output_dir / f"seed_{seed}"
        model_path = member_dir / "model.joblib"
        prediction_path = member_dir / "outer_prediction_scaled.npz"
        metrics_path = member_dir / "outer_case_metrics.csv"
        result_path = member_dir / "result.json"
        if (
            model_path.exists()
            and prediction_path.exists()
            and metrics_path.exists()
            and result_path.exists()
        ):
            prediction = np.load(prediction_path)["prediction"]
            metrics = pd.read_csv(metrics_path)
            result = json.loads(result_path.read_text(encoding="utf-8"))
            complexity = {
                key: int(result[key])
                for key in (
                    "prefix_models",
                    "total_trees",
                    "total_tree_nodes",
                    "total_tree_leaves",
                )
            }
            inference_time_s = float(result["outer_30_case_inference_time_s"])
        else:
            member_dir.mkdir(parents=True, exist_ok=True)
            started = time.perf_counter()
            model = fit_prefix_random_forest(
                outer_train,
                selected["candidate"],
                seed=seed,
                n_jobs=int(rf_config["n_jobs"]),
            )
            training_time_s = time.perf_counter() - started
            inference_started = time.perf_counter()
            prediction = predict_prefix_random_forest(model, outer_evaluation)
            inference_time_s = time.perf_counter() - inference_started
            complexity = random_forest_complexity(model)
            temporary_model_path = model_path.with_suffix(".joblib.tmp")
            joblib.dump(
                {
                    "model": model,
                    "scalers": outer_scalers.to_dict(),
                    "feature_names": bundle.feature_names,
                    "training_case_digest": stable_digest(outer_train_cases),
                    "candidate": dict(selected["candidate"]),
                    "seed": seed,
                    "random_forest_config_digest": rf_config["_digest"],
                },
                temporary_model_path,
                compress=3,
            )
            temporary_model_path.replace(model_path)
            np.savez_compressed(prediction_path, prediction=prediction)
            trajectories = reconstruct_case_trajectories(
                prediction, outer_evaluation, outer_scalers
            )
            metrics = case_metrics(
                trajectories,
                bundle.metadata,
                "random_forest",
                outer_fold=outer_fold,
                seed=seed,
            )
            metrics.to_csv(metrics_path, index=False)
            result = {
                "model": "random_forest",
                "seed": seed,
                "candidate": dict(selected["candidate"]),
                "training_time_s": training_time_s,
                "outer_30_case_inference_time_s": inference_time_s,
                **complexity,
                "artifact": str(model_path),
                "random_forest_config_digest": rf_config["_digest"],
            }
            atomic_json(result_path, result)
            del model
            gc.collect()
        seed_metrics.append(metrics)
        if seed == int(rf_config["selection_seed"]):
            primary_prediction = prediction
            primary_inference_time_s = inference_time_s
            primary_complexity = complexity
    if primary_prediction is None or primary_complexity is None:
        raise RuntimeError("Selection seed is absent from random-forest stability seeds")
    return (
        primary_prediction,
        pd.concat(seed_metrics, ignore_index=True),
        primary_inference_time_s,
        primary_complexity,
    )


def run_outer_fold(
    *,
    outer_fold: int,
    models: Sequence[str],
    bundle: DatasetBundle,
    config: Mapping[str, Any],
    output_root: Path,
    device: torch.device,
) -> None:
    fold_root = output_root / "cv" / f"fold_{outer_fold}"
    inner_train_cases, inner_validation_cases, outer_evaluation_cases = (
        case_sets_for_fold(bundle, outer_fold, config)
    )
    outer_train_cases = sorted(set(inner_train_cases) | set(inner_validation_cases))
    split_definition = {
        "outer_fold": outer_fold,
        "inner_train_cases": inner_train_cases,
        "inner_validation_cases": inner_validation_cases,
        "outer_train_cases": outer_train_cases,
        "outer_evaluation_cases": outer_evaluation_cases,
        "counts": {
            "inner_train": 90,
            "inner_validation": 30,
            "outer_train": 120,
            "outer_evaluation": 30,
        },
        "dataset_fingerprint": bundle.fingerprint,
        "config_digest": config_digest(config),
        "final_test_cases_accessed": False,
        "assignment_digest": stable_digest(
            [inner_train_cases, inner_validation_cases, outer_evaluation_cases]
        ),
    }
    atomic_json(fold_root / "fold_definition.json", split_definition)
    inner_scalers = fit_scalers(bundle, inner_train_cases)
    outer_scalers = fit_scalers(bundle, outer_train_cases)
    inner_train = prepare_arrays(bundle, inner_train_cases, inner_scalers)
    inner_validation = prepare_arrays(bundle, inner_validation_cases, inner_scalers)
    outer_train = prepare_arrays(bundle, outer_train_cases, outer_scalers)
    outer_evaluation = prepare_arrays(bundle, outer_evaluation_cases, outer_scalers)

    for model_name in models:
        if model_name not in MODEL_NAMES:
            raise ValueError(model_name)
        model_root = fold_root / model_name
        complete_path = model_root / "run.json"
        if complete_path.exists():
            print(f"[fold {outer_fold}/{model_name}] complete; skipping", flush=True)
            continue
        print(f"[fold {outer_fold}/{model_name}] starting", flush=True)
        started = time.perf_counter()
        selection_root = model_root / "selection"
        run_metadata: dict[str, Any] = {}
        if model_name in DEEP_MODELS:
            selected = select_deep_candidate(
                model_name=model_name,
                train=inner_train,
                validation=inner_validation,
                validation_scalers=inner_scalers,
                bundle=bundle,
                config=config,
                output_dir=selection_root,
                device=device,
            )
            prediction, stability, inference_time_s = refit_deep_members(
                model_name=model_name,
                selected=selected,
                outer_train=outer_train,
                outer_evaluation=outer_evaluation,
                outer_scalers=outer_scalers,
                bundle=bundle,
                config=config,
                output_dir=model_root / "refit",
                device=device,
                outer_fold=outer_fold,
            )
            stability.to_csv(model_root / "seed_stability_case_metrics.csv", index=False)
            artifact_description = "PyTorch checkpoints under refit/seed_*"
            fitted_parameter_count = int(selected["parameter_count"])
        elif model_name == "knn":
            selected = select_knn(
                inner_train,
                inner_validation,
                inner_scalers,
                bundle,
                config,
                selection_root,
            )
            model = fit_prefix_knn(
                outer_train,
                selected["candidate"],
                int(config["models"]["knn"]["block_size"]),
            )
            inference_started = time.perf_counter()
            prediction = predict_prefix_knn(model, outer_evaluation)
            inference_time_s = time.perf_counter() - inference_started
            joblib.dump(
                {
                    "model": model,
                    "scalers": outer_scalers.to_dict(),
                    "feature_names": bundle.feature_names,
                    "training_case_digest": stable_digest(outer_train_cases),
                },
                model_root / "model.joblib",
                compress=3,
            )
            artifact_description = "model.joblib with scaled outer-training database"
            fitted_parameter_count = 0
        else:
            rf_config = load_random_forest_config()
            if int(rf_config["selection_seed"]) != int(
                config["training"]["selection_seed"]
            ) or list(rf_config["stability_seeds"]) != list(
                config["training"]["stability_seeds"]
            ):
                raise ValueError(
                    "Random-forest seeds differ from the frozen common protocol"
                )
            selected = select_random_forest(
                inner_train,
                inner_validation,
                inner_scalers,
                bundle,
                rf_config,
                selection_root,
            )
            (
                prediction,
                stability,
                inference_time_s,
                complexity,
            ) = refit_random_forest_members(
                selected=selected,
                outer_train=outer_train,
                outer_evaluation=outer_evaluation,
                outer_scalers=outer_scalers,
                bundle=bundle,
                rf_config=rf_config,
                output_dir=model_root / "refit",
                outer_fold=outer_fold,
                outer_train_cases=outer_train_cases,
            )
            stability.to_csv(
                model_root / "seed_stability_case_metrics.csv", index=False
            )
            artifact_description = (
                "34 prefix-specific random forests under refit/seed_*/model.joblib"
            )
            fitted_parameter_count = 0
            run_metadata = {
                **complexity,
                "random_forest_config_digest": rf_config["_digest"],
                "random_forest_config_path": str(rf_config["_path"]),
            }
        np.savez_compressed(
            model_root / "outer_prediction_scaled.npz", prediction=prediction
        )
        trajectories = reconstruct_case_trajectories(
            prediction, outer_evaluation, outer_scalers
        )
        metrics = case_metrics(
            trajectories,
            bundle.metadata,
            model_name,
            outer_fold=outer_fold,
            seed=int(config["training"]["selection_seed"])
            if model_name in STOCHASTIC_MODELS
            else None,
        )
        metrics.to_csv(model_root / "outer_case_metrics.csv", index=False)
        prediction_frame = trajectory_prediction_frame(
            trajectories, model_name, outer_fold
        )
        prediction_frame.to_csv(
            model_root / "outer_physical_trajectory_predictions.csv.gz",
            index=False,
            compression="gzip",
        )
        run = {
            "format_version": 1,
            "model": model_name,
            "outer_fold": outer_fold,
            "selected": selected,
            "selection_metric_primary": "case-macro physical-trajectory MAE (kg)",
            "selection_metric_tiebreak": "case-macro final absolute error (kg)",
            "outer_evaluation_used_for_selection": False,
            "final_test_cases_accessed": False,
            "scalers": outer_scalers.to_dict(),
            "artifact": artifact_description,
            "fitted_parameter_count": fitted_parameter_count,
            "outer_30_case_inference_time_s": inference_time_s,
            "single_physical_case_inference_time_ms": inference_time_s / 30.0 * 1000.0,
            "elapsed_time_s": time.perf_counter() - started,
            "dataset_fingerprint": bundle.fingerprint,
            "config_digest": config_digest(config),
            **run_metadata,
        }
        atomic_json(complete_path, run)
        print(
            f"[fold {outer_fold}/{model_name}] complete in {run['elapsed_time_s']:.1f}s",
            flush=True,
        )


def collect_cv_artifacts(
    output_root: Path, models: Sequence[str], n_folds: int = 5
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    case_frames = []
    prediction_frames = []
    stability_frames = []
    for fold in range(n_folds):
        for model_name in models:
            model_root = output_root / "cv" / f"fold_{fold}" / model_name
            case_frames.append(pd.read_csv(model_root / "outer_case_metrics.csv"))
            prediction_frames.append(
                pd.read_csv(
                    model_root / "outer_physical_trajectory_predictions.csv.gz"
                )
            )
            stability_path = model_root / "seed_stability_case_metrics.csv"
            if stability_path.exists():
                stability_frames.append(pd.read_csv(stability_path))
    stability = (
        pd.concat(stability_frames, ignore_index=True)
        if stability_frames
        else pd.DataFrame()
    )
    return (
        pd.concat(case_frames, ignore_index=True),
        pd.concat(prediction_frames, ignore_index=True),
        stability,
    )

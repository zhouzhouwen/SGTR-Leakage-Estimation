#!/usr/bin/env python3
"""Checks before training: data contract, array shapes, causality of the four models and a short training run."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from sgtr_leakage.config import load_config
from sgtr_leakage.data import (
    PreparedArrays,
    build_dataset,
    cache_dataset,
    fit_scalers,
    prepare_arrays,
    save_contract,
)
from sgtr_leakage.engine import choose_device, train_deep_once
from sgtr_leakage.knn import fit_prefix_knn, predict_prefix_knn
from sgtr_leakage.models import build_deep_model, parameter_count
from sgtr_leakage.paths import MODEL_CHECKS
from sgtr_leakage.random_forest import (
    fit_prefix_random_forest,
    load_random_forest_config,
    predict_prefix_random_forest,
)


ARTIFACTS = MODEL_CHECKS


def synthetic_arrays(
    rng: np.random.Generator, n: int, *, x: np.ndarray | None = None
) -> PreparedArrays:
    if x is None:
        x = rng.normal(size=(n, 34, 34)).astype(np.float32)
    increments = np.maximum(x[:, :, 0] + 0.2 * x[:, :, 1], 0.0)
    y = np.cumsum(increments, axis=1)[..., None].astype(np.float32)
    y /= max(float(y.max()), 1.0)
    mask = np.ones((n, 34), dtype=bool)
    return PreparedArrays(
        x=x,
        y=y,
        mask=mask,
        lengths=np.full(n, 34, dtype=np.int16),
        time_s=np.tile(np.arange(34, dtype=np.int32), (n, 1)),
        case_ids=np.asarray([f"synthetic_{index:03d}" for index in range(n)]),
        phases=np.zeros(n, dtype=np.int16),
    )


def causality_tests(config: dict, device: torch.device) -> pd.DataFrame:
    rng = np.random.default_rng(20260601)
    train = synthetic_arrays(rng, 28)
    evaluation = synthetic_arrays(rng, 5)
    perturbed_x = evaluation.x.copy()
    cutoff = 16
    perturbed_x[:, cutoff + 1 :] += rng.normal(
        loc=0.0, scale=25.0, size=perturbed_x[:, cutoff + 1 :].shape
    ).astype(np.float32)
    perturbed = synthetic_arrays(rng, 5, x=perturbed_x)
    perturbed.y = evaluation.y.copy()
    tolerance = float(config["evaluation"]["future_perturbation_tolerance"])
    rows = []

    for model_name in ("lstm", "tcn"):
        candidate = config["models"][model_name]["candidates"][0]
        model = build_deep_model(
            model_name,
            candidate,
            dilations=config["models"]["tcn"]["dilations"],
        ).to(device)
        model.eval()
        with torch.no_grad():
            original_prediction = (
                model(torch.from_numpy(evaluation.x).to(device)).cpu().numpy()
            )
            perturbed_prediction = (
                model(torch.from_numpy(perturbed.x).to(device)).cpu().numpy()
            )
        past_delta = float(
            np.max(
                np.abs(
                    original_prediction[:, : cutoff + 1]
                    - perturbed_prediction[:, : cutoff + 1]
                )
            )
        )
        future_delta = float(
            np.max(
                np.abs(
                    original_prediction[:, cutoff + 1 :]
                    - perturbed_prediction[:, cutoff + 1 :]
                )
            )
        )
        rows.append(
            {
                "model": model_name,
                "cutoff_position_zero_based": cutoff,
                "max_output_delta_at_or_before_cutoff": past_delta,
                "max_output_delta_after_cutoff": future_delta,
                "tolerance": tolerance,
                "pass": past_delta <= tolerance,
            }
        )

    knn = fit_prefix_knn(
        train,
        {"n_neighbors": 3, "weights": "distance", "metric": "euclidean"},
        block_size=8,
    )
    for model_name, model, predictor in (
        ("knn", knn, predict_prefix_knn),
    ):
        original_prediction = predictor(model, evaluation)
        perturbed_prediction = predictor(model, perturbed)
        past_delta = float(
            np.max(
                np.abs(
                    original_prediction[:, : cutoff + 1]
                    - perturbed_prediction[:, : cutoff + 1]
                )
            )
        )
        future_delta = float(
            np.max(
                np.abs(
                    original_prediction[:, cutoff + 1 :]
                    - perturbed_prediction[:, cutoff + 1 :]
                )
            )
        )
        rows.append(
            {
                "model": model_name,
                "cutoff_position_zero_based": cutoff,
                "max_output_delta_at_or_before_cutoff": past_delta,
                "max_output_delta_after_cutoff": future_delta,
                "tolerance": tolerance,
                "pass": past_delta <= tolerance,
            }
        )
    rf_config = load_random_forest_config()
    random_forest = fit_prefix_random_forest(
        train,
        rf_config["candidates"][0],
        seed=int(rf_config["selection_seed"]),
        n_jobs=int(rf_config["n_jobs"]),
    )
    original_prediction = predict_prefix_random_forest(random_forest, evaluation)
    perturbed_prediction = predict_prefix_random_forest(random_forest, perturbed)
    past_delta = float(
        np.max(
            np.abs(
                original_prediction[:, : cutoff + 1]
                - perturbed_prediction[:, : cutoff + 1]
            )
        )
    )
    future_delta = float(
        np.max(
            np.abs(
                original_prediction[:, cutoff + 1 :]
                - perturbed_prediction[:, cutoff + 1 :]
            )
        )
    )
    rows.append(
        {
            "model": "random_forest",
            "cutoff_position_zero_based": cutoff,
            "max_output_delta_at_or_before_cutoff": past_delta,
            "max_output_delta_after_cutoff": future_delta,
            "tolerance": tolerance,
            "pass": past_delta <= tolerance,
        }
    )
    frame = pd.DataFrame(rows)
    frame.to_csv(ARTIFACTS / "causality_test_report.csv", index=False)
    if not frame["pass"].all():
        raise RuntimeError("Future-perturbation causality test failed")
    return frame


def capacity_table(config: dict) -> pd.DataFrame:
    rows = []
    for model_name in ("lstm", "tcn"):
        for index, candidate in enumerate(config["models"][model_name]["candidates"]):
            model = build_deep_model(
                model_name,
                candidate,
                dilations=config["models"]["tcn"]["dilations"],
            )
            rows.append(
                {
                    "model": model_name,
                    "candidate_index": index,
                    "parameter_count": parameter_count(model),
                    "receptive_field": getattr(model, "receptive_field", "full history"),
                    **candidate,
                }
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(ARTIFACTS / "deep_candidate_capacity.csv", index=False)
    return frame


def shape_mask_tests(bundle) -> pd.DataFrame:
    phase_lengths = {
        int(phase): int(bundle.mask[bundle.phases == phase][0].sum())
        for phase in range(60)
    }
    tests = [
        {
            "test": "X_shape_150x60_by_34_by_34",
            "observed": str(list(bundle.x.shape)),
            "expected": "[9000, 34, 34]",
            "pass": bundle.x.shape == (9000, 34, 34),
        },
        {
            "test": "Y_shape_150x60_by_34_by_1",
            "observed": str(list(bundle.y.shape)),
            "expected": "[9000, 34, 1]",
            "pass": bundle.y.shape == (9000, 34, 1),
        },
        {
            "test": "phases_0_to_20_have_34_valid_positions",
            "observed": str(sorted(set(phase_lengths[p] for p in range(21)))),
            "expected": "[34]",
            "pass": all(phase_lengths[p] == 34 for p in range(21)),
        },
        {
            "test": "phases_21_to_59_have_33_valid_positions",
            "observed": str(sorted(set(phase_lengths[p] for p in range(21, 60)))),
            "expected": "[33]",
            "pass": all(phase_lengths[p] == 33 for p in range(21, 60)),
        },
        {
            "test": "padding_targets_are_zero_and_excluded",
            "observed": str(float(np.max(np.abs(bundle.y[~bundle.mask])))),
            "expected": "0.0",
            "pass": bool(np.all(bundle.y[~bundle.mask] == 0.0)),
        },
    ]
    frame = pd.DataFrame(tests)
    frame.to_csv(ARTIFACTS / "shape_mask_test_report.csv", index=False)
    if not frame["pass"].all():
        raise RuntimeError("Shape/mask unit test failed")
    return frame


def smoke_training(config: dict, bundle, device: torch.device) -> pd.DataFrame:
    cases = bundle.development_cases
    train_cases, validation_cases = cases[:8], cases[8:11]
    scalers = fit_scalers(bundle, train_cases)
    train = prepare_arrays(bundle, train_cases, scalers)
    validation = prepare_arrays(bundle, validation_cases, scalers)
    rows = []
    for model_name in ("lstm", "tcn"):
        result = train_deep_once(
            model_name=model_name,
            candidate=config["models"][model_name]["candidates"][0],
            train=train,
            validation=validation,
            validation_scalers=scalers,
            metadata=bundle.metadata,
            config=config,
            output_dir=ARTIFACTS / "smoke_training" / model_name,
            device=device,
            seed=42,
            epoch_limit=3,
            early_stopping=False,
        )
        rows.append(result)
    frame = pd.DataFrame(rows)
    frame.to_csv(ARTIFACTS / "smoke_training_summary.csv", index=False)
    return frame


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    config = load_config()
    device = choose_device()
    print(f"[model checks] device={device}", flush=True)
    bundle = build_dataset(config, include_final=False)
    save_contract(bundle, config, ARTIFACTS)
    cache_dataset(bundle, ARTIFACTS / "development_sequences.npz")
    shape_mask_tests(bundle)
    capacity_table(config)
    causality_tests(config, device)
    smoke_training(config, bundle, device)
    print("[model checks] PASS", flush=True)


if __name__ == "__main__":
    main()

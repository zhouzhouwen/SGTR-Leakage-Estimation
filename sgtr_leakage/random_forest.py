"""Random-forest baseline with one forest for each sequence position."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from .config import stable_digest
from .data import PreparedArrays
from .paths import CONFIGS


@dataclass
class PrefixRandomForestModel:
    """One strictly causal random forest for each of the 34 output positions."""

    models: list[RandomForestRegressor]
    candidate: dict[str, Any]
    seed: int


def load_random_forest_config(path: Path | None = None) -> dict[str, Any]:
    config_path = (path or CONFIGS / "random_forest.json").expanduser().resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("format_version") != 1:
        raise ValueError(f"Unsupported random-forest configuration: {config_path}")
    if config.get("model") != "random_forest":
        raise ValueError("Random-forest configuration has the wrong model identifier")
    candidates = config.get("candidates", [])
    if not 6 <= len(candidates) <= 12:
        raise ValueError("Random forest requires 6-12 representative candidates")
    if int(config["selection_seed"]) != 42:
        raise ValueError("Random-forest selection must use seed 42")
    if list(config["stability_seeds"]) != [42, 43, 44]:
        raise ValueError("Random-forest stability seeds must be [42, 43, 44]")
    for candidate in candidates:
        required = {
            "n_estimators",
            "max_depth",
            "min_samples_leaf",
            "max_features",
            "max_samples",
        }
        if set(candidate) != required:
            raise ValueError(f"Invalid random-forest candidate keys: {candidate}")
        if int(candidate["n_estimators"]) < 50:
            raise ValueError("Random forest candidates require at least 50 trees")
        if not 0.0 < float(candidate["max_samples"]) <= 1.0:
            raise ValueError("Random-forest max_samples must be in (0, 1]")
    config["_path"] = str(config_path)
    config["_digest"] = stable_digest(
        {key: value for key, value in config.items() if not key.startswith("_")}
    )
    return config


def _active(arrays: PreparedArrays, position: int) -> np.ndarray:
    return np.flatnonzero(arrays.lengths > position)


def _prefix_matrix(
    arrays: PreparedArrays, rows: np.ndarray, position: int
) -> np.ndarray:
    return np.ascontiguousarray(
        arrays.x[rows, : position + 1].reshape(len(rows), -1),
        dtype=np.float32,
    )


def fit_prefix_random_forest(
    arrays: PreparedArrays,
    candidate: Mapping[str, Any],
    *,
    seed: int,
    n_jobs: int,
) -> PrefixRandomForestModel:
    models: list[RandomForestRegressor] = []
    for position in range(arrays.x.shape[1]):
        rows = _active(arrays, position)
        x = _prefix_matrix(arrays, rows, position)
        y = arrays.y[rows, position, 0].astype(np.float32, copy=False)
        model = RandomForestRegressor(
            n_estimators=int(candidate["n_estimators"]),
            criterion="squared_error",
            max_depth=(
                None
                if candidate["max_depth"] is None
                else int(candidate["max_depth"])
            ),
            min_samples_leaf=int(candidate["min_samples_leaf"]),
            max_features=candidate["max_features"],
            bootstrap=True,
            max_samples=float(candidate["max_samples"]),
            random_state=int(seed) + 1009 * position,
            n_jobs=int(n_jobs),
        )
        model.fit(x, y)
        models.append(model)
    return PrefixRandomForestModel(
        models=models,
        candidate=dict(candidate),
        seed=int(seed),
    )


def predict_prefix_random_forest(
    model: PrefixRandomForestModel, arrays: PreparedArrays
) -> np.ndarray:
    if len(model.models) != arrays.x.shape[1]:
        raise ValueError("Random forest does not contain one model per time position")
    prediction = np.zeros_like(arrays.y, dtype=np.float32)
    for position, submodel in enumerate(model.models):
        rows = _active(arrays, position)
        x = _prefix_matrix(arrays, rows, position)
        prediction[rows, position, 0] = submodel.predict(x).astype(np.float32)
    return prediction


def random_forest_complexity(
    model: PrefixRandomForestModel,
) -> dict[str, int]:
    trees = [tree for forest in model.models for tree in forest.estimators_]
    return {
        "prefix_models": len(model.models),
        "total_trees": len(trees),
        "total_tree_nodes": int(sum(tree.tree_.node_count for tree in trees)),
        "total_tree_leaves": int(sum(tree.tree_.n_leaves for tree in trees)),
    }

"""k-nearest-neighbour baseline with one estimator for each sequence position."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial.distance import cdist

from .data import PreparedArrays


@dataclass
class PrefixKNNModel:
    x: np.ndarray
    y: np.ndarray
    lengths: np.ndarray
    candidate: dict[str, Any]
    block_size: int


def fit_prefix_knn(
    arrays: PreparedArrays, candidate: Mapping[str, Any], block_size: int
) -> PrefixKNNModel:
    return PrefixKNNModel(
        x=arrays.x.astype(np.float32, copy=True),
        y=arrays.y.astype(np.float32, copy=True),
        lengths=arrays.lengths.copy(),
        candidate=dict(candidate),
        block_size=int(block_size),
    )


def _weighted_neighbor_mean(
    distances: np.ndarray,
    targets: np.ndarray,
    n_neighbors: int,
    weights: str,
) -> np.ndarray:
    k = min(int(n_neighbors), distances.shape[1])
    nearest = np.argpartition(distances, kth=k - 1, axis=1)[:, :k]
    d = np.take_along_axis(distances, nearest, axis=1)
    y = targets[nearest]
    if weights == "uniform":
        return y.mean(axis=1)
    zero = d <= 1e-12
    has_zero = zero.any(axis=1)
    weight = 1.0 / np.maximum(d, 1e-12)
    weight[has_zero] = zero[has_zero].astype(np.float64)
    return (weight * y).sum(axis=1) / weight.sum(axis=1)


def _predict_knn_metric(
    train_x: np.ndarray,
    train_y: np.ndarray,
    train_lengths: np.ndarray,
    evaluation: PreparedArrays,
    candidates: Sequence[Mapping[str, Any]],
    metric: str,
    block_size: int,
    outputs: dict[int, np.ndarray],
) -> None:
    candidate_indices = [
        index for index, candidate in enumerate(candidates) if candidate["metric"] == metric
    ]
    if not candidate_indices:
        return
    for start in range(0, len(evaluation.x), block_size):
        stop = min(start + block_size, len(evaluation.x))
        block_rows = np.arange(start, stop)
        block_lengths = evaluation.lengths[block_rows]
        cumulative: np.ndarray | None = None
        previous_train_rows: np.ndarray | None = None
        for position in range(evaluation.x.shape[1]):
            eval_local = np.flatnonzero(block_lengths > position)
            if not eval_local.size:
                continue
            train_rows = np.flatnonzero(train_lengths > position)
            if previous_train_rows is None or not np.array_equal(
                train_rows, previous_train_rows
            ):
                cumulative = np.zeros((len(block_rows), len(train_rows)), dtype=np.float64)
                for earlier in range(position):
                    distance_name = "sqeuclidean" if metric == "euclidean" else "cityblock"
                    cumulative += cdist(
                        evaluation.x[block_rows, earlier],
                        train_x[train_rows, earlier],
                        metric=distance_name,
                    )
            distance_name = "sqeuclidean" if metric == "euclidean" else "cityblock"
            cumulative += cdist(
                evaluation.x[block_rows, position],
                train_x[train_rows, position],
                metric=distance_name,
            )
            previous_train_rows = train_rows
            distances = cumulative[eval_local]
            if metric == "euclidean":
                distances = np.sqrt(np.maximum(distances, 0.0))
            targets = train_y[train_rows, position, 0]
            absolute_rows = block_rows[eval_local]
            for candidate_index in candidate_indices:
                candidate = candidates[candidate_index]
                outputs[candidate_index][absolute_rows, position, 0] = (
                    _weighted_neighbor_mean(
                        distances,
                        targets,
                        int(candidate["n_neighbors"]),
                        str(candidate["weights"]),
                    )
                ).astype(np.float32)


def predict_knn_candidates(
    train: PreparedArrays,
    evaluation: PreparedArrays,
    candidates: Sequence[Mapping[str, Any]],
    block_size: int,
) -> dict[int, np.ndarray]:
    outputs = {
        index: np.zeros_like(evaluation.y, dtype=np.float32)
        for index in range(len(candidates))
    }
    for metric in sorted({str(candidate["metric"]) for candidate in candidates}):
        _predict_knn_metric(
            train.x,
            train.y,
            train.lengths,
            evaluation,
            candidates,
            metric,
            block_size,
            outputs,
        )
    return outputs


def predict_prefix_knn(
    model: PrefixKNNModel, evaluation: PreparedArrays
) -> np.ndarray:
    outputs = {0: np.zeros_like(evaluation.y, dtype=np.float32)}
    _predict_knn_metric(
        model.x,
        model.y,
        model.lengths,
        evaluation,
        [model.candidate],
        str(model.candidate["metric"]),
        model.block_size,
        outputs,
    )
    return outputs[0]

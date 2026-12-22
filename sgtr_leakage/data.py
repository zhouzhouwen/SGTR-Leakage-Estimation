"""Simulated transients: reading, target integration, event times, phase-shifted sequences, folds and scaling."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from .config import atomic_json, config_digest, stable_digest


GRID_RE = re.compile(
    r"grape-sgtr-(?P<location>[iot])_(?P<isolation>0[1-5])(?P<relief>0[6-9]|10)_(?P<state>[be])"
)
OFFGRID_RE = re.compile(
    r"grape-sgtr-(?P<location>[iot])_(?P<isolation>\d{3})(?P<relief>\d{3})_(?P<state>[be])"
)
LOCATION = {"i": "inlet", "o": "outlet", "t": "top"}
LOCATION_INDEX = {"i": 0, "o": 1, "t": 2}
STATE = {"b": "BOC", "e": "EOC"}
STATE_INDEX = {"b": 0, "e": 1}


@dataclass(frozen=True)
class CaseMetadata:
    case_id: str
    path: str
    split: str
    outer_fold: int | None
    location: str
    isolation_delay_min: float
    relief_delay_min: float
    core_state: str
    reactor_trip_time_s: int
    isolation_time_s: int
    relief_time_s: int
    final_mass_kg: float


@dataclass
class DatasetBundle:
    x: np.ndarray
    y: np.ndarray
    mask: np.ndarray
    time_s: np.ndarray
    case_ids: np.ndarray
    phases: np.ndarray
    feature_names: list[str]
    metadata: dict[str, CaseMetadata]
    fingerprint: str

    def indices(self, selected_cases: Iterable[str]) -> np.ndarray:
        selected = set(selected_cases)
        return np.flatnonzero(np.isin(self.case_ids, list(selected)))

    @property
    def development_cases(self) -> list[str]:
        return sorted(
            case_id
            for case_id, meta in self.metadata.items()
            if meta.split == "development_grid"
        )


@dataclass(frozen=True)
class Scalers:
    x_min: np.ndarray
    x_range: np.ndarray
    y_scale: float

    def transform_x(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.x_min) / self.x_range).astype(np.float32)

    def transform_y(self, y: np.ndarray) -> np.ndarray:
        return (y / self.y_scale).astype(np.float32)

    def inverse_y(self, y: np.ndarray) -> np.ndarray:
        return np.asarray(y, dtype=np.float64) * self.y_scale

    def to_dict(self) -> dict[str, Any]:
        return {
            "x_min": self.x_min.tolist(),
            "x_range": self.x_range.tolist(),
            "y_scale": self.y_scale,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Scalers":
        return cls(
            x_min=np.asarray(value["x_min"], dtype=np.float32),
            x_range=np.asarray(value["x_range"], dtype=np.float32),
            y_scale=float(value["y_scale"]),
        )


@dataclass
class PreparedArrays:
    x: np.ndarray
    y: np.ndarray
    mask: np.ndarray
    lengths: np.ndarray
    time_s: np.ndarray
    case_ids: np.ndarray
    phases: np.ndarray


def load_schema(path: Path) -> tuple[list[str], list[str], list[int]]:
    labels: list[str] = []
    variable_types: list[str] = []
    variable_ids: list[int] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if "*" not in line:
            continue
        prefix, suffix = line.split("*", 1)
        label = suffix.strip()
        if not label:
            continue
        tokens = prefix.split()
        labels.append(label)
        variable_types.append(tokens[0])
        variable_ids.append(int(tokens[-1]))
    if not labels or len(labels) != len(set(labels)):
        raise ValueError(f"Invalid SPDS schema: {path}")
    return labels, variable_types, variable_ids


def parse_case_id(case_id: str, final_cases: set[str]) -> dict[str, Any]:
    match = GRID_RE.fullmatch(case_id)
    split = "development_grid"
    scale = 1.0
    if match is None:
        match = OFFGRID_RE.fullmatch(case_id)
        split = "prespecified_offgrid_final_test"
        scale = 0.1
    if match is None:
        raise ValueError(f"Unrecognized case identifier: {case_id}")
    if (case_id in final_cases) != (split == "prespecified_offgrid_final_test"):
        raise ValueError(f"Case/split mismatch for {case_id}")
    fields = match.groupdict()
    isolation = float(int(fields["isolation"]) * scale)
    relief = float(int(fields["relief"]) * scale)
    fold = None
    if split == "development_grid":
        iso_index = int(round(isolation)) - 1
        relief_index = int(round(relief)) - 6
        fold = (
            iso_index
            + relief_index
            + LOCATION_INDEX[fields["location"]]
            + STATE_INDEX[fields["state"]]
        ) % 5
    return {
        "split": split,
        "outer_fold": fold,
        "location": LOCATION[fields["location"]],
        "isolation_delay_min": isolation,
        "relief_delay_min": relief,
        "core_state": STATE[fields["state"]],
    }


def case_id_from_path(path: Path) -> str:
    suffix = ".spds.prn"
    if not path.name.endswith(suffix):
        raise ValueError(path)
    return path.name[: -len(suffix)]


def first_threshold(values: np.ndarray, threshold: float = 0.5) -> int:
    indices = np.flatnonzero(values >= threshold)
    if not indices.size:
        raise ValueError("Expected a threshold crossing")
    return int(indices[0])


def first_change(values: np.ndarray, tolerance: float = 1e-8) -> int:
    indices = np.flatnonzero(np.abs(values - values[0]) > tolerance)
    if not indices.size:
        raise ValueError("Expected a signal change")
    return int(indices[0])


def apply_transform(values: np.ndarray, transform: str | None) -> np.ndarray:
    if transform in (None, "identity"):
        return values.astype(np.float64, copy=True)
    if transform == "change_indicator":
        return (np.abs(values - values[0]) > 1e-8).astype(np.float64)
    raise ValueError(f"Unsupported transform: {transform}")


def build_phase_sequences(
    x_full: np.ndarray,
    y_full: np.ndarray,
    sequence_length: int = 34,
    sample_period_s: int = 60,
    n_phases: int = 60,
    max_time_s: int = 2000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_rows: list[np.ndarray] = []
    y_rows: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    times: list[np.ndarray] = []
    for phase in range(n_phases):
        indices = np.arange(phase, max_time_s + 1, sample_period_s, dtype=np.int32)
        indices = indices[:sequence_length]
        padding = sequence_length - len(indices)
        x_rows.append(
            np.concatenate(
                [np.repeat(x_full[0:1], padding, axis=0), x_full[indices]], axis=0
            )
        )
        y_rows.append(
            np.concatenate(
                [np.zeros((padding, 1), dtype=np.float64), y_full[indices, None]],
                axis=0,
            )
        )
        masks.append(
            np.concatenate(
                [np.zeros(padding, dtype=bool), np.ones(len(indices), dtype=bool)]
            )
        )
        times.append(
            np.concatenate(
                [np.full(padding, -1, dtype=np.int32), indices.astype(np.int32)]
            )
        )
    return (
        np.asarray(x_rows, dtype=np.float32),
        np.asarray(y_rows, dtype=np.float32),
        np.asarray(masks, dtype=bool),
        np.asarray(times, dtype=np.int32),
        np.arange(n_phases, dtype=np.int16),
    )


def _fingerprint(paths: list[Path], schema_path: Path, config: Mapping[str, Any]) -> str:
    hasher = hashlib.sha256()
    for path in [schema_path, *paths]:
        hasher.update(path.name.encode())
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                hasher.update(chunk)
    hasher.update(config_digest(config).encode())
    return hasher.hexdigest()


def discover_cases(config: Mapping[str, Any]) -> tuple[list[Path], list[Path]]:
    data_dir = Path(config["project"]["data_dir"])
    final_cases = set(config["project"]["final_test_cases"])
    development: list[Path] = []
    final: list[Path] = []
    for path in sorted(data_dir.glob(config["dataset"]["file_pattern"])):
        if path.name.startswith("._"):
            continue
        case_id = case_id_from_path(path)
        parsed = parse_case_id(case_id, final_cases)
        (development if parsed["split"] == "development_grid" else final).append(path)
    if len(development) != config["dataset"]["expected_development_cases"]:
        raise ValueError(f"Expected 150 development cases, found {len(development)}")
    if len(final) != config["dataset"]["expected_final_cases"]:
        raise ValueError(f"Expected 3 final cases, found {len(final)}")
    if {case_id_from_path(path) for path in final} != final_cases:
        raise ValueError("Final-case files differ from the frozen three-case list")
    return development, final


def build_dataset(
    config: Mapping[str, Any],
    *,
    include_final: bool = False,
) -> DatasetBundle:
    """Build the phase-shifted sequences; include_final=True is only for the one-time final test."""
    development_paths, final_paths = discover_cases(config)
    if include_final is False:
        selected_paths = development_paths
    else:
        selected_paths = development_paths + final_paths
    schema_path = Path(config["project"]["data_dir"]) / config["dataset"]["spds_definition"]
    labels, expected_types, expected_ids = load_schema(schema_path)
    dataset = config["dataset"]
    features = list(dataset["input_features"])
    break_features = list(dataset["break_flow_features"])
    if set(labels) != set(features + break_features):
        raise ValueError("Configured variables do not exactly match spds.plt")
    transforms = dataset.get("feature_transforms", {})
    final_cases = set(config["project"]["final_test_cases"])
    x_all: list[np.ndarray] = []
    y_all: list[np.ndarray] = []
    mask_all: list[np.ndarray] = []
    time_all: list[np.ndarray] = []
    phase_all: list[np.ndarray] = []
    sequence_cases: list[str] = []
    metadata: dict[str, CaseMetadata] = {}
    expected_time = np.arange(dataset["expected_rows_per_case"], dtype=np.float64)

    for path in selected_paths:
        case_id = case_id_from_path(path)
        parsed = parse_case_id(case_id, final_cases)
        with path.open("r", encoding="utf-8") as handle:
            observed_types = handle.readline().split()[1:]
            observed_ids = [int(value) for value in handle.readline().split()[1:]]
        if observed_types != expected_types or observed_ids != expected_ids:
            raise ValueError(f"Header/schema mismatch: {path.name}")
        raw = np.loadtxt(path, skiprows=2, dtype=np.float64)
        expected_shape = (dataset["expected_rows_per_case"], len(labels) + 1)
        if raw.shape != expected_shape or not np.isfinite(raw).all():
            raise ValueError(f"Invalid numerical table: {path.name} {raw.shape}")
        if not np.array_equal(raw[:, 0], expected_time):
            raise ValueError(f"Time column is not exact 0..2000 s: {path.name}")
        frame = {name: raw[:, i + 1] for i, name in enumerate(labels)}
        components = np.stack([frame[name] for name in break_features], axis=1)
        gross_rate = np.clip(components, 0.0, None).sum(axis=1)
        dt = np.diff(raw[:, 0], prepend=raw[0, 0])
        cumulative_mass = np.cumsum(gross_rate * dt)
        if np.any(np.diff(cumulative_mass) < -1e-8):
            raise ValueError(f"Non-monotone target: {path.name}")
        x_full = np.stack(
            [apply_transform(frame[name], transforms.get(name)) for name in features],
            axis=1,
        )
        trip = first_threshold(frame["reactor trip"])
        isolation = first_change(frame["a-MSIV"])
        relief = first_threshold(frame["b-MSRV"])
        expected_isolation = trip + round(parsed["isolation_delay_min"] * 60)
        expected_relief = trip + round(parsed["relief_delay_min"] * 60)
        if abs(isolation - expected_isolation) > 1:
            raise ValueError(f"Isolation timing mismatch: {case_id}")
        if abs(relief - expected_relief) > 1:
            raise ValueError(f"Relief timing mismatch: {case_id}")
        built = build_phase_sequences(
            x_full,
            cumulative_mass,
            sequence_length=dataset["sequence_length"],
            sample_period_s=dataset["sample_period_s"],
            n_phases=dataset["n_phases"],
            max_time_s=dataset["max_time_s"],
        )
        x_case, y_case, mask_case, time_case, phase_case = built
        x_all.append(x_case)
        y_all.append(y_case)
        mask_all.append(mask_case)
        time_all.append(time_case)
        phase_all.append(phase_case)
        sequence_cases.extend([case_id] * dataset["n_phases"])
        metadata[case_id] = CaseMetadata(
            case_id=case_id,
            path=str(path.resolve()),
            split=parsed["split"],
            outer_fold=parsed["outer_fold"],
            location=parsed["location"],
            isolation_delay_min=parsed["isolation_delay_min"],
            relief_delay_min=parsed["relief_delay_min"],
            core_state=parsed["core_state"],
            reactor_trip_time_s=trip,
            isolation_time_s=isolation,
            relief_time_s=relief,
            final_mass_kg=float(cumulative_mass[-1]),
        )

    bundle = DatasetBundle(
        x=np.concatenate(x_all),
        y=np.concatenate(y_all),
        mask=np.concatenate(mask_all),
        time_s=np.concatenate(time_all),
        case_ids=np.asarray(sequence_cases),
        phases=np.concatenate(phase_all),
        feature_names=features,
        metadata=metadata,
        fingerprint=_fingerprint(selected_paths, schema_path, config),
    )
    validate_bundle(bundle, config, include_final=include_final)
    return bundle


def validate_bundle(
    bundle: DatasetBundle,
    config: Mapping[str, Any],
    *,
    include_final: bool,
) -> None:
    development = [
        meta for meta in bundle.metadata.values() if meta.split == "development_grid"
    ]
    final = [
        meta
        for meta in bundle.metadata.values()
        if meta.split == "prespecified_offgrid_final_test"
    ]
    if len(development) != 150 or len(final) != (3 if include_final else 0):
        raise ValueError("Dataset split count failed")
    observed = Counter(
        (
            meta.location,
            meta.isolation_delay_min,
            meta.relief_delay_min,
            meta.core_state,
        )
        for meta in development
    )
    expected = {
        (location, float(isolation), float(relief), state)
        for location in ("inlet", "outlet", "top")
        for isolation in range(1, 6)
        for relief in range(6, 11)
        for state in ("BOC", "EOC")
    }
    if set(observed) != expected or set(observed.values()) != {1}:
        raise ValueError("Development cases are not the exact 3x5x5x2 grid")
    fold_counts = Counter(meta.outer_fold for meta in development)
    if fold_counts != Counter({fold: 30 for fold in range(5)}):
        raise ValueError(f"Unbalanced fixed folds: {fold_counts}")
    for fold in range(5):
        rows = [meta for meta in development if meta.outer_fold == fold]
        if Counter(row.location for row in rows) != Counter(
            {"inlet": 10, "outlet": 10, "top": 10}
        ):
            raise ValueError(f"Location imbalance in fold {fold}")
        if Counter(row.core_state for row in rows) != Counter({"BOC": 15, "EOC": 15}):
            raise ValueError(f"State imbalance in fold {fold}")
        if set(Counter(row.isolation_delay_min for row in rows).values()) != {6}:
            raise ValueError(f"Isolation imbalance in fold {fold}")
        if set(Counter(row.relief_delay_min for row in rows).values()) != {6}:
            raise ValueError(f"Relief imbalance in fold {fold}")
    n_cases = 153 if include_final else 150
    if bundle.x.shape != (n_cases * 60, 34, 34):
        raise ValueError(f"Unexpected X shape: {bundle.x.shape}")
    if bundle.y.shape != (n_cases * 60, 34, 1):
        raise ValueError(f"Unexpected Y shape: {bundle.y.shape}")
    if not np.all(bundle.mask.sum(axis=1) >= 33):
        raise ValueError("Every phase must contain 33 or 34 valid positions")


def save_contract(bundle: DatasetBundle, config: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for meta in sorted(bundle.metadata.values(), key=lambda item: item.case_id):
        rows.append(asdict(meta))
    import pandas as pd

    pd.DataFrame(rows).to_csv(output_dir / "fold_manifest.csv", index=False)
    contract = {
        "x_shape": list(bundle.x.shape),
        "y_shape": list(bundle.y.shape),
        "mask_shape": list(bundle.mask.shape),
        "n_physical_cases": len(bundle.metadata),
        "n_phase_sequences_per_case": 60,
        "n_independent_development_cases": 150,
        "feature_names": bundle.feature_names,
        "dataset_fingerprint": bundle.fingerprint,
        "config_digest": config_digest(config),
        "fold_manifest_digest": stable_digest(
            {case_id: meta.outer_fold for case_id, meta in bundle.metadata.items()}
        ),
        "final_test_accessed": any(
            meta.split == "prespecified_offgrid_final_test"
            for meta in bundle.metadata.values()
        ),
    }
    atomic_json(output_dir / "data_contract.json", contract)


def case_sets_for_fold(
    bundle: DatasetBundle, outer_fold: int, config: Mapping[str, Any]
) -> tuple[list[str], list[str], list[str]]:
    inner_fold = (
        outer_fold + int(config["split"]["inner_validation_offset"])
    ) % int(config["split"]["n_folds"])
    inner_train = sorted(
        case_id
        for case_id, meta in bundle.metadata.items()
        if meta.split == "development_grid"
        and meta.outer_fold not in {outer_fold, inner_fold}
    )
    inner_validation = sorted(
        case_id
        for case_id, meta in bundle.metadata.items()
        if meta.split == "development_grid" and meta.outer_fold == inner_fold
    )
    outer_evaluation = sorted(
        case_id
        for case_id, meta in bundle.metadata.items()
        if meta.split == "development_grid" and meta.outer_fold == outer_fold
    )
    if tuple(map(len, (inner_train, inner_validation, outer_evaluation))) != (
        90,
        30,
        30,
    ):
        raise ValueError("The fixed nested split is not 90/30/30")
    return inner_train, inner_validation, outer_evaluation


def fit_scalers(bundle: DatasetBundle, selected_cases: Iterable[str]) -> Scalers:
    indices = bundle.indices(selected_cases)
    valid = bundle.mask[indices]
    values = bundle.x[indices][valid]
    x_min = values.min(axis=0)
    x_max = values.max(axis=0)
    x_range = x_max - x_min
    x_range[x_range < 1e-12] = 1.0
    y_scale = float(bundle.y[indices][valid].max())
    if not np.isfinite(y_scale) or y_scale <= 0:
        raise ValueError("Invalid training-target scale")
    return Scalers(x_min=x_min.astype(np.float32), x_range=x_range.astype(np.float32), y_scale=y_scale)


def compact_left_padding(
    x: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    time_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_compact = np.zeros_like(x)
    y_compact = np.zeros_like(y)
    mask_compact = np.zeros_like(mask)
    time_compact = np.full_like(time_s, -1)
    lengths = mask.sum(axis=1).astype(np.int16)
    for row, length in enumerate(lengths):
        source = np.flatnonzero(mask[row])
        x_compact[row, :length] = x[row, source]
        y_compact[row, :length] = y[row, source]
        mask_compact[row, :length] = True
        time_compact[row, :length] = time_s[row, source]
    return x_compact, y_compact, mask_compact, time_compact, lengths


def prepare_arrays(
    bundle: DatasetBundle, selected_cases: Iterable[str], scalers: Scalers
) -> PreparedArrays:
    indices = bundle.indices(selected_cases)
    x = scalers.transform_x(bundle.x[indices])
    y = scalers.transform_y(bundle.y[indices])
    x, y, mask, time_s, lengths = compact_left_padding(
        x, y, bundle.mask[indices], bundle.time_s[indices]
    )
    return PreparedArrays(
        x=x,
        y=y,
        mask=mask,
        lengths=lengths,
        time_s=time_s,
        case_ids=bundle.case_ids[indices],
        phases=bundle.phases[indices],
    )


def restore_left_padding(
    compact_prediction: np.ndarray, original_mask: np.ndarray
) -> np.ndarray:
    restored = np.zeros((*original_mask.shape, 1), dtype=np.float32)
    for row, mask in enumerate(original_mask):
        valid = np.flatnonzero(mask)
        restored[row, valid, 0] = compact_prediction[row, : len(valid), 0]
    return restored


def cache_dataset(bundle: DatasetBundle, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {key: asdict(value) for key, value in bundle.metadata.items()}
    np.savez_compressed(
        path,
        x=bundle.x,
        y=bundle.y,
        mask=bundle.mask,
        time_s=bundle.time_s,
        case_ids=bundle.case_ids,
        phases=bundle.phases,
        feature_names=np.asarray(bundle.feature_names),
        metadata=np.asarray(json.dumps(metadata)),
        fingerprint=np.asarray(bundle.fingerprint),
    )


def load_cached_dataset(path: Path, config: Mapping[str, Any]) -> DatasetBundle:
    values = np.load(path, allow_pickle=False)
    raw_metadata = json.loads(str(values["metadata"]))
    bundle = DatasetBundle(
        x=values["x"],
        y=values["y"],
        mask=values["mask"],
        time_s=values["time_s"],
        case_ids=values["case_ids"],
        phases=values["phases"],
        feature_names=values["feature_names"].tolist(),
        metadata={key: CaseMetadata(**value) for key, value in raw_metadata.items()},
        fingerprint=str(values["fingerprint"]),
    )
    validate_bundle(bundle, config, include_final=False)
    return bundle

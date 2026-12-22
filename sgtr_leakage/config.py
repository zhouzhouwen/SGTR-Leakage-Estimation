"""Experiment configuration and its checks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from .paths import CONFIGS, DATA, ROOT


def project_root() -> Path:
    return ROOT


def load_config(path: Path | None = None) -> dict[str, Any]:
    path = (path or CONFIGS / "experiment.json").expanduser().resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("format_version") != 1:
        raise ValueError(f"Unsupported configuration format: {path}")
    config["project"]["data_dir"] = str(DATA.resolve())
    config["_path"] = str(path)
    validate_config(config)
    return config


def validate_config(config: Mapping[str, Any]) -> None:
    dataset = config["dataset"]
    if len(dataset["input_features"]) != 34:
        raise ValueError("Exactly 34 SPDS input channels are required")
    if len(set(dataset["input_features"])) != 34:
        raise ValueError("SPDS input channel names must be unique")
    if len(dataset["break_flow_features"]) != 3:
        raise ValueError("Exactly three break-flow components are required")
    if dataset["sequence_length"] != 34 or dataset["n_phases"] != 60:
        raise ValueError("The frozen task requires 34 positions and 60 phases")
    if config["split"]["n_folds"] != 5:
        raise ValueError("The frozen protocol requires five outer folds")
    if config["training"]["selection_seed"] != 42:
        raise ValueError("Hyperparameter selection must use seed 42")
    if config["training"]["max_epochs"] != 300:
        raise ValueError("The registered maximum is 300 epochs")
    if config["training"]["patience"] != 15:
        raise ValueError("The registered early-stopping patience is 15")
    if len(config["models"]["lstm"]["candidates"]) not in range(12, 17):
        raise ValueError("LSTM requires 12-16 representative candidates")
    if len(config["models"]["tcn"]["candidates"]) not in range(12, 17):
        raise ValueError("TCN requires 12-16 representative candidates")
    if len(config["models"]["knn"]["candidates"]) > 12:
        raise ValueError("kNN search is capped at 12 registered candidates")
    final_cases = config["project"]["final_test_cases"]
    if len(final_cases) != 3 or len(set(final_cases)) != 3:
        raise ValueError("Exactly three prespecified final test cases are required")


def stable_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()
    return hashlib.sha256(payload).hexdigest()


def config_digest(config: Mapping[str, Any]) -> str:
    clean = {key: value for key, value in config.items() if not str(key).startswith("_")}
    return stable_digest(clean)


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)

#!/usr/bin/env python3
"""Nested five-fold selection and refits of the LSTM, TCN, kNN and random forest (development cases only)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sgtr_leakage.config import load_config
from sgtr_leakage.data import build_dataset, save_contract
from sgtr_leakage.engine import MODEL_NAMES, choose_device, run_outer_fold
from sgtr_leakage.paths import CROSS_VALIDATION


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Nested five-fold training of the four models")
    parser.add_argument(
        "--models",
        default=",".join(MODEL_NAMES),
        help="Comma-separated subset of lstm,tcn,knn,random_forest",
    )
    parser.add_argument(
        "--folds", default="0,1,2,3,4", help="Comma-separated outer folds"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    models = [value.strip() for value in args.models.split(",") if value.strip()]
    folds = [int(value) for value in args.folds.split(",") if value.strip()]
    if any(model not in MODEL_NAMES for model in models):
        raise ValueError(f"Unknown model subset: {models}")
    if any(fold not in range(5) for fold in folds):
        raise ValueError(f"Invalid fold subset: {folds}")
    config = load_config()
    device = choose_device()
    artifacts_root = CROSS_VALIDATION / "artifacts"
    print(f"[train] device={device}; models={models}; folds={folds}", flush=True)
    bundle = build_dataset(config, include_final=False)
    save_contract(bundle, config, artifacts_root)
    for fold in folds:
        run_outer_fold(
            outer_fold=fold,
            models=models,
            bundle=bundle,
            config=config,
            output_root=artifacts_root,
            device=device,
        )
    print("[train] requested folds complete", flush=True)


if __name__ == "__main__":
    main()

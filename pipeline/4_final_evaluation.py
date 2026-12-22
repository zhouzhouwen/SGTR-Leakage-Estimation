#!/usr/bin/env python3
"""Error envelope, signal associations, permutation importance and the one-time final test.

--mode freeze        envelope, monotonicity, frozen configurations and simulator-only associations (default)
--mode permutation   the same plus whole-case permutation importance
--mode final         the same as freeze plus the final refits and the test on the three prespecified cases, which runs only once
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sgtr_leakage.config import atomic_json, load_config
from sgtr_leakage.data import build_dataset
from sgtr_leakage.evaluation import (
    FINAL_UNLOCK_PHRASE,
    freeze_global_configurations,
    load_existing_final_outputs,
    run_final_test_once,
    run_group_permutation,
    run_oof_uncertainty_and_monotonicity,
    run_simulator_data_analysis,
)
from sgtr_leakage.paths import FINAL_EVALUATION


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Uncertainty, interpretation and one-time final test")
    parser.add_argument("--mode", choices=("freeze", "permutation", "final"), default="freeze")
    parser.add_argument("--unlock-final-test", default="", help="Exact phrase required for --mode final")
    parser.add_argument("--permutation-repeats", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config()
    artifacts = FINAL_EVALUATION / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    frozen = freeze_global_configurations(config)
    atomic_json(artifacts / "frozen_configurations.json", frozen)
    run_oof_uncertainty_and_monotonicity(config)
    development = build_dataset(config, include_final=False)
    run_simulator_data_analysis(development)
    if args.mode == "permutation":
        if args.permutation_repeats < 1:
            raise ValueError("--permutation-repeats must be positive")
        run_group_permutation(bundle=development, config=config, repeats=args.permutation_repeats)
    if args.mode == "final":
        if args.unlock_final_test != FINAL_UNLOCK_PHRASE:
            raise RuntimeError("Final-test access denied. Supply the exact phrase.")
        marker = artifacts / "final" / "FINAL_TEST_EXECUTED.json"
        if marker.exists():
            raise RuntimeError(f"Final test marker already exists: {marker}. Refusing access.")
        run_final_test_once(bundle=build_dataset(config, include_final=True), config=config, frozen=frozen)
    else:
        load_existing_final_outputs()
    print(f"[final evaluation] mode={args.mode} complete", flush=True)


if __name__ == "__main__":
    main()

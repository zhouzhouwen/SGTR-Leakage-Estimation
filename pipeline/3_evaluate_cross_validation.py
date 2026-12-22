#!/usr/bin/env python3
"""Out-of-fold metrics of the four models with case-level bootstrap intervals."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sgtr_leakage.config import load_config
from sgtr_leakage.cross_validation import evaluate_cross_validation
from sgtr_leakage.engine import MODEL_NAMES


def main() -> None:
    outputs = evaluate_cross_validation(config=load_config(), models=MODEL_NAMES)
    print(
        f"[cross-validation] {len(outputs['case_metrics'])} rows of out-of-fold case metrics",
        flush=True,
    )


if __name__ == "__main__":
    main()

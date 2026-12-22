"""Folders of the repository. SGTR_DATA and SGTR_OUTPUTS move the data and the outputs to other places."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
DATA = Path(os.environ.get("SGTR_DATA", ROOT / "data")).expanduser()
OUTPUTS = Path(os.environ.get("SGTR_OUTPUTS", ROOT / "outputs")).expanduser()

MODEL_CHECKS = OUTPUTS / "model_checks"              # pipeline/1_check_models.py
CROSS_VALIDATION = OUTPUTS / "cross_validation"      # pipeline/2_train_models.py and 3_evaluate_cross_validation.py
FINAL_EVALUATION = OUTPUTS / "final_evaluation"      # pipeline/4_final_evaluation.py
ANALYSES = OUTPUTS / "analyses"                      # analyses/*.py
FIGURES = OUTPUTS / "figures"                        # analyses/make_figures.py

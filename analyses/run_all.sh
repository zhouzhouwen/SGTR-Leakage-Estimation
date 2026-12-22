#!/usr/bin/env bash
# Run every analysis in order. The pipeline must have been run before (see README.md).
set -euo pipefail
cd "$(dirname "$0")"
python core.py --check-data
python core.py --reproduce-inference
python analysis_early_phase.py
python analysis_robustness.py --workers 1 --chunks 1
python analysis_handover_knn.py --part E1c
python analysis_handover_knn.py --part E2b --workers 1
python core.py --experiment E3 --workers 2 --threads 1 --seeds 42,43,44 --models lstm,random_forest,tcn,knn
python extrapolation_distance.py --workers 2 --threads 1 --seeds 42,43,44 --models lstm,random_forest,tcn,knn
python analysis_envelope.py
python analysis_envelope_online.py
python analysis_mechanism.py
python figure_data.py
python analysis_physics.py
python make_tables.py
python make_figures.py

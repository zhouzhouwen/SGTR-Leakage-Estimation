# SGTR Leakage Estimation

**Causal sequence models for the cumulative leakage in steam generator tube rupture accidents**

Kenji Aragane<sup>1</sup>, Wen Zhou<sup>2,\*</sup>, Takumi Kitao<sup>1</sup>, Masaaki Mori<sup>1</sup>, Shuichiro Miwa<sup>2,\*</sup>

<sup>1</sup> Nuclear Engineering, Ltd. &nbsp; <sup>2</sup> The University of Tokyo &nbsp; <sup>\*</sup> Corresponding authors

This repository contains the source code of the manuscript "Deep Sequence Learning for Cumulative Leakage Estimation in Steam Generator Tube Rupture Accidents".

## Overview

In a steam generator tube rupture (SGTR), primary coolant leaks into the secondary system and can bypass the containment. The code estimates the cumulative leakage up to the current time from 34 signals of the safety parameter display system (SPDS). Every estimate at time *t* uses only the signals up to *t*. Four estimators are trained on simulated transients of a four-loop pressurized water reactor:

- a unidirectional long short-term memory network (LSTM),
- a causal temporal convolutional network (TCN),
- a random forest (RF) with one forest for each sequence position,
- a k-nearest neighbor estimator (kNN) with one estimator for each sequence position.

Two handover estimators combine them. They return the RF or kNN estimate until a fixed delay after the relief-valve opening of the intact steam generator, and the LSTM estimate afterwards.

The evaluation includes:

- nested five-fold validation over 150 transients, with all sequences of one transient in the same fold, and one final test on three off-grid transients,
- errors resolved by time window and accident phase,
- noisy, biased, delayed, and failed signals,
- action delays outside the training range,
- an error envelope that adapts to the observed events, and
- the physical explanation of the model ranking and of the switching delay.

## Repository structure

```
configs/        experiment.json (signals, folds, search space, evaluation), random_forest.json,
                frozen_configurations.json (configurations of the final refits)
sgtr_leakage/   package: data, models, kNN, random forest, training, metrics, evaluation
pipeline/       1_check_models.py               data contract, causality test, short training run
                2_train_models.py               nested five-fold selection and refits
                3_evaluate_cross_validation.py  out-of-fold metrics and bootstrap intervals
                4_final_evaluation.py           error envelope, signal associations, permutation importance, final test
analyses/       analyses, tables, and figures of the paper
```

| Script in `analyses/` | Content | Paper |
|---|---|---|
| `core.py` | shared functions, data checks (G0), reproduction of the saved predictions (G1), refits with a withheld action delay (E3) | Section 3.4, Fig. 14, Table 8 |
| `analysis_early_phase.py` | errors in time windows (E1) and RF-to-LSTM handover (E1b) | Section 3.2, Fig. 9, Table 6 |
| `analysis_robustness.py` | noise, calibration bias, failed and delayed signals (E2) | Section 3.4, Fig. 13 |
| `analysis_handover_knn.py` | kNN-to-LSTM handover, also with degraded signals (E1c, E2b) | Section 3.4, Fig. 13 |
| `extrapolation_distance.py` | relief delays 2 min outside the training range (E3b) | Section 3.4, Fig. 14 |
| `analysis_envelope.py`, `analysis_envelope_online.py` | event-conditioned error envelope (E4) and its online update by adaptive conformal inference (E4b) | Section 3.4, Fig. 15 |
| `analysis_mechanism.py` | error against trajectory divergence and noise, three training seeds (E5) | Section 3.5, Fig. 16 |
| `analysis_physics.py` | pressure equalization, effect of the relief delay, switching delay (E6) | Section 3.5, Fig. 16 |
| `figure_data.py`, `make_tables.py`, `make_figures.py` | source data of the figures, tables, and Figs. 1 and 3–16 | |

## Usage

Python 3.10 or later.

```bash
pip install -r requirements.txt

python pipeline/1_check_models.py
python pipeline/2_train_models.py                 # options: --models lstm,tcn,knn,random_forest --folds 0,1,2,3,4
python pipeline/3_evaluate_cross_validation.py
python pipeline/4_final_evaluation.py --mode permutation
python pipeline/4_final_evaluation.py --mode final --unlock-final-test "<phrase>"
bash analyses/run_all.sh
```

The training uses Apple MPS or CUDA if available and otherwise the CPU. If it is interrupted, the same command continues it and skips the finished parts. The refits with withheld action delays take about 12 h on four CPU cores, and the tests with degraded signals take about 1 h.

The final test runs once and refuses a second execution. Its phrase is defined in `sgtr_leakage/evaluation.py`. The analyses read the saved predictions of this test and never pass the test transients through another model.

The data are read from `data/`, and all outputs are written to `outputs/`. The environment variables `SGTR_DATA` and `SGTR_OUTPUTS` select other folders.

### Data format

`data/` holds one definition file, `spds.plt`, and one table for each transient:

- `spds.plt` has one line for each variable, `<type> <id> * <name>`, for the 34 signals and the three break-flow components listed in `configs/experiment.json`.
- `<case>.spds.prn` has two header lines with the types and ids, followed by 2,001 rows. The first column is the time from 0 to 2,000 s in steps of 1 s. The other columns follow the order of `spds.plt`.
- The cases of the development grid are named `grape-sgtr-<location>_<isolation><relief>_<state>`. The location is `i`, `o`, or `t` (inlet, outlet, or top of the tube). The two action delays after reactor trip are given in minutes with two digits each, and the core state is `b` or `e` (beginning or end of cycle). An example is `grape-sgtr-i_0308_b`. Off-grid cases give the delays with three digits in units of 0.1 min.

## Data availability

The simulated transients, the trained models, and the predictions are not part of this repository. The data are available from Nuclear Engineering, Ltd. upon reasonable request, subject to institutional approval.

## Contact

Wen Zhou (zhouwen@g.ecc.u-tokyo.ac.jp), School of Engineering, The University of Tokyo

#!/usr/bin/env python
"""E3b: relief-delay extrapolation two grid steps (2 min) beyond the training range.

H2: train on relief delays of 6-8 min (90 cases), evaluate on the 30 cases with 10 min.
L2: train on relief delays of 8-10 min (90 cases), evaluate on the 30 cases with 6 min.
The settings are those of E3 (frozen global configurations, fixed epochs, same loss, no retuning). Together with the
interpolation controls (C0-k) and the one-step tests (X1, X2) this gives the error of the same 30 cases when the nearest
training level is 0, 1 or 2 min away. The two-step training sets hold 90 instead of 120 cases.

python extrapolation_distance.py --workers 2 [--wait] [--models lstm,random_forest,knn,tcn] [--seeds 42,43,44]
--wait starts the refits only after all E3 refits have been written.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import core

RULES = {"H2": ([6, 7, 8], [10]), "L2": ([8, 9, 10], [6])}
_split_cases = core.split_cases


def split_cases(ct, split: str):
    if split not in RULES:
        return _split_cases(ct, split)
    dv = core.dev_cases(ct)
    tr, ev = RULES[split]
    return dv[dv.relief_delay_min.isin(tr)].case_id.tolist(), dv[dv.relief_delay_min.isin(ev)].case_id.tolist()


core.split_cases = split_cases     # run_e3_job looks the function up in its module; the spawned workers import this file


def job(split: str, model: str, seed: int, threads: int) -> dict:
    return core.run_e3_job(split, model, seed, threads)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--models", default="lstm,random_forest,knn,tcn")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--wait", action="store_true")
    a = ap.parse_args()
    lp = core.RESULTS / "E3" / "log.txt"
    if a.wait:
        need = [core.RESULTS / "E3" / "predictions" / f"{s}_tcn_seed{k}.json" for s in core.E3_SPLITS for k in (42, 43, 44)]
        core.log(f"E3b: waiting for {sum(not p.exists() for p in need)} E3 refits", lp)
        while not all(p.exists() for p in need):
            time.sleep(20)
    jobs = [(s, m, int(k)) for m in a.models.split(",") for s in RULES for k in (a.seeds.split(",") if m != "knn" else ["42"])]
    core.log(f"E3b: {len(jobs)} jobs, workers={a.workers}, threads={a.threads}", lp)
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn")) as ex:
        for f in as_completed([ex.submit(job, s, m, k, a.threads) for s, m, k in jobs]):
            f.result()
    core.log("E3b: all jobs finished", lp)


if __name__ == "__main__":
    main()

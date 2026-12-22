#!/usr/bin/env python
"""Compact implementation of the pipeline, shared by the analysis scripts.

It holds data reading, target and event times, phase-shifted sequences, splits, scaling, the four models, training,
prediction, reconstruction and metrics. With the saved fold models it reproduces the out-of-fold predictions of the
package sgtr_leakage (--reproduce-inference).

Usage
  python core.py --check-data                 # G0: data checks against the fold manifest
  python core.py --reproduce-inference        # G1: saved fold models, predictions recomputed with this file
  python core.py --rf-repro                   # G1: refit the random forest of the first fold and compare
  python core.py --bench                      # time a few epochs per thread setting
  python core.py --experiment E3 --workers 4 --threads 1     # leave-boundary-level-out refits
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Paths and frozen configuration
# ----------------------------------------------------------------------------

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))        # also needed to unpickle the saved kNN and RF models
from sgtr_leakage.paths import ANALYSES as RESULTS, CONFIGS, CROSS_VALIDATION, DATA, FINAL_EVALUATION, OUTPUTS

MODELS = RESULTS / "models"
CACHE = Path(os.environ.get("SGTR_CACHE", OUTPUTS / "cache"))

CFG = json.loads((CONFIGS / "experiment.json").read_text(encoding="utf-8"))
FEATURES: list[str] = CFG["dataset"]["input_features"]
BREAK: list[str] = CFG["dataset"]["break_flow_features"]
FINAL_CASES = sorted(CFG["project"]["final_test_cases"])
GROUPS: dict[str, list[str]] = CFG["feature_groups"]
DILATIONS = tuple(CFG["models"]["tcn"]["dilations"])
BATCH = int(CFG["training"]["batch_size"])
CLIP = float(CFG["training"]["gradient_clip_norm"])
L, PERIOD, NPH, TMAX = 34, 60, 60, 2000
FROZEN = json.loads((CONFIGS / "frozen_configurations.json").read_text(encoding="utf-8"))
BINARY_SIGNALS = ["reactor trip", "si signal", "PRV open"]

GRID_RE = re.compile(r"grape-sgtr-(?P<loc>[iot])_(?P<iso>0[1-5])(?P<rel>0[6-9]|10)_(?P<st>[be])")
OFF_RE = re.compile(r"grape-sgtr-(?P<loc>[iot])_(?P<iso>\d{3})(?P<rel>\d{3})_(?P<st>[be])")
LOC = {"i": "inlet", "o": "outlet", "t": "top"}
LOC_IDX = {"i": 0, "o": 1, "t": 2}
STATE = {"b": "BOC", "e": "EOC"}
STATE_IDX = {"b": 0, "e": 1}


def log(msg: str, path: Path | None = None) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


# ----------------------------------------------------------------------------
# Data: cases, schema, target, events
# ----------------------------------------------------------------------------

def parse_case(cid: str) -> dict:
    m, split, scale = GRID_RE.fullmatch(cid), "dev", 1.0
    if m is None:
        m, split, scale = OFF_RE.fullmatch(cid), "test", 0.1
    if m is None:
        raise ValueError(cid)
    d = m.groupdict()
    iso, rel = int(d["iso"]) * scale, int(d["rel"]) * scale
    fold = None
    if split == "dev":
        fold = (int(round(iso)) - 1 + int(round(rel)) - 6 + LOC_IDX[d["loc"]] + STATE_IDX[d["st"]]) % 5
    return {"case_id": cid, "split": split, "outer_fold": fold, "location": LOC[d["loc"]],
            "isolation_delay_min": iso, "relief_delay_min": rel, "core_state": STATE[d["st"]]}


def load_schema() -> tuple[list[str], list[str], list[int]]:
    labels, types, ids = [], [], []
    for line in (DATA / "spds.plt").read_text(encoding="utf-8").splitlines():
        if "*" not in line:
            continue
        prefix, suffix = line.split("*", 1)
        label = suffix.strip()
        if not label:
            continue
        tokens = prefix.split()
        labels.append(label)
        types.append(tokens[0])
        ids.append(int(tokens[-1]))
    return labels, types, ids


def _first(values: np.ndarray) -> int:
    idx = np.flatnonzero(values)
    if not idx.size:
        raise ValueError("event not found")
    return int(idx[0])


def load_raw(rebuild: bool = False) -> dict:
    """All 153 cases: x (n,2001,34) float64, Q (n,2001) float64, event times."""
    path = CACHE / "raw_cases.npz"
    if path.exists() and not rebuild:
        z = np.load(path, allow_pickle=False)
        return {k: z[k] for k in z.files}
    labels, types, ids = load_schema()
    files = sorted(p for p in DATA.glob("*.spds.prn") if not p.name.startswith("._"))
    cids, xs, qs, trip, iso, rel = [], [], [], [], [], []
    for p in files:
        cid = p.name[: -len(".spds.prn")]
        with p.open("r", encoding="utf-8") as fh:
            obs_types = fh.readline().split()[1:]
            obs_ids = [int(v) for v in fh.readline().split()[1:]]
        if obs_types != types or obs_ids != ids:
            raise ValueError(f"schema mismatch {cid}")
        raw = np.loadtxt(p, skiprows=2, dtype=np.float64)
        frame = {name: raw[:, i + 1] for i, name in enumerate(labels)}
        comp = np.stack([frame[n] for n in BREAK], axis=1)
        rate = np.clip(comp, 0.0, None).sum(axis=1)
        dt = np.diff(raw[:, 0], prepend=raw[0, 0])
        q = np.cumsum(rate * dt)
        xs.append(np.stack([frame[n].astype(np.float64, copy=True) for n in FEATURES], axis=1))
        qs.append(q)
        trip.append(_first(frame["reactor trip"] >= 0.5))
        iso.append(_first(np.abs(frame["a-MSIV"] - frame["a-MSIV"][0]) > 1e-8))
        rel.append(_first(frame["b-MSRV"] >= 0.5))
        cids.append(cid)
        times = raw[:, 0]
    out = {"case_ids": np.asarray(cids), "x": np.asarray(xs, np.float64), "Q": np.asarray(qs, np.float64),
           "trip": np.asarray(trip), "iso": np.asarray(iso), "relief": np.asarray(rel), "time": times}
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    return out


def case_table(raw: dict) -> pd.DataFrame:
    rows = []
    for i, cid in enumerate(raw["case_ids"]):
        meta = parse_case(str(cid))
        meta.update(index=i, trip_s=int(raw["trip"][i]), isolation_s=int(raw["iso"][i]),
                    relief_s=int(raw["relief"][i]), final_mass_kg=float(raw["Q"][i, -1]))
        rows.append(meta)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Sequences, scaling, compaction
# ----------------------------------------------------------------------------

def phase_sequences(x_full: np.ndarray, q: np.ndarray):
    X, Y, M, T = [], [], [], []
    for d in range(NPH):
        idx = np.arange(d, TMAX + 1, PERIOD, dtype=np.int32)[:L]
        pad = L - len(idx)
        X.append(np.concatenate([np.repeat(x_full[0:1], pad, axis=0), x_full[idx]], axis=0))
        Y.append(np.concatenate([np.zeros((pad, 1), dtype=np.float64), q[idx, None]], axis=0))
        M.append(np.concatenate([np.zeros(pad, dtype=bool), np.ones(len(idx), dtype=bool)]))
        T.append(np.concatenate([np.full(pad, -1, dtype=np.int32), idx.astype(np.int32)]))
    return (np.asarray(X, dtype=np.float32), np.asarray(Y, dtype=np.float32),
            np.asarray(M, dtype=bool), np.asarray(T, dtype=np.int32))


def make_arrays(raw: dict, cases: list[str], x_override: dict | None = None) -> dict:
    """Uncompacted arrays for the given cases, in sorted case order, phases 0..59."""
    cases = sorted(cases)
    index = {str(c): i for i, c in enumerate(raw["case_ids"])}
    parts = [phase_sequences(x_override[c] if (x_override and c in x_override) else raw["x"][index[c]],
                             raw["Q"][index[c]]) for c in cases]
    return {"X": np.concatenate([p[0] for p in parts]), "Y": np.concatenate([p[1] for p in parts]),
            "M": np.concatenate([p[2] for p in parts]), "T": np.concatenate([p[3] for p in parts]),
            "case_ids": np.repeat(np.asarray(cases), NPH), "phases": np.tile(np.arange(NPH), len(cases))}


def fit_scalers(arr: dict) -> dict:
    vals = arr["X"][arr["M"]]
    x_min = vals.min(axis=0)
    x_rng = vals.max(axis=0) - x_min
    x_rng[x_rng < 1e-12] = 1.0
    y_scale = float(arr["Y"][arr["M"]].max())
    return {"x_min": x_min.astype(np.float32), "x_rng": x_rng.astype(np.float32), "y_scale": y_scale}


def prepare(arr: dict, sc: dict) -> dict:
    x = ((arr["X"] - sc["x_min"]) / sc["x_rng"]).astype(np.float32)
    y = (arr["Y"] / sc["y_scale"]).astype(np.float32)
    m, t = arr["M"], arr["T"]
    xc, yc = np.zeros_like(x), np.zeros_like(y)
    mc, tc = np.zeros_like(m), np.full_like(t, -1)
    lengths = m.sum(axis=1).astype(np.int16)
    for r, n in enumerate(lengths):
        src = np.flatnonzero(m[r])
        xc[r, :n] = x[r, src]
        yc[r, :n] = y[r, src]
        mc[r, :n] = True
        tc[r, :n] = t[r, src]
    return {"x": xc, "y": yc, "mask": mc, "time": tc, "lengths": lengths,
            "case_ids": arr["case_ids"], "y_scale": sc["y_scale"]}


def reconstruct(pred_scaled: np.ndarray, prep: dict) -> dict:
    """case -> (prediction_kg[2001], truth_kg[2001]) on the 1 s grid."""
    pred = np.asarray(pred_scaled, dtype=np.float64) * prep["y_scale"]
    truth = np.asarray(prep["y"], dtype=np.float64) * prep["y_scale"]
    out = {}
    for cid in sorted(set(prep["case_ids"].tolist())):
        rows = np.flatnonzero(prep["case_ids"] == cid)
        m = prep["mask"][rows]
        t = prep["time"][rows][m]
        p = pred[rows, :, 0][m]
        o = truth[rows, :, 0][m]
        order = np.argsort(t)
        if len(t) != TMAX + 1 or not np.array_equal(t[order], np.arange(TMAX + 1)):
            raise ValueError(f"reconstruction failed for {cid}")
        out[cid] = (p[order], o[order])
    return out


def cummax_correct(pred: np.ndarray) -> np.ndarray:
    return np.maximum.accumulate(np.maximum(pred, 0.0))


# ----------------------------------------------------------------------------
# Metrics (identical definitions to sgtr_leakage/metrics.py)
# ----------------------------------------------------------------------------

def case_metrics(pred: np.ndarray, truth: np.ndarray, iso_s: int, rel_s: int) -> dict:
    from sklearn.metrics import r2_score
    e = pred - truth
    t = np.arange(TMAX + 1)

    def win(a, b):
        s = (t >= a) & (t <= b)
        return float(np.mean(np.abs(e[s])))

    return {"trajectory_mae_kg": float(np.mean(np.abs(e))),
            "trajectory_rmse_kg": float(np.sqrt(np.mean(e ** 2))),
            "trajectory_r2": float(r2_score(truth, pred)),
            "final_absolute_error_kg": float(abs(e[-1])),
            "final_relative_error_percent": float(100.0 * abs(e[-1]) / max(abs(truth[-1]), 1e-12)),
            "final_signed_error_kg": float(e[-1]),
            "early_0_600_mae_kg": win(0, 600),
            "post_isolation_0_120_mae_kg": win(iso_s, iso_s + 120),
            "post_relief_0_120_mae_kg": win(rel_s, rel_s + 120),
            "maximum_underestimation_kg": float(max(0.0, -e.min())),
            "maximum_overestimation_kg": float(max(0.0, e.max()))}


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------

def _torch():
    import torch
    from torch import nn
    from torch.nn import functional as F
    return torch, nn, F


def build_deep(name: str, cand: dict):
    torch, nn, F = _torch()

    class CausalLSTM(nn.Module):
        def __init__(self, input_size, hidden_size, num_layers, dropout):
            super().__init__()
            self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers,
                                dropout=dropout if num_layers > 1 else 0.0, bidirectional=False, batch_first=True)
            self.output = nn.Linear(hidden_size, 1)

        def forward(self, x):
            hidden, _ = self.lstm(x)
            return self.output(hidden)

    class LeftPaddedConv1d(nn.Conv1d):
        def __init__(self, cin, cout, kernel_size, dilation):
            super().__init__(cin, cout, kernel_size=kernel_size, dilation=dilation, padding=0)
            self.left_padding = (kernel_size - 1) * dilation

        def forward(self, x):
            return super().forward(F.pad(x, (self.left_padding, 0)))

    class PerTimeLayerNorm(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.norm = nn.LayerNorm(channels)

        def forward(self, x):
            return self.norm(x.transpose(1, 2)).transpose(1, 2)

    class CausalResidualBlock(nn.Module):
        def __init__(self, channels, kernel_size, dilation, dropout):
            super().__init__()
            self.conv1 = LeftPaddedConv1d(channels, channels, kernel_size, dilation)
            self.conv2 = LeftPaddedConv1d(channels, channels, kernel_size, dilation)
            self.activation = nn.ReLU()
            self.dropout = nn.Dropout(dropout)
            self.norm1 = PerTimeLayerNorm(channels)
            self.norm2 = PerTimeLayerNorm(channels)

        def forward(self, x):
            residual = x
            x = self.dropout(self.activation(self.norm1(self.conv1(x))))
            x = self.dropout(self.activation(self.norm2(self.conv2(x))))
            return self.activation(x + residual)

    class CausalTCN(nn.Module):
        def __init__(self, input_size, channels, kernel_size, dropout, dilations=DILATIONS):
            super().__init__()
            self.input_projection = nn.Conv1d(input_size, channels, kernel_size=1)
            self.blocks = nn.ModuleList([CausalResidualBlock(channels, kernel_size, d, dropout) for d in dilations])
            self.output = nn.Conv1d(channels, 1, kernel_size=1)

        def forward(self, x):
            x = self.input_projection(x.transpose(1, 2))
            for block in self.blocks:
                x = block(x)
            return self.output(x).transpose(1, 2)

    if name == "lstm":
        return CausalLSTM(34, int(cand["hidden_size"]), int(cand["num_layers"]), float(cand["dropout"]))
    if name == "tcn":
        return CausalTCN(34, int(cand["channels"]), int(cand["kernel_size"]), float(cand["dropout"]))
    raise ValueError(name)


def seed_everything(seed: int) -> None:
    torch, _, _ = _torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_deep(name: str, cand: dict, prep: dict, seed: int, epochs: int, log_path: Path | None = None):
    torch, _, _ = _torch()
    from torch.utils.data import DataLoader, TensorDataset
    seed_everything(seed)
    model = build_deep(name, cand)
    opt = torch.optim.Adam(model.parameters(), lr=float(cand["learning_rate"]), weight_decay=float(cand["weight_decay"]))
    gen = torch.Generator()
    gen.manual_seed(seed)
    loader = DataLoader(TensorDataset(torch.from_numpy(prep["x"]), torch.from_numpy(prep["y"]), torch.from_numpy(prep["mask"])),
                        batch_size=BATCH, shuffle=True, num_workers=0, generator=gen)
    losses = []
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        batch_losses = []
        for xb, yb, mb in loader:
            opt.zero_grad(set_to_none=True)
            err = (model(xb) - yb).square().squeeze(-1)
            w = mb.to(err.dtype)
            loss = (err * w).sum() / w.sum().clamp_min(1.0)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{name} non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
            batch_losses.append(float(loss.detach()))
        losses.append(float(np.mean(batch_losses)))
        if log_path is not None and (epoch == 1 or epoch % 50 == 0 or epoch == epochs):
            log(f"{name} seed={seed} epoch {epoch}/{epochs} loss={losses[-1]:.3e} t={time.perf_counter()-t0:.0f}s", log_path)
    return model, losses, time.perf_counter() - t0


def predict_deep(model, prep: dict) -> np.ndarray:
    torch, _, _ = _torch()
    model.eval()
    out = np.zeros_like(prep["y"], dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(prep["x"]), BATCH):
            out[s:s + BATCH] = model(torch.from_numpy(prep["x"][s:s + BATCH])).numpy()
    return out


def load_checkpoint(path: Path):
    torch, _, _ = _torch()
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_deep(ck["model_name"], ck["candidate"])
    model.load_state_dict(ck["state_dict"])
    return model, ck


def _prefix(prep: dict, rows: np.ndarray, k: int, dtype=np.float32) -> np.ndarray:
    return np.ascontiguousarray(prep["x"][rows, : k + 1].reshape(len(rows), -1), dtype=dtype)


def rf_fit(prep: dict, cand: dict, seed: int, n_jobs: int = 1) -> list:
    from sklearn.ensemble import RandomForestRegressor
    forests = []
    for k in range(L):
        rows = np.flatnonzero(prep["lengths"] > k)
        model = RandomForestRegressor(
            n_estimators=int(cand["n_estimators"]), criterion="squared_error",
            max_depth=None if cand["max_depth"] is None else int(cand["max_depth"]),
            min_samples_leaf=int(cand["min_samples_leaf"]), max_features=cand["max_features"],
            bootstrap=True, max_samples=float(cand["max_samples"]), random_state=int(seed) + 1009 * k, n_jobs=int(n_jobs))
        model.fit(_prefix(prep, rows, k), prep["y"][rows, k, 0].astype(np.float32, copy=False))
        forests.append(model)
    return forests


def rf_fit_predict(ptr: dict, pev: dict, cand: dict, seed: int, n_jobs: int = 1) -> np.ndarray:
    """Same forests as rf_fit, but each one predicts and is released at once (low memory)."""
    from sklearn.ensemble import RandomForestRegressor
    out = np.zeros_like(pev["y"], dtype=np.float32)
    for k in range(L):
        rows = np.flatnonzero(ptr["lengths"] > k)
        model = RandomForestRegressor(
            n_estimators=int(cand["n_estimators"]), criterion="squared_error",
            max_depth=None if cand["max_depth"] is None else int(cand["max_depth"]),
            min_samples_leaf=int(cand["min_samples_leaf"]), max_features=cand["max_features"],
            bootstrap=True, max_samples=float(cand["max_samples"]), random_state=int(seed) + 1009 * k, n_jobs=int(n_jobs))
        model.fit(_prefix(ptr, rows, k), ptr["y"][rows, k, 0].astype(np.float32, copy=False))
        erows = np.flatnonzero(pev["lengths"] > k)
        out[erows, k, 0] = model.predict(_prefix(pev, erows, k)).astype(np.float32)
        del model
    return out


def rf_predict(forests: list, prep: dict, n_jobs: int | None = None) -> np.ndarray:
    out = np.zeros_like(prep["y"], dtype=np.float32)
    for k, forest in enumerate(forests):
        if n_jobs is not None:
            forest.n_jobs = n_jobs
        rows = np.flatnonzero(prep["lengths"] > k)
        out[rows, k, 0] = forest.predict(_prefix(prep, rows, k)).astype(np.float32)
    return out


def _weighted_mean(dist: np.ndarray, targets: np.ndarray, k: int, weights: str) -> np.ndarray:
    k = min(int(k), dist.shape[1])
    nearest = np.argpartition(dist, kth=k - 1, axis=1)[:, :k]
    d = np.take_along_axis(dist, nearest, axis=1)
    y = targets[nearest]
    if weights == "uniform":
        return y.mean(axis=1)
    zero = d <= 1e-12
    has_zero = zero.any(axis=1)
    w = 1.0 / np.maximum(d, 1e-12)
    w[has_zero] = zero[has_zero].astype(np.float64)
    return (w * y).sum(axis=1) / w.sum(axis=1)


def knn_predict(train_x: np.ndarray, train_y: np.ndarray, train_lengths: np.ndarray, prep: dict,
                cand: dict, block: int = 512) -> np.ndarray:
    from scipy.spatial.distance import cdist
    metric = "sqeuclidean" if cand["metric"] == "euclidean" else "cityblock"
    out = np.zeros_like(prep["y"], dtype=np.float32)
    for start in range(0, len(prep["x"]), block):
        rows = np.arange(start, min(start + block, len(prep["x"])))
        lengths = prep["lengths"][rows]
        cumulative, prev = None, None
        for k in range(L):
            local = np.flatnonzero(lengths > k)
            if not local.size:
                continue
            trows = np.flatnonzero(train_lengths > k)
            if prev is None or not np.array_equal(trows, prev):
                cumulative = np.zeros((len(rows), len(trows)), dtype=np.float64)
                for j in range(k):
                    cumulative += cdist(prep["x"][rows, j], train_x[trows, j], metric=metric)
            cumulative += cdist(prep["x"][rows, k], train_x[trows, k], metric=metric)
            prev = trows
            dist = cumulative[local]
            if cand["metric"] == "euclidean":
                dist = np.sqrt(np.maximum(dist, 0.0))
            out[rows[local], k, 0] = _weighted_mean(dist, train_y[trows, k, 0], int(cand["n_neighbors"]),
                                                     str(cand["weights"])).astype(np.float32)
    return out


def load_joblib_model(path: Path):
    import joblib
    return joblib.load(path)["model"]


# ----------------------------------------------------------------------------
# Splits
# ----------------------------------------------------------------------------

def dev_cases(ct: pd.DataFrame) -> pd.DataFrame:
    return ct[ct.split == "dev"]


def split_cases(ct: pd.DataFrame, split: str) -> tuple[list[str], list[str]]:
    dv = dev_cases(ct)
    if split.startswith("C0-"):
        k = int(split[3:])
        return dv[dv.outer_fold != k].case_id.tolist(), dv[dv.outer_fold == k].case_id.tolist()
    rules = {"X1": ("relief_delay_min", [6, 7, 8, 9], [10]), "X2": ("relief_delay_min", [7, 8, 9, 10], [6]),
             "X3": ("isolation_delay_min", [1, 2, 3, 4], [5]), "X4": ("isolation_delay_min", [2, 3, 4, 5], [1])}
    col, tr, ev = rules[split]
    return dv[dv[col].isin(tr)].case_id.tolist(), dv[dv[col].isin(ev)].case_id.tolist()


E3_SPLITS = [f"C0-{k}" for k in range(5)] + ["X1", "X2", "X3", "X4"]


# ----------------------------------------------------------------------------
# Jobs
# ----------------------------------------------------------------------------

def run_e3_job(split: str, model: str, seed: int, threads: int = 1) -> dict:
    import torch
    torch.set_num_threads(threads)
    out_csv = RESULTS / "E3" / "predictions" / f"{split}_{model}_seed{seed}.csv.gz"
    meta_path = out_csv.with_suffix("").with_suffix(".json")
    if out_csv.exists() and meta_path.exists():
        return json.loads(meta_path.read_text())
    lp = RESULTS / "E3" / "log.txt"
    raw = load_raw()
    ct = case_table(raw)
    tr_cases, ev_cases = split_cases(ct, split)
    tr = make_arrays(raw, tr_cases)
    sc = fit_scalers(tr)
    ptr, pev = prepare(tr, sc), prepare(make_arrays(raw, ev_cases), sc)
    t0 = time.perf_counter()
    info = {"split": split, "model": model, "seed": seed, "n_train": len(tr_cases), "n_eval": len(ev_cases)}
    if model in ("lstm", "tcn"):
        cand, epochs = FROZEN[model]["candidate"], int(FROZEN[model]["final_epoch"])
        net, losses, secs = train_deep(model, cand, ptr, seed, epochs, lp)
        pred = predict_deep(net, pev)
        ck = MODELS / "E3" / split / model / f"seed_{seed}" / "checkpoint.pt"
        ck.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_name": model, "candidate": cand, "epochs": epochs, "seed": seed,
                    "state_dict": net.state_dict(), "scalers": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in sc.items()}}, ck)
        pd.DataFrame({"epoch": np.arange(1, len(losses) + 1), "training_masked_mse_scaled": losses}).to_csv(ck.parent / "loss_log.csv", index=False)
        info.update(epochs=epochs, final_train_loss=losses[-1])
    elif model == "random_forest":
        pred = rf_fit_predict(ptr, pev, FROZEN["random_forest"]["candidate"], seed, n_jobs=threads)
    elif model == "knn":
        pred = knn_predict(ptr["x"], ptr["y"], ptr["lengths"], pev, FROZEN["knn"]["candidate"])
    else:
        raise ValueError(model)
    traj = reconstruct(pred, pev)
    rows = []
    for cid, (p, o) in traj.items():
        rows.append(pd.DataFrame({"case_id": cid, "time_s": np.arange(TMAX + 1), "prediction_raw_kg": p,
                                  "prediction_cummax_kg": cummax_correct(p), "truth_kg": o}))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(rows).to_csv(out_csv, index=False, float_format="%.6f")
    info["seconds"] = time.perf_counter() - t0
    meta_path.write_text(json.dumps(info, indent=1))
    log(f"done {split} {model} seed={seed} in {info['seconds']:.0f}s", lp)
    return info


def e3_jobs(models=("lstm", "tcn", "random_forest", "knn"), splits=E3_SPLITS, seeds=(42, 43, 44)) -> list[tuple]:
    jobs = []
    for model in models:          # longest first
        for split in splits:
            for seed in (seeds if model != "knn" else (42,)):
                jobs.append((split, model, seed))
    return jobs


def run_e3(workers: int, threads: int, models, splits, seeds) -> None:
    import multiprocessing as mp
    jobs = e3_jobs(models, splits, seeds)
    log(f"E3: {len(jobs)} jobs, workers={workers}, threads={threads}", RESULTS / "E3" / "log.txt")
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        futures = {ex.submit(run_e3_job, s, m, sd, threads): (s, m, sd) for s, m, sd in jobs}
        for f in as_completed(futures):
            f.result()


# ----------------------------------------------------------------------------
# Quality gates
# ----------------------------------------------------------------------------

def check_data() -> dict:
    raw = load_raw(rebuild=True)
    ct = case_table(raw)
    man = pd.read_csv(CROSS_VALIDATION / "artifacts/fold_manifest.csv").set_index("case_id")
    dv = dev_cases(ct).set_index("case_id")
    res = {"n_files": int(len(ct)), "n_dev": int(len(dv)), "n_test": int((ct.split == "test").sum()),
           "test_cases_match": sorted(ct[ct.split == "test"].case_id) == FINAL_CASES,
           "x_shape": list(raw["x"].shape), "finite": bool(np.isfinite(raw["x"]).all() and np.isfinite(raw["Q"]).all()),
           "time_ok": bool(np.array_equal(raw["time"], np.arange(TMAX + 1)))}
    res["fold_match"] = bool((dv.outer_fold.astype(int) == man.loc[dv.index, "outer_fold"]).all())
    res["fold_sizes"] = dv.outer_fold.value_counts().sort_index().astype(int).tolist()
    res["final_mass_max_abs_diff_kg"] = float((dv.final_mass_kg - man.loc[dv.index, "final_mass_kg"]).abs().max())
    res["events_match"] = bool((dv.trip_s == man.loc[dv.index, "reactor_trip_time_s"]).all()
                               and (dv.isolation_s == man.loc[dv.index, "isolation_time_s"]).all()
                               and (dv.relief_s == man.loc[dv.index, "relief_time_s"]).all())
    j = {n: i for i, n in enumerate(FEATURES)}
    res["binary_signals"] = {n: sorted(set(np.unique(raw["x"][:, :, j[n]]).round(6).tolist()))[:6] for n in BINARY_SIGNALS}
    lsg = raw["x"][:, :, j["L-sg(a)"]]
    res["L-sg(a)_range"] = [float(lsg.min()), float(lsg.max())]
    test = ct[ct.split == "test"][["case_id", "trip_s", "isolation_s", "relief_s", "final_mass_kg"]]
    res["test_events"] = test.to_dict(orient="records")
    out = RESULTS / "G0" / "data_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    ct.to_csv(RESULTS / "G0" / "case_table.csv", index=False)
    return res


def fold_data(raw: dict, ct: pd.DataFrame, k: int):
    tr_cases, ev_cases = split_cases(ct, f"C0-{k}")
    tr = make_arrays(raw, tr_cases)
    sc = fit_scalers(tr)
    return tr, sc, prepare(tr, sc), prepare(make_arrays(raw, ev_cases), sc)


def load_fold_models(k: int) -> dict:
    base = CROSS_VALIDATION / f"artifacts/cv/fold_{k}"
    models = {}
    for name in ("lstm", "tcn"):
        models[name], _ = load_checkpoint(base / name / "refit/seed_42/best_checkpoint.pt")
    models["random_forest"] = load_joblib_model(base / "random_forest/refit/seed_42/model.joblib").models
    models["knn"] = load_joblib_model(base / "knn/model.joblib")
    return models


def predict_fold(models: dict, pev: dict, names=("lstm", "tcn", "random_forest", "knn")) -> dict:
    out = {}
    for name in names:
        if name in ("lstm", "tcn"):
            out[name] = predict_deep(models[name], pev)
        elif name == "random_forest":
            out[name] = rf_predict(models[name], pev, n_jobs=1)
        else:
            kn = models[name]
            out[name] = knn_predict(kn.x, kn.y, kn.lengths, pev, kn.candidate)
    return out


def reproduce_inference() -> pd.DataFrame:
    import torch
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    raw = load_raw()
    ct = case_table(raw)
    saved_metrics = pd.read_csv(CROSS_VALIDATION / "reports/oof_case_metrics.csv")
    rows = []
    for k in range(5):
        _, _, _, pev = fold_data(raw, ct, k)
        models = load_fold_models(k)
        preds = predict_fold(models, pev)
        for name, pred in preds.items():
            saved = np.load(CROSS_VALIDATION / f"artifacts/cv/fold_{k}/{name}/outer_prediction_scaled.npz")["prediction"]
            diff = float(np.abs(pred[pev["mask"]] - saved[pev["mask"]]).max())
            traj = reconstruct(pred, pev)
            ev = ct.set_index("case_id")
            mae_new = {c: case_metrics(p, o, int(ev.loc[c, "isolation_s"]), int(ev.loc[c, "relief_s"]))["trajectory_mae_kg"] for c, (p, o) in traj.items()}
            ref = saved_metrics[(saved_metrics.model == name) & (saved_metrics.case_id.isin(mae_new))].set_index("case_id")["trajectory_mae_kg"]
            mdiff = float(max(abs(mae_new[c] - ref[c]) for c in mae_new))
            tol = 1e-6 if name in ("random_forest", "knn") else 1e-4
            mtol = 1e-3 if name in ("random_forest", "knn") else 0.5
            rows.append({"fold": k, "model": name, "max_abs_diff_scaled": diff, "max_case_mae_diff_kg": mdiff,
                         "pass": bool(diff <= tol and mdiff <= mtol)})
            log(f"G1 fold {k} {name}: maxdiff={diff:.2e} maeDiff={mdiff:.2e}", RESULTS / "G1" / "log.txt")
        del models
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "G1" / "inference_reproduction.csv", index=False)
    return df


def rf_repro() -> dict:
    """Refit the random forest of fold 0 with its selected configuration and seed 42."""
    raw = load_raw()
    ct = case_table(raw)
    sel = pd.read_csv(CROSS_VALIDATION / "reports/selected_configurations.csv")
    cand = json.loads(sel[(sel.model == "random_forest") & (sel.outer_fold == 0)].selected_configuration.iloc[0])
    _, _, ptr, pev = fold_data(raw, ct, 0)
    forests = rf_fit(ptr, cand, 42, n_jobs=max(1, os.cpu_count() or 1))
    pred = rf_predict(forests, pev)
    saved = np.load(CROSS_VALIDATION / "artifacts/cv/fold_0/random_forest/outer_prediction_scaled.npz")["prediction"]
    diff = float(np.abs(pred[pev["mask"]] - saved[pev["mask"]]).max())
    res = {"candidate": cand, "max_abs_diff_scaled": diff, "pass": diff <= 1e-6}
    (RESULTS / "G1").mkdir(parents=True, exist_ok=True)
    (RESULTS / "G1" / "rf_training_reproduction.json").write_text(json.dumps(res, indent=1))
    return res


def bench(threads_list=(1, 2, 4), epochs: int = 3) -> pd.DataFrame:
    import torch
    raw = load_raw()
    ct = case_table(raw)
    _, _, ptr, _ = fold_data(raw, ct, 0)
    rows = []
    for th in threads_list:
        torch.set_num_threads(th)
        for name in ("lstm", "tcn"):
            _, _, secs = train_deep(name, FROZEN[name]["candidate"], ptr, 42, epochs)
            rows.append({"model": name, "threads": th, "sec_per_epoch": secs / epochs})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-data", action="store_true")
    ap.add_argument("--reproduce-inference", action="store_true")
    ap.add_argument("--rf-repro", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--experiment", choices=["E3"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--models", default="lstm,tcn,random_forest,knn")
    ap.add_argument("--splits", default=",".join(E3_SPLITS))
    ap.add_argument("--seeds", default="42,43,44")
    a = ap.parse_args()
    if a.check_data:
        print(json.dumps(check_data(), indent=1, ensure_ascii=False))
    if a.reproduce_inference:
        print(reproduce_inference().to_string())
    if a.rf_repro:
        print(rf_repro())
    if a.bench:
        print(bench().to_string())
    if a.experiment == "E3":
        run_e3(a.workers, a.threads, a.models.split(","), a.splits.split(","), [int(s) for s in a.seeds.split(",")])


if __name__ == "__main__":
    main()

"""Data-efficiency experiment (the central question of this study).

For a range of training-set sizes we train the parameter-frugal VQC alongside the
LSTM, ridge regression, and the quantum kernel, and measure held-out RMSE. The
hypothesis is that a small VQC degrades more gracefully than an over-parameterised
LSTM in the low-data regime. Results are written incrementally to
``results/data_efficiency.csv`` and the run is resumable.

Usage::

    python -m qmlcloud.experiments.data_efficiency \
        --train-sizes 50 100 200 400 600 --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from qmlcloud.data import chronological_split, subsample_train
from qmlcloud.data.synthetic import load_synthetic
from qmlcloud.models import (
    VQCRegressor, VQCConfig,
    QuantumKernelRegressor, QKConfig,
    LSTMRegressor, LSTMConfig,
    RidgeBaseline,
)
from qmlcloud.eval import all_metrics
from qmlcloud.eval.params import run_metadata, save_json


def fit_eval(model_name, data, n, args, seed):
    cap = args.test_cap
    Xte, yte = data.X_test[:cap], data.y_test[:cap]
    inv = data.inverse_y
    d = subsample_train(data, n, seed=seed)
    t0 = time.time()
    if model_name == "VQC":
        m = VQCRegressor(VQCConfig(n_qubits=data.lookback, n_layers=args.vqc_layers,
                                   epochs=args.vqc_epochs, lr=args.vqc_lr, seed=seed))
        m.fit(d.X_train, d.y_train, d.X_val, d.y_val)
        pred, npar = m.predict(Xte), m.n_params
    elif model_name == "LSTM":
        m = LSTMRegressor(LSTMConfig(hidden_size=args.lstm_hidden, epochs=args.lstm_epochs,
                                     lr=args.lstm_lr, seed=seed))
        m.fit(d.X_train, d.y_train, d.X_val, d.y_val)
        pred, npar = m.predict(Xte), m.n_params
    elif model_name == "Ridge":
        best, best_a = np.inf, 1.0
        for a in (0.01, 0.1, 1.0, 10.0):
            mm = RidgeBaseline(alpha=a).fit(d.X_train, d.y_train)
            v = np.sqrt(np.mean((mm.predict(d.X_val) - d.y_val) ** 2))
            if v < best:
                best, best_a = v, a
        m = RidgeBaseline(alpha=best_a).fit(d.X_train, d.y_train)
        pred, npar = m.predict(Xte), m.n_params
    elif model_name == "QKernel":
        ntr = min(n, args.qk_train_cap)
        m = QuantumKernelRegressor(QKConfig(n_qubits=data.lookback, alpha=0.05)).fit(
            d.X_train[:ntr], d.y_train[:ntr]
        )
        pred, npar = m.predict(Xte), m.n_params
    else:
        raise ValueError(model_name)
    dt = time.time() - t0
    return inv(yte), inv(np.asarray(pred)), npar, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-days", type=float, default=21.0)
    ap.add_argument("--data-seed", type=int, default=7)
    ap.add_argument("--lookback", type=int, default=6)
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--train-sizes", type=int, nargs="+", default=[50, 100, 200, 400, 600])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--models", nargs="+", default=["VQC", "LSTM", "Ridge", "QKernel"])
    ap.add_argument("--test-cap", type=int, default=250)
    ap.add_argument("--qk-train-cap", type=int, default=300)
    ap.add_argument("--vqc-layers", type=int, default=3)
    ap.add_argument("--vqc-epochs", type=int, default=70)
    ap.add_argument("--vqc-lr", type=float, default=0.05)
    ap.add_argument("--lstm-hidden", type=int, default=32)
    ap.add_argument("--lstm-epochs", type=int, default=150)
    ap.add_argument("--lstm-lr", type=float, default=0.01)
    ap.add_argument("--out", default="results/data_efficiency.csv")
    args = ap.parse_args()

    df = load_synthetic(n_days=args.n_days, seed=args.data_seed)
    series = df["cpu_usage"].to_numpy()
    data = chronological_split(series, lookback=args.lookback, horizon=args.horizon)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_json(run_metadata({"args": vars(args)}), out.with_name("data_efficiency_meta.json"))

    rows, done = [], set()
    if out.exists():
        prev = pd.read_csv(out)
        rows = prev.to_dict("records")
        done = {(r["model"], r["train_size"], r["seed"]) for r in rows}

    for n in args.train_sizes:
        for seed in args.seeds:
            for model in args.models:
                if (model, n, seed) in done:
                    continue
                yt, yp, npar, dt = fit_eval(model, data, n, args, seed)
                met = all_metrics(yt, yp)
                row = {"model": model, "train_size": n, "seed": seed,
                       "n_params": npar, "train_time_s": round(dt, 3), **met}
                rows.append(row)
                pd.DataFrame(rows).to_csv(out, index=False)
                print(f"[n={n:4d} seed={seed}] {model:8s} RMSE={met['RMSE']:.3f} "
                      f"R2={met['R2']:.3f} t={dt:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()

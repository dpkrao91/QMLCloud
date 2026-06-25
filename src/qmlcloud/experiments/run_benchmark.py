"""Main forecasting benchmark.

Trains every model on the same lookback windows and reports accuracy, parameter count,
and wall-clock training time across one or more forecast horizons, averaged over seeds.
Results are written incrementally to ``results/benchmark.csv`` so the run is resumable.

Usage::

    python -m qmlcloud.experiments.run_benchmark \
        --dataset synthetic --n-days 21 --lookback 6 \
        --horizons 1 3 6 --seeds 0 1 2 --test-cap 250 --qk-train-cap 200
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from qmlcloud.data import chronological_split
from qmlcloud.data.synthetic import load_synthetic
from qmlcloud.models import (
    VQCRegressor, VQCConfig,
    QuantumKernelRegressor, QKConfig,
    LSTMRegressor, LSTMConfig,
    ARIMARegressor, ARIMAConfig, PersistenceBaseline, RidgeBaseline,
)
from qmlcloud.eval import all_metrics
from qmlcloud.eval.params import run_metadata, save_json


def load_dataset(args):
    if args.dataset == "synthetic":
        df = load_synthetic(n_vms=args.n_vms, n_days=args.n_days, seed=args.data_seed)
    elif args.dataset == "bitbrains":
        from qmlcloud.data import load_bitbrains
        df = load_bitbrains(args.data_path)
    elif args.dataset == "alibaba":
        from qmlcloud.data import load_alibaba
        df = load_alibaba(args.data_path)
    elif args.dataset == "google":
        from qmlcloud.data import load_google
        df = load_google(args.data_path)
    else:
        raise ValueError(args.dataset)
    return df


def select_ridge_alpha(data, grid=(0.01, 0.1, 1.0, 10.0)):
    best, best_a = np.inf, 1.0
    for a in grid:
        m = RidgeBaseline(alpha=a).fit(data.X_train, data.y_train)
        v = np.sqrt(np.mean((m.predict(data.X_val) - data.y_val) ** 2))
        if v < best:
            best, best_a = v, a
    return best_a


def run_one(model_name, data, args, seed):
    """Return (y_true, y_pred, n_params, train_time) on the (capped) test set."""
    cap = args.test_cap
    Xte, yte = data.X_test[:cap], data.y_test[:cap]
    inv = data.inverse_y
    # Cap the training windows for the trainable learners (fair, fixed budget).
    tcap = args.train_cap
    Xtr_full, ytr_full = data.X_train[:tcap], data.y_train[:tcap]
    t0 = time.time()

    if model_name == "VQC":
        m = VQCRegressor(VQCConfig(n_qubits=data.lookback, n_layers=args.vqc_layers,
                                   epochs=args.vqc_epochs, lr=args.vqc_lr, seed=seed))
        m.fit(Xtr_full, ytr_full, data.X_val, data.y_val)
        pred, npar = m.predict(Xte), m.n_params
    elif model_name == "QKernel":
        Xtr = data.X_train[: args.qk_train_cap]
        ytr = data.y_train[: args.qk_train_cap]
        # light alpha selection on validation
        best, best_a = np.inf, 0.05
        for a in (0.02, 0.05, 0.2):
            mm = QuantumKernelRegressor(QKConfig(n_qubits=data.lookback, alpha=a)).fit(Xtr, ytr)
            v = np.sqrt(np.mean((mm.predict(data.X_val[:150]) - data.y_val[:150]) ** 2))
            if v < best:
                best, best_a = v, a
        m = QuantumKernelRegressor(QKConfig(n_qubits=data.lookback, alpha=best_a)).fit(Xtr, ytr)
        pred, npar = m.predict(Xte), m.n_params
    elif model_name == "LSTM":
        m = LSTMRegressor(LSTMConfig(hidden_size=args.lstm_hidden, epochs=args.lstm_epochs,
                                     lr=args.lstm_lr, seed=seed))
        m.fit(Xtr_full, ytr_full, data.X_val, data.y_val)
        pred, npar = m.predict(Xte), m.n_params
    elif model_name == "ARIMA":
        m = ARIMARegressor(ARIMAConfig(order=tuple(args.arima_order)))
        m.fit(data.raw_series[: data.split_idx])
        idx = data.test_target_idx[:cap]
        preds_raw = m.forecast_at_indices(
            data.raw_series, idx, horizon=data.horizon, refit_every=args.arima_refit
        )
        # ARIMA already works in raw units; targets here are the raw series values.
        yt_raw = data.raw_series[idx]
        dt = time.time() - t0
        return yt_raw, preds_raw, m.n_params, dt
    elif model_name == "Ridge":
        a = select_ridge_alpha(data)
        m = RidgeBaseline(alpha=a).fit(Xtr_full, ytr_full)
        pred, npar = m.predict(Xte), m.n_params
    elif model_name == "Persistence":
        m = PersistenceBaseline().fit(Xtr_full, ytr_full)
        pred, npar = m.predict(Xte), m.n_params
    else:
        raise ValueError(model_name)

    dt = time.time() - t0
    return inv(yte), inv(np.asarray(pred)), npar, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="synthetic",
                    choices=["synthetic", "bitbrains", "alibaba", "google"])
    ap.add_argument("--data-path", default=None)
    ap.add_argument("--n-days", type=float, default=21.0)
    ap.add_argument("--n-vms", type=int, default=1)
    ap.add_argument("--data-seed", type=int, default=7)
    ap.add_argument("--lookback", type=int, default=6)
    ap.add_argument("--horizons", type=int, nargs="+", default=[1, 3, 6])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--models", nargs="+",
                    default=["VQC", "QKernel", "LSTM", "ARIMA", "Ridge", "Persistence"])
    ap.add_argument("--test-cap", type=int, default=250)
    ap.add_argument("--train-cap", type=int, default=600)
    ap.add_argument("--qk-train-cap", type=int, default=200)
    ap.add_argument("--vqc-layers", type=int, default=3)
    ap.add_argument("--vqc-epochs", type=int, default=90)
    ap.add_argument("--vqc-lr", type=float, default=0.05)
    ap.add_argument("--lstm-hidden", type=int, default=32)
    ap.add_argument("--lstm-epochs", type=int, default=150)
    ap.add_argument("--lstm-lr", type=float, default=0.01)
    ap.add_argument("--arima-order", type=int, nargs=3, default=[2, 0, 2])
    ap.add_argument("--arima-refit", type=int, default=24)
    ap.add_argument("--out", default="results/benchmark.csv")
    args = ap.parse_args()

    df = load_dataset(args)
    series = df[df.attrs.get("target", "cpu_usage")].to_numpy()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_json(run_metadata({"args": vars(args), "n_samples": int(len(series)),
                            "source": df.attrs.get("source")}),
              out.with_name("run_meta.json"))

    rows = []
    # resume support
    done = set()
    if out.exists():
        prev = pd.read_csv(out)
        rows = prev.to_dict("records")
        done = {(r["model"], r["horizon"], r["seed"]) for r in rows}

    for h in args.horizons:
        data = chronological_split(series, lookback=args.lookback, horizon=h)
        for seed in args.seeds:
            for model in args.models:
                if (model, h, seed) in done:
                    continue
                yt, yp, npar, dt = run_one(model, data, args, seed)
                met = all_metrics(yt, yp)
                row = {"model": model, "horizon": h, "seed": seed,
                       "n_params": npar, "train_time_s": round(dt, 3), **met}
                rows.append(row)
                pd.DataFrame(rows).to_csv(out, index=False)
                print(f"[h={h} seed={seed}] {model:11s} "
                      f"RMSE={met['RMSE']:.3f} R2={met['R2']:.3f} "
                      f"params={npar} t={dt:.1f}s", flush=True)

    print("DONE", flush=True)


if __name__ == "__main__":
    main()

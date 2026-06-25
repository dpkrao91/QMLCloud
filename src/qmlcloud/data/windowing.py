"""Supervised windowing, chronological splitting, and feature scaling.

All models in this study consume the *same* information: a lookback window of ``L``
past values is used to predict the value ``h`` steps ahead. This guarantees a fair
comparison between the quantum models, the LSTM, ARIMA, and the simple baselines.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class WindowedData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    # raw (unscaled) series pieces, kept for ARIMA and for inverse-scaling
    series_train: np.ndarray
    series_test: np.ndarray
    y_mean: float
    y_std: float
    lookback: int
    horizon: int
    # absolute-index bookkeeping for exact cross-model alignment
    raw_series: np.ndarray = None
    test_target_idx: np.ndarray = None   # absolute series index of each test target
    split_idx: int = 0                   # index where the test region begins

    def inverse_y(self, y: np.ndarray) -> np.ndarray:
        return y * self.y_std + self.y_mean


def make_windows(series: np.ndarray, lookback: int, horizon: int):
    """Build (N, lookback) inputs and (N,) targets for h-step-ahead forecasting."""
    X, y = [], []
    n = len(series)
    for i in range(n - lookback - horizon + 1):
        X.append(series[i : i + lookback])
        y.append(series[i + lookback + horizon - 1])
    return np.asarray(X, dtype=float), np.asarray(y, dtype=float)


def chronological_split(
    series: np.ndarray,
    lookback: int,
    horizon: int = 1,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    standardize: bool = True,
) -> WindowedData:
    """Split a univariate series chronologically and build supervised windows.

    Scaling statistics are estimated on the *training* portion only (no leakage).
    """
    n = len(series)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    train_series = series[:n_train]
    val_series = series[n_train - lookback : n_train + n_val]
    test_series = series[n_train + n_val - lookback :]

    if standardize:
        mu = float(np.mean(train_series))
        sd = float(np.std(train_series) + 1e-8)
    else:
        mu, sd = 0.0, 1.0

    def scale(a):
        return (a - mu) / sd

    Xtr, ytr = make_windows(scale(train_series), lookback, horizon)
    Xva, yva = make_windows(scale(val_series), lookback, horizon)
    Xte, yte = make_windows(scale(test_series), lookback, horizon)

    # Absolute index (into the full series) of each test target. The test windows are
    # built from series[(n_train + n_val - lookback):], so window i's target sits at
    # series index (n_train + n_val - lookback) + lookback + horizon - 1 + i.
    test_region_start = n_train + n_val - lookback
    test_target_idx = (
        test_region_start + lookback + horizon - 1 + np.arange(len(yte))
    )

    return WindowedData(
        X_train=Xtr, y_train=ytr,
        X_val=Xva, y_val=yva,
        X_test=Xte, y_test=yte,
        series_train=train_series,
        series_test=series[n_train + n_val :],
        y_mean=mu, y_std=sd,
        lookback=lookback, horizon=horizon,
        raw_series=np.asarray(series, dtype=float),
        test_target_idx=test_target_idx,
        split_idx=n_train + n_val,
    )


def subsample_train(data: WindowedData, n: int, seed: int = 0) -> WindowedData:
    """Return a copy whose training set is the first ``n`` windows.

    Using the first ``n`` (contiguous, oldest) windows preserves temporal structure
    for the data-efficiency learning curves.
    """
    n = min(n, len(data.X_train))
    import copy

    d = copy.copy(data)
    d.X_train = data.X_train[:n]
    d.y_train = data.y_train[:n]
    return d

import numpy as np
import pytest

from qmlcloud.data import (
    load_synthetic, chronological_split, make_windows, subsample_train,
)
from qmlcloud.data.synthetic import trace_statistics


def test_synthetic_shape_and_range():
    df = load_synthetic(n_days=5, seed=0)
    assert {"timestamp", "cpu_usage", "mem_usage"}.issubset(df.columns)
    assert (df["cpu_usage"] >= 0).all() and (df["cpu_usage"] <= 100).all()
    assert len(df) == int(5 * 288)  # 288 five-minute samples per day


def test_synthetic_is_autocorrelated():
    df = load_synthetic(n_days=10, seed=1)
    st = trace_statistics(df)
    # Cloud utilisation is strongly self-correlated; calibration target ~0.9.
    assert st["acf_lag1"] > 0.8


def test_make_windows_alignment():
    s = np.arange(20.0)
    X, y = make_windows(s, lookback=3, horizon=1)
    assert X.shape == (17, 3)
    np.testing.assert_array_equal(X[0], [0, 1, 2])
    assert y[0] == 3


def test_chronological_split_no_leakage():
    s = np.sin(np.linspace(0, 20, 500)) * 10 + 50
    d = chronological_split(s, lookback=6, horizon=1)
    # scaling stats come from train only -> train mean ~ 0 after scaling
    assert abs(np.mean(d.X_train)) < 0.5
    # absolute index alignment is exact
    assert np.max(np.abs(d.inverse_y(d.y_test) - d.raw_series[d.test_target_idx])) < 1e-9


def test_subsample_train_keeps_order():
    s = np.arange(400.0)
    d = chronological_split(s, lookback=4, horizon=1)
    d2 = subsample_train(d, 50)
    assert len(d2.X_train) == 50
    np.testing.assert_array_equal(d2.X_train[0], d.X_train[0])

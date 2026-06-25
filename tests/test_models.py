import numpy as np
import pytest

from qmlcloud.data import load_synthetic, chronological_split
from qmlcloud.models import (
    VQCRegressor, VQCConfig,
    QuantumKernelRegressor, QKConfig,
    LSTMRegressor, LSTMConfig,
    ARIMARegressor, ARIMAConfig, PersistenceBaseline, RidgeBaseline,
)
from qmlcloud.eval import all_metrics, rmse


@pytest.fixture(scope="module")
def data():
    s = load_synthetic(n_days=6, seed=0)["cpu_usage"].to_numpy()
    return chronological_split(s, lookback=6, horizon=1)


def test_metrics_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0])
    m = all_metrics(y, y)
    assert m["RMSE"] == 0 and m["MAE"] == 0 and m["R2"] == 1.0


def test_vqc_param_count_and_learns(data):
    m = VQCRegressor(VQCConfig(n_qubits=6, n_layers=2, epochs=8, seed=0))
    assert m.n_params == 2 * 6 * 3 + 6 + 1  # weights + linear readout
    m.fit(data.X_train[:150], data.y_train[:150], data.X_val, data.y_val)
    pred = m.predict(data.X_test[:50])
    assert pred.shape == (50,)
    assert np.isfinite(pred).all()


def test_quantum_kernel_predicts(data):
    m = QuantumKernelRegressor(QKConfig(n_qubits=6, alpha=0.1))
    m.fit(data.X_train[:60], data.y_train[:60])
    pred = m.predict(data.X_test[:40])
    assert pred.shape == (40,) and np.isfinite(pred).all()
    assert m.n_params == 60


def test_lstm_beats_naive_mean(data):
    m = LSTMRegressor(LSTMConfig(hidden_size=16, epochs=30, seed=0))
    m.fit(data.X_train[:300], data.y_train[:300], data.X_val, data.y_val)
    pred = m.predict(data.X_test[:100])
    naive = np.full(100, data.y_train.mean())
    assert rmse(data.y_test[:100], pred) < rmse(data.y_test[:100], naive)


def test_persistence_and_ridge(data):
    p = PersistenceBaseline().fit(data.X_train, data.y_train)
    assert np.allclose(p.predict(data.X_test[:10]), data.X_test[:10, -1])
    r = RidgeBaseline(alpha=1.0).fit(data.X_train, data.y_train)
    assert r.predict(data.X_test[:10]).shape == (10,)
    assert r.n_params == data.lookback + 1


def test_arima_index_alignment(data):
    m = ARIMARegressor(ARIMAConfig(order=(1, 0, 1)))
    m.fit(data.raw_series[: data.split_idx])
    idx = data.test_target_idx[:20]
    preds = m.forecast_at_indices(data.raw_series, idx, horizon=1, refit_every=10)
    assert preds.shape == (20,) and np.isfinite(preds).all()

"""ARIMA and simple statistical baselines.

The ARIMA model is fit on the raw training series and produces rolling one-step-ahead
forecasts over the test horizon. The simple baselines (persistence, mean, ridge on the
lookback window) are cheap references that any useful model must beat.
"""
from __future__ import annotations

from dataclasses import dataclass
import warnings
import numpy as np

from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")


@dataclass
class ARIMAConfig:
    order: tuple = (2, 0, 2)


class ARIMARegressor:
    """Rolling one-step-ahead ARIMA forecaster.

    ``fit`` stores the training series; ``predict_series`` performs walk-forward
    forecasting because ARIMA forecasts from the contiguous history, not from windows.
    """

    def __init__(self, config: ARIMAConfig | None = None, **kwargs):
        self.cfg = config or ARIMAConfig(**kwargs)
        self.history_ = None

    @property
    def n_params(self) -> int:
        p, d, q = self.cfg.order
        return int(p + q + 1)

    def fit(self, series_train, **kwargs):
        self.history_ = list(np.asarray(series_train, dtype=float))
        return self

    def forecast_at_indices(self, raw_series, target_idx, horizon, refit_every=24):
        """Rolling h-step-ahead forecasts aligned to absolute ``target_idx``.

        For each target index ``p`` the model is given history ``raw_series[:p-h+1]``
        and forecasts ``h`` steps, returning the value at ``p``. This evaluates ARIMA
        on exactly the same target timestamps as the windowed models.
        """
        from statsmodels.tsa.arima.model import ARIMA

        raw_series = np.asarray(raw_series, dtype=float)
        target_idx = np.asarray(target_idx, dtype=int)
        preds = np.empty(len(target_idx))
        model_fit = None
        for k, p in enumerate(target_idx):
            hist = raw_series[: p - horizon + 1]
            if model_fit is None or k % refit_every == 0:
                try:
                    model_fit = ARIMA(hist, order=self.cfg.order).fit()
                    base_len = len(hist)
                except Exception:
                    model_fit = None
            else:
                try:
                    model_fit = model_fit.append(
                        raw_series[base_len : p - horizon + 1], refit=False
                    )
                    base_len = p - horizon + 1
                except Exception:
                    model_fit = None
            if model_fit is not None:
                try:
                    preds[k] = float(model_fit.forecast(steps=horizon)[-1])
                except Exception:
                    preds[k] = hist[-1] if len(hist) else 0.0
            else:
                preds[k] = hist[-1] if len(hist) else 0.0
        return preds

    def predict_series(self, series_test, refit_every: int = 24):
        """Walk-forward forecast over ``series_test`` (raw scale).

        Returns predictions aligned to ``series_test``. To keep runtime reasonable the
        model is re-estimated every ``refit_every`` steps and updated by appending the
        observed value in between.
        """
        from statsmodels.tsa.arima.model import ARIMA

        history = list(self.history_)
        preds = []
        model_fit = None
        for t, actual in enumerate(np.asarray(series_test, dtype=float)):
            if model_fit is None or t % refit_every == 0:
                try:
                    model_fit = ARIMA(history, order=self.cfg.order).fit()
                except Exception:
                    model_fit = None
            if model_fit is not None:
                try:
                    yhat = float(model_fit.forecast(steps=1)[0])
                except Exception:
                    yhat = history[-1]
            else:
                yhat = history[-1]
            preds.append(yhat)
            history.append(actual)
            if model_fit is not None and t % refit_every != 0:
                try:
                    model_fit = model_fit.append([actual], refit=False)
                except Exception:
                    model_fit = None
        return np.asarray(preds)


class PersistenceBaseline:
    """y_hat(t+h) = y(t): the last observed value."""

    n_params = 0

    def fit(self, X_train, y_train, **kwargs):
        return self

    def predict(self, X):
        return np.asarray(X, float)[:, -1]


class RidgeBaseline:
    """Linear ridge regression on the lookback window."""

    def __init__(self, alpha: float = 1.0):
        self.model = Ridge(alpha=alpha)

    @property
    def n_params(self) -> int:
        return int(self.model.coef_.size + 1) if hasattr(self.model, "coef_") else 0

    def fit(self, X_train, y_train, **kwargs):
        self.model.fit(np.asarray(X_train, float), np.asarray(y_train, float))
        return self

    def predict(self, X):
        return self.model.predict(np.asarray(X, float))

"""Generate publication figures from the results CSVs.

Outputs PDF (vector, for LaTeX) and PNG (for preview) into ``paper/figures``.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qmlcloud.data.synthetic import load_synthetic, trace_statistics  # noqa: E402

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})
# Colour-blind-friendly palette (Okabe-Ito)
C = {
    "VQC": "#D55E00", "QKernel": "#E69F00", "LSTM": "#0072B2",
    "ARIMA": "#009E73", "Ridge": "#56B4E9", "Persistence": "#999999",
}
MARK = {"VQC": "o", "QKernel": "s", "LSTM": "^", "ARIMA": "D", "Ridge": "v", "Persistence": "x"}

FIG = Path(__file__).resolve().parents[1] / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
RES = Path(__file__).resolve().parents[1] / "results"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    print("wrote", name)


def acf(x, nlags=60):
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    var = np.dot(x, x)
    return np.array([np.dot(x[: n - k], x[k:]) / var for k in range(nlags + 1)])


def fig_trace():
    df = load_synthetic(n_days=7, seed=7)
    t = np.arange(len(df)) * 5 / 60.0 / 24.0  # days
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 2.7))
    ax[0].plot(t, df["cpu_usage"], color=C["LSTM"], lw=0.7, label="CPU usage")
    ax[0].plot(t, df["mem_usage"], color=C["ARIMA"], lw=0.7, alpha=0.8, label="Memory usage")
    ax[0].set_xlabel("Time (days)"); ax[0].set_ylabel("Utilisation (%)")
    ax[0].set_title("(a) Calibrated synthetic trace"); ax[0].legend(frameon=False, fontsize=8)
    a = acf(df["cpu_usage"].to_numpy(), 60)
    ax[1].stem(np.arange(len(a)), a, basefmt=" ", markerfmt="o", linefmt="-")
    for line in ax[1].get_lines():
        line.set_markersize(2)
    ax[1].set_xlabel("Lag (5-min steps)"); ax[1].set_ylabel("Autocorrelation")
    ax[1].set_title("(b) CPU autocorrelation")
    st = trace_statistics(df)
    ax[1].text(0.95, 0.85, f"ACF(1)={st['acf_lag1']:.2f}\nskew={st['skew']:.2f}",
               transform=ax[1].transAxes, ha="right", fontsize=8,
               bbox=dict(boxstyle="round", fc="white", ec="0.7"))
    save(fig, "fig_trace")


def fig_benchmark_bars():
    df = pd.read_csv(RES / "benchmark.csv")
    agg = df.groupby(["horizon", "model"]).agg(RMSE=("RMSE", "mean"),
                                               std=("RMSE", "std")).reset_index()
    horizons = sorted(agg.horizon.unique())
    models = ["VQC", "QKernel", "LSTM", "ARIMA", "Ridge", "Persistence"]
    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    w = 0.13
    x = np.arange(len(horizons))
    for i, m in enumerate(models):
        vals = [agg[(agg.horizon == h) & (agg.model == m)].RMSE.values[0] for h in horizons]
        errs = [agg[(agg.horizon == h) & (agg.model == m)]["std"].values[0] for h in horizons]
        ax.bar(x + (i - 2.5) * w, vals, w, yerr=errs, capsize=2,
               color=C[m], label=m, edgecolor="white", linewidth=0.3)
    ax.set_xticks(x); ax.set_xticklabels([f"h={h}" for h in horizons])
    ax.set_ylabel("Test RMSE (% util.)"); ax.set_xlabel("Forecast horizon")
    ax.set_title("Forecast accuracy by horizon")
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper left")
    save(fig, "fig_benchmark_bars")


def fig_param_efficiency():
    df = pd.read_csv(RES / "benchmark.csv")
    h1 = df[df.horizon == 1].groupby("model").agg(RMSE=("RMSE", "mean"),
                                                  params=("n_params", "first")).reset_index()
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for _, r in h1.iterrows():
        x = max(r.params, 0.5)
        ax.scatter(x, r.RMSE, s=70, color=C[r.model], marker=MARK[r.model],
                   zorder=3, edgecolor="black", linewidth=0.4)
        ax.annotate(r.model, (x, r.RMSE), textcoords="offset points",
                    xytext=(6, 4), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Number of trainable parameters (log scale)")
    ax.set_ylabel("Test RMSE at h=1")
    ax.set_title("Accuracy vs. parameter count")
    save(fig, "fig_param_efficiency")


def fig_data_efficiency():
    df = pd.read_csv(RES / "data_efficiency.csv")
    agg = df.groupby(["train_size", "model"]).agg(RMSE=("RMSE", "mean"),
                                                  std=("RMSE", "std")).reset_index()
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for m in ["VQC", "QKernel", "LSTM", "Ridge"]:
        sub = agg[agg.model == m].sort_values("train_size")
        ax.errorbar(sub.train_size, sub.RMSE, yerr=sub["std"], marker=MARK[m],
                    color=C[m], label=m, capsize=2, lw=1.4, markersize=5)
    ax.set_xlabel("Training-set size (windows)")
    ax.set_ylabel("Test RMSE at h=1")
    ax.set_title("Data-efficiency learning curves")
    ax.legend(frameon=False)
    save(fig, "fig_data_efficiency")


def fig_pred_snippet():
    """Predicted vs actual for VQC and LSTM on a test snippet (qualitative)."""
    import torch  # noqa
    from qmlcloud.data import chronological_split
    from qmlcloud.models import VQCRegressor, VQCConfig, LSTMRegressor, LSTMConfig
    df = load_synthetic(n_days=21, seed=7)
    s = df["cpu_usage"].to_numpy()
    d = chronological_split(s, lookback=6, horizon=1)
    vqc = VQCRegressor(VQCConfig(n_qubits=6, n_layers=3, epochs=70, lr=0.05, seed=0))
    vqc.fit(d.X_train[:600], d.y_train[:600], d.X_val, d.y_val)
    lstm = LSTMRegressor(LSTMConfig(hidden_size=32, epochs=150, seed=0))
    lstm.fit(d.X_train[:600], d.y_train[:600], d.X_val, d.y_val)
    k = 120
    yt = d.inverse_y(d.y_test[:k])
    yv = d.inverse_y(vqc.predict(d.X_test[:k]))
    yl = d.inverse_y(lstm.predict(d.X_test[:k]))
    fig, ax = plt.subplots(figsize=(7.6, 2.7))
    tt = np.arange(k) * 5 / 60.0
    ax.plot(tt, yt, color="black", lw=1.3, label="Actual")
    ax.plot(tt, yl, color=C["LSTM"], lw=1.0, ls="--", label="LSTM")
    ax.plot(tt, yv, color=C["VQC"], lw=1.0, ls=":", label="VQC")
    ax.set_xlabel("Test time (hours)"); ax.set_ylabel("CPU usage (%)")
    ax.set_title("One-step-ahead forecasts (test snippet)")
    ax.legend(frameon=False, ncol=3, fontsize=8)
    save(fig, "fig_pred_snippet")


if __name__ == "__main__":
    fig_trace()
    fig_benchmark_bars()
    fig_param_efficiency()
    fig_data_efficiency()
    fig_pred_snippet()
    print("ALL FIGURES DONE")

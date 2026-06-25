"""Calibrated synthetic cloud-workload trace generator.

The generator produces per-VM CPU-usage (%) and memory-usage (%) time series whose
statistical properties are *calibrated to the documented characteristics* of the
Bitbrains GWA-T-12 ``fastStorage`` trace (Shen et al., CCGrid 2015) so that the
benchmark in this repository can be executed end-to-end without first downloading
the multi-gigabyte public archives.

Calibrated properties
----------------------
* Sampling interval of 5 minutes (the native Bitbrains resolution).
* Strong diurnal (24 h) seasonality plus a weaker weekly component, reflecting the
  business-hours/financial-reporting nature of the workload.
* Short-lag autocorrelation produced by an AR(1) latent component (utilisation is
  highly self-correlated minute to minute).
* Heavy-tailed, non-negative marginal with occasional bursts (log-normal noise plus
  Poisson-triggered spikes), matching the bursty CPU profile of real VMs.
* Positive CPU/memory cross-correlation.

The generator is *not* a claim of equivalence to the real trace; it is a controlled,
reproducible stand-in. Loaders for the genuine traces live alongside this module
(``bitbrains.py``, ``alibaba.py``, ``google_trace.py``) and expose the same
``load_*`` interface, so every experiment can be re-run on real data unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd

SAMPLE_MINUTES = 5
PER_DAY = (24 * 60) // SAMPLE_MINUTES        # 288 samples / day
PER_WEEK = PER_DAY * 7


@dataclass
class TraceConfig:
    """Configuration for a single synthetic VM trace."""

    n_days: float = 7.0
    sample_minutes: int = SAMPLE_MINUTES
    # seasonality
    diurnal_amp: float = 18.0       # peak-to-mean swing of the daily cycle (% pts)
    weekly_amp: float = 6.0         # weekend dampening amplitude (% pts)
    base_level: float = 28.0        # mean CPU utilisation (%)
    # autocorrelation (AR(1) latent process)
    ar_coef: float = 0.86
    ar_sigma: float = 4.0
    # burstiness
    burst_rate: float = 0.012       # prob. of a burst per sample
    burst_scale: float = 22.0       # mean burst magnitude (% pts)
    # observation noise
    noise_sigma: float = 2.2
    # memory coupling
    mem_base: float = 45.0
    mem_coupling: float = 0.55      # how strongly memory tracks CPU
    mem_noise_sigma: float = 2.8
    clip: tuple[float, float] = (0.0, 100.0)


def _ar1(n: int, coef: float, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Generate an AR(1) latent series."""
    x = np.zeros(n)
    eps = rng.normal(0.0, sigma, size=n)
    for t in range(1, n):
        x[t] = coef * x[t - 1] + eps[t]
    return x


def generate_vm_trace(
    cfg: TraceConfig | None = None,
    seed: int = 0,
    phase_shift: float | None = None,
) -> pd.DataFrame:
    """Generate one synthetic VM trace as a DataFrame.

    Returns columns: ``timestamp``, ``cpu_usage`` (%), ``mem_usage`` (%).
    """
    cfg = cfg or TraceConfig()
    rng = np.random.default_rng(seed)
    per_day = (24 * 60) // cfg.sample_minutes
    n = int(round(cfg.n_days * per_day))
    t = np.arange(n)

    phase = phase_shift if phase_shift is not None else rng.uniform(0, 2 * np.pi)
    diurnal = cfg.diurnal_amp * np.sin(2 * np.pi * t / per_day - np.pi / 2 + phase)
    weekly = cfg.weekly_amp * np.sin(2 * np.pi * t / (per_day * 7) + phase / 3)

    latent = _ar1(n, cfg.ar_coef, cfg.ar_sigma, rng)

    # Poisson-triggered heavy-tailed bursts.
    burst_mask = rng.random(n) < cfg.burst_rate
    bursts = burst_mask * rng.exponential(cfg.burst_scale, size=n)

    noise = rng.normal(0.0, cfg.noise_sigma, size=n)

    cpu = cfg.base_level + diurnal + weekly + latent + bursts + noise
    cpu = np.clip(cpu, *cfg.clip)

    # Memory tracks CPU with its own slow drift and noise.
    mem_drift = _ar1(n, 0.95, 1.4, rng)
    mem = (
        cfg.mem_base
        + cfg.mem_coupling * (cpu - cfg.base_level)
        + mem_drift
        + rng.normal(0.0, cfg.mem_noise_sigma, size=n)
    )
    mem = np.clip(mem, *cfg.clip)

    start = pd.Timestamp("2013-08-12 00:00:00")  # matches Bitbrains capture month
    ts = start + pd.to_timedelta(t * cfg.sample_minutes, unit="m")
    return pd.DataFrame({"timestamp": ts, "cpu_usage": cpu, "mem_usage": mem})


def load_synthetic(
    n_vms: int = 1,
    n_days: float = 14.0,
    target: str = "cpu_usage",
    seed: int = 0,
    cfg: TraceConfig | None = None,
) -> pd.DataFrame:
    """Public loader mirroring the real-trace loaders.

    For ``n_vms == 1`` returns a single VM trace. For ``n_vms > 1`` returns the
    mean (aggregate cluster) trace, which is the quantity an autoscaler forecasts.
    """
    cfg = cfg or TraceConfig(n_days=n_days)
    cfg.n_days = n_days
    frames = [generate_vm_trace(cfg, seed=seed + i) for i in range(n_vms)]
    if n_vms == 1:
        df = frames[0]
    else:
        agg = frames[0][["timestamp"]].copy()
        agg["cpu_usage"] = np.mean([f["cpu_usage"].to_numpy() for f in frames], axis=0)
        agg["mem_usage"] = np.mean([f["mem_usage"].to_numpy() for f in frames], axis=0)
        df = agg
    df.attrs["target"] = target
    df.attrs["source"] = "synthetic-bitbrains-calibrated"
    return df


def trace_statistics(df: pd.DataFrame, col: str = "cpu_usage") -> dict:
    """Summary statistics used to verify calibration (mean, std, skew, ACF lag-1)."""
    x = df[col].to_numpy()
    x0, x1 = x[:-1], x[1:]
    acf1 = float(np.corrcoef(x0, x1)[0, 1])
    return {
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "skew": float(pd.Series(x).skew()),
        "acf_lag1": acf1,
        "n": int(len(x)),
    }

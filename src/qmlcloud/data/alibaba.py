"""Loaders for the Alibaba Cluster Trace and Google Cluster Trace.

Both public archives store machine-level utilisation as long, machine-keyed tables.
These loaders resample a chosen machine (or the cluster mean) onto a fixed grid and
expose the same interface as the other loaders: ``timestamp``, ``cpu_usage`` (%),
``mem_usage`` (%).

Alibaba ``cluster-trace-v2018`` ``server_usage.csv`` columns (no header)::

    machine_id, time_stamp, cpu_util_percent, mem_util_percent, ...

Google ``clusterdata-2011-2`` task/machine usage exposes normalised CPU and memory
rates in [0, 1]; we rescale to percentages.

Download helpers live in ``data/download_data.py``.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

SAMPLE_MINUTES = 5


def _resample(df: pd.DataFrame, minutes: int = SAMPLE_MINUTES) -> pd.DataFrame:
    df = df.set_index("timestamp").sort_index()
    out = df.resample(f"{minutes}min").mean().interpolate("time").reset_index()
    return out


def load_alibaba(
    path: str | Path,
    machine_id: str | int | None = None,
    target: str = "cpu_usage",
    minutes: int = SAMPLE_MINUTES,
) -> pd.DataFrame:
    """Load the Alibaba ``server_usage`` trace for one machine or the cluster mean."""
    cols = ["machine_id", "time_stamp", "cpu_util_percent", "mem_util_percent"]
    df = pd.read_csv(path, header=None, usecols=[0, 1, 2, 3], names=cols)
    if machine_id is not None:
        df = df[df["machine_id"] == machine_id]
    else:
        df = df.groupby("time_stamp", as_index=False)[
            ["cpu_util_percent", "mem_util_percent"]
        ].mean()
    df["timestamp"] = pd.to_datetime(df["time_stamp"], unit="s", errors="coerce")
    out = pd.DataFrame(
        {
            "timestamp": df["timestamp"],
            "cpu_usage": pd.to_numeric(df["cpu_util_percent"], errors="coerce"),
            "mem_usage": pd.to_numeric(df["mem_util_percent"], errors="coerce"),
        }
    ).dropna(subset=["cpu_usage"])
    out = _resample(out, minutes)
    out.attrs["target"] = target
    out.attrs["source"] = "alibaba-cluster-trace-v2018"
    return out.reset_index(drop=True)


def load_google(
    path: str | Path,
    target: str = "cpu_usage",
    minutes: int = SAMPLE_MINUTES,
) -> pd.DataFrame:
    """Load a pre-aggregated Google cluster usage CSV.

    Expects columns ``start_time`` (microseconds), ``cpu_rate`` and
    ``canonical_memory_usage`` in [0, 1]; rescaled to percent.
    """
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["start_time"], unit="us", errors="coerce")
    out = pd.DataFrame(
        {
            "timestamp": df["timestamp"],
            "cpu_usage": 100.0 * pd.to_numeric(df["cpu_rate"], errors="coerce"),
            "mem_usage": 100.0
            * pd.to_numeric(df["canonical_memory_usage"], errors="coerce"),
        }
    ).dropna(subset=["cpu_usage"])
    out = _resample(out, minutes)
    out.attrs["target"] = target
    out.attrs["source"] = "google-clusterdata-2011-2"
    return out.reset_index(drop=True)

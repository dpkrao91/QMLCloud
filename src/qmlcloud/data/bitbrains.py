"""Loader for the real Bitbrains GWA-T-12 ``fastStorage`` trace.

Schema of each per-VM CSV (semicolon-separated) in the public archive::

    Timestamp [ms] ; CPU cores ; CPU capacity provisioned [MHZ] ;
    CPU usage [MHZ] ; CPU usage [%] ; Memory capacity provisioned [KB] ;
    Memory usage [KB] ; Disk read throughput [KB/s] ; Disk write throughput [KB/s] ;
    Network received throughput [KB/s] ; Network transmitted throughput [KB/s]

This loader reads either a single VM CSV or aggregates a directory of VM CSVs into a
cluster-level mean trace. The output matches ``load_synthetic``: a DataFrame with
``timestamp``, ``cpu_usage`` (%), ``mem_usage`` (%).

Download with ``python data/download_data.py --dataset bitbrains`` (requires internet
access to the Grid Workloads Archive, which is outside the offline sandbox).
"""
from __future__ import annotations

from pathlib import Path
import glob
import numpy as np
import pandas as pd

CPU_PCT = "CPU usage [%]"
MEM_USAGE = "Memory usage [KB]"
MEM_PROV = "Memory capacity provisioned [KB]"
TS = "Timestamp [ms]"


def _read_one(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    df.columns = [c.strip() for c in df.columns]
    ts = pd.to_datetime(df[TS], unit="s", errors="coerce")
    cpu = pd.to_numeric(df[CPU_PCT], errors="coerce")
    if MEM_USAGE in df and MEM_PROV in df:
        mem = 100.0 * pd.to_numeric(df[MEM_USAGE], errors="coerce") / pd.to_numeric(
            df[MEM_PROV], errors="coerce"
        ).replace(0, np.nan)
    else:
        mem = pd.Series(np.nan, index=df.index)
    out = pd.DataFrame({"timestamp": ts, "cpu_usage": cpu, "mem_usage": mem}).dropna(
        subset=["cpu_usage"]
    )
    return out.reset_index(drop=True)


def load_bitbrains(
    path: str | Path,
    target: str = "cpu_usage",
    max_vms: int | None = 200,
    aggregate: bool = True,
) -> pd.DataFrame:
    """Load a Bitbrains trace.

    Parameters
    ----------
    path : file or directory of fastStorage CSVs.
    aggregate : if ``path`` is a directory, average across VMs to get a cluster trace.
    max_vms : cap on the number of VM files to read when aggregating.
    """
    p = Path(path)
    if p.is_file():
        df = _read_one(p)
    else:
        files = sorted(glob.glob(str(p / "*.csv")))
        if not files:
            raise FileNotFoundError(f"No CSV files found under {p}")
        if max_vms:
            files = files[:max_vms]
        frames = [_read_one(f) for f in files]
        if aggregate:
            # Align on a common timestamp grid and average.
            base = frames[0][["timestamp"]].copy()
            cpu = np.nanmean(
                [f["cpu_usage"].to_numpy()[: len(base)] for f in frames], axis=0
            )
            mem = np.nanmean(
                [f["mem_usage"].to_numpy()[: len(base)] for f in frames], axis=0
            )
            df = base.iloc[: len(cpu)].copy()
            df["cpu_usage"] = cpu
            df["mem_usage"] = mem
        else:
            df = frames[0]
    df.attrs["target"] = target
    df.attrs["source"] = "bitbrains-gwa-t-12-faststorage"
    return df.reset_index(drop=True)

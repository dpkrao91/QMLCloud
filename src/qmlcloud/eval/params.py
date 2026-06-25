"""Helpers for capturing reproducibility metadata."""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path


def run_metadata(extra: dict | None = None) -> dict:
    import numpy as np
    meta = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
    }
    for pkg in ["pennylane", "torch", "sklearn", "statsmodels", "pandas"]:
        try:
            mod = __import__("sklearn" if pkg == "sklearn" else pkg)
            meta[pkg] = getattr(mod, "__version__", "unknown")
        except Exception:
            meta[pkg] = "not-installed"
    if extra:
        meta.update(extra)
    return meta


def save_json(obj: dict, path: str | Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)

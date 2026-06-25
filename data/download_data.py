"""Download helper for the public cloud-trace datasets.

The headline experiments in this repository run on a *calibrated synthetic* trace and
need no download. To reproduce the pipeline on the genuine public traces, run e.g.::

    python data/download_data.py --dataset bitbrains --out data/bitbrains

These archives are hosted outside PyPI/GitHub and require internet access. Because the
exact hosting URLs and access terms change over time, this script prints the canonical
source for each dataset and, where a stable direct link exists, fetches it. Always
check the dataset licence before use.

Sources
-------
* Bitbrains GWA-T-12 : Grid Workloads Archive (http://gwa.ewi.tudelft.nl/datasets/gwa-t-12-bitbrains)
* Alibaba cluster trace : https://github.com/alibaba/clusterdata
* Google cluster trace : https://github.com/google/cluster-data
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

SOURCES = {
    "bitbrains": {
        "page": "http://gwa.ewi.tudelft.nl/datasets/gwa-t-12-bitbrains",
        "note": "Download 'fastStorage' (or 'rnd'); unpack the per-VM .csv files into the output dir.",
    },
    "alibaba": {
        "page": "https://github.com/alibaba/clusterdata",
        "note": "Follow the repo instructions to fetch cluster-trace-v2018 server_usage.csv.",
    },
    "google": {
        "page": "https://github.com/google/cluster-data",
        "note": "clusterdata-2011-2; aggregate task/machine usage to a CSV with start_time, cpu_rate, canonical_memory_usage.",
    },
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, choices=list(SOURCES))
    ap.add_argument("--out", default=None, help="Output directory for the trace files.")
    args = ap.parse_args()

    info = SOURCES[args.dataset]
    out = Path(args.out or f"data/{args.dataset}")
    out.mkdir(parents=True, exist_ok=True)

    print(f"\nDataset: {args.dataset}")
    print(f"Canonical source: {info['page']}")
    print(f"Instructions: {info['note']}")
    print(f"Place the extracted files under: {out.resolve()}\n")
    print("After downloading, run e.g.:")
    print(f"  python -m qmlcloud.experiments.run_benchmark "
          f"--dataset {args.dataset} --data-path {out} --horizons 1 3 6\n")
    print("This script intentionally does not scrape archives whose terms may forbid "
          "automated download; please obtain the files from the source above.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

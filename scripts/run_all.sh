#!/usr/bin/env bash
# Reproduce every result and figure in the paper.
# Usage: bash scripts/run_all.sh
set -euo pipefail
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/src"

echo "==> [1/3] Main benchmark (3 horizons x 3 seeds)"
python -m qmlcloud.experiments.run_benchmark \
  --dataset synthetic --n-days 21 --lookback 6 \
  --horizons 1 3 6 --seeds 0 1 2 \
  --test-cap 250 --train-cap 600 --qk-train-cap 200 \
  --vqc-layers 3 --vqc-epochs 70 --vqc-lr 0.05 \
  --lstm-hidden 32 --lstm-epochs 150 \
  --out results/benchmark.csv

echo "==> [2/3] Data-efficiency learning curves"
python -m qmlcloud.experiments.data_efficiency \
  --train-sizes 50 100 200 400 600 --seeds 0 1 2 \
  --models VQC LSTM Ridge QKernel \
  --out results/data_efficiency.csv

echo "==> [3/3] Figures"
python scripts/make_figures.py

echo "Done. Results in results/, figures in paper/figures/."

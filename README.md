# Quantum Machine Learning for Cloud Workload Forecasting

An **honest, reproducible** benchmark asking a single, testable question:

> Can a *small* variational quantum circuit (VQC) match classical accuracy on cloud
> CPU/memory demand forecasting with **far fewer parameters**, and does that frugality
> translate into better **data efficiency**?

We compare a 6-qubit **VQC** and a **fidelity quantum-kernel** regressor (PennyLane)
against an **LSTM**, **ARIMA**, **ridge regression**, and a **persistence** baseline,
all consuming identical lookback windows under a strict chronological protocol.

**Headline finding (the honest part).** On strongly autocorrelated cloud utilisation,
the parameter-frugality claim *holds* — a 61-parameter VQC forecasts within ~11% of the
best one-step RMSE versus the LSTM's 4,513 parameters — but the data-efficiency claim
*does not*: linear/recurrent models are near-optimal from ~50–100 samples while the VQC
needs an order of magnitude more data and never overtakes them. The training-free quantum
kernel is more sample-efficient than the VQC but remains classically dominated. This is a
deliberately baseline-honest result, with persistence and ridge always in the table.

The full write-up is in [`paper/main.pdf`](paper/main.pdf) (Springer Nature format).

---

## Results at a glance

Main benchmark (Bitbrains-calibrated trace, mean over 3 seeds; RMSE in % utilisation):

| Horizon | VQC (61p) | Q-kernel (200p) | LSTM (4513p) | ARIMA (5p) | Ridge (7p) | Persistence |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 5 min  | 5.83 | 5.75 | 5.28 | **5.24** | 5.29 | 5.41 |
| 15 min | 7.92 | 7.51 | 7.36 | **7.21** | 7.30 | 7.54 |
| 30 min | 9.96 | 9.33 | 9.19 | 8.84 | **8.76** | 9.28 |

Data-efficiency learning curve at 5-min horizon (test RMSE vs. #training windows):

| Train size | VQC | Q-kernel | LSTM | Ridge |
|:--:|:--:|:--:|:--:|:--:|
| 50  | 12.57 | 9.13 | 6.94 | **5.50** |
| 100 |  9.07 | 7.30 | **5.33** | 5.40 |
| 200 |  6.53 | 5.75 | 5.31 | **5.22** |
| 600 |  5.83 | 5.66 | 5.28 | 5.29 |

---

## Important note on data

The trace hosts (TU Delft GWA, Kaggle, Google/Alibaba storage) are large and gated, so
the **bundled, runnable experiments use a calibrated synthetic generator** whose
statistical properties are matched to the documented Bitbrains GWA-T-12 `fastStorage`
trace: 5-minute sampling, diurnal + weekly seasonality, AR(1) short-lag autocorrelation
(lag-1 ACF ≈ 0.92), heavy-tailed bursts, and coupled CPU/memory. It is a controlled
**stand-in, not a claim of equivalence**.

The repository also ships **working loaders for the real public traces** with the correct
schemas, exposing the same interface, so every experiment re-runs unchanged on genuine
data:

```bash
python data/download_data.py --dataset bitbrains --out data/bitbrains
python -m qmlcloud.experiments.run_benchmark --dataset bitbrains --data-path data/bitbrains
```

The central scientific question is dataset-agnostic and testable on both.

---

## Installation

```bash
git clone <your-fork-url> qml-cloud-forecasting
cd qml-cloud-forecasting
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# or install as a package:
pip install -e .
```

Python ≥ 3.10. CPU is sufficient (all quantum circuits run on PennyLane's
`default.qubit` statevector simulator).

---

## Reproduce everything

```bash
bash scripts/run_all.sh        # benchmark + learning curves + figures (~25 min CPU)
bash scripts/build_paper.sh    # compile paper/main.pdf (needs TeX Live + texlive-publishers)
```

Both experiment scripts are **seeded and resumable**: re-running continues from the last
completed (model, horizon, seed) entry, so an interrupted run loses no work.

Run a single piece:

```bash
# main benchmark
python -m qmlcloud.experiments.run_benchmark --horizons 1 3 6 --seeds 0 1 2

# data-efficiency curves
python -m qmlcloud.experiments.data_efficiency --train-sizes 50 100 200 400 600

# figures from existing results
python scripts/make_figures.py
```

---

## Repository layout

```
qml-cloud-forecasting/
├── src/qmlcloud/
│   ├── data/            # synthetic generator + real loaders + windowing/splitting
│   │   ├── synthetic.py        # calibrated Bitbrains-like generator
│   │   ├── bitbrains.py        # real GWA-T-12 fastStorage loader
│   │   ├── alibaba.py          # Alibaba + Google loaders
│   │   └── windowing.py        # chronological split, no-leakage scaling
│   ├── models/
│   │   ├── vqc.py              # variational quantum circuit (data re-uploading)
│   │   ├── quantum_kernel.py   # fidelity quantum kernel + kernel ridge
│   │   ├── lstm.py             # PyTorch LSTM
│   │   └── arima.py            # ARIMA + persistence + ridge baselines
│   ├── eval/                   # metrics + reproducibility metadata
│   └── experiments/
│       ├── run_benchmark.py    # main accuracy benchmark
│       └── data_efficiency.py  # learning-curve experiment
├── scripts/            # run_all.sh, build_paper.sh, make_figures.py
├── tests/              # pytest suite (data, models, metrics, alignment)
├── configs/default.yaml
├── data/download_data.py
├── results/            # output CSVs + run metadata (committed)
├── paper/              # Springer Nature LaTeX source + main.pdf + figures
└── .github/workflows/  # CI
```

---

## Methodology in brief

- **Task.** Predict CPU utilisation `h` steps ahead (h ∈ {1,3,6} = 5/15/30 min) from a
  6-step lookback window. All models receive identical windows.
- **No leakage.** Standardisation statistics are estimated on the training partition only;
  metrics are computed on the original % scale. ARIMA is evaluated at the *exact same*
  target timestamps as the windowed models (verified to 1e-15 in tests).
- **VQC.** 6 qubits, 3 data-re-uploading layers, `tanh`-bounded angle encoding, per-qubit
  linear readout → 61 trainable parameters; Adam + early stopping.
- **Quantum kernel.** 6-qubit angle+entanglement fidelity kernel inside kernel ridge; no
  trained circuit parameters.
- **Fairness.** Trainable learners share a fixed training-window budget; 3 seeds; held-out
  test set; persistence and ridge always reported.

---

## Testing

```bash
pytest tests/ -q
```

Covers the generator's calibration, window alignment, no-leakage splitting, parameter
counts, that each learner beats a naive mean, and exact ARIMA index alignment.

---

## Citing

If you use this benchmark, please cite the accompanying paper (see `paper/main.pdf`) and
the underlying tools: PennyLane, PyTorch, scikit-learn, statsmodels, and the original
trace datasets (Bitbrains GWA-T-12, Alibaba, Google).

## License

MIT — see [`LICENSE`](LICENSE).

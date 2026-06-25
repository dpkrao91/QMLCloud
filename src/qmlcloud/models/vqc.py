"""Variational Quantum Circuit (VQC) regressor for one-step-ahead forecasting.

Design
------
* ``n_qubits`` wires, one lag of the lookback window angle-encoded per wire.
* Optional **data re-uploading**: the encoding layer is repeated ``n_layers`` times,
  interleaved with trainable ``StronglyEntanglingLayers``. Re-uploading raises the
  expressivity of a *small* circuit without adding many parameters, which is exactly
  the lever this study probes.
* Readout: expectation value of Pauli-Z on wire 0, passed through a trainable affine
  map ``w * <Z> + b`` so the bounded circuit output can reach the target scale.

The model exposes ``fit`` / ``predict`` / ``n_params`` so it is a drop-in alongside
the classical baselines. Execution is **broadcasted** over the batch dimension for
speed on the ``default.qubit`` simulator.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp


@dataclass
class VQCConfig:
    n_qubits: int = 6
    n_layers: int = 3
    reupload: bool = True
    lr: float = 0.05
    epochs: int = 120
    batch_size: int = 64
    seed: int = 0
    early_stopping_patience: int = 20
    encoding_scale: float = np.pi / 2  # tanh-bounded angles in (-pi/2, pi/2)


class VQCRegressor:
    def __init__(self, config: VQCConfig | None = None, **kwargs):
        self.cfg = config or VQCConfig(**kwargs)
        self.n_qubits = self.cfg.n_qubits
        self._build()
        self.weights_ = None
        self.readout_ = None
        self.history_ = {"train_loss": [], "val_loss": []}

    def _build(self):
        dev = qml.device("default.qubit", wires=self.n_qubits)
        n_layers = self.cfg.n_layers
        scale = self.cfg.encoding_scale
        reupload = self.cfg.reupload

        @qml.qnode(dev, diff_method="backprop")
        def circuit(x, weights):
            # x: (..., n_qubits) standardized features. Bounded, monotonic encoding:
            # angles = scale * tanh(x) keeps rotations inside the injective region of
            # the sinusoids and avoids aliasing for large standardized values.
            ang = scale * pnp.tanh(x)
            for l in range(n_layers):
                if l == 0 or reupload:
                    qml.AngleEmbedding(ang, wires=range(self.n_qubits), rotation="Y")
                qml.StronglyEntanglingLayers(
                    weights[l][None], wires=range(self.n_qubits)
                )
            return [qml.expval(qml.PauliZ(w)) for w in range(self.n_qubits)]

        self.circuit = circuit
        # weights shape: (n_layers, n_qubits, 3) for StronglyEntanglingLayers
        self.weight_shape = (n_layers, self.n_qubits, 3)

    def _init_params(self, rng):
        w = 0.1 * rng.standard_normal(self.weight_shape)
        # readout: linear combination over per-qubit <Z> expectations + bias
        readout = np.concatenate([rng.normal(0, 0.3, self.n_qubits), [0.0]])
        return pnp.array(w, requires_grad=True), pnp.array(readout, requires_grad=True)

    def _forward(self, X, weights, readout):
        out = self.circuit(pnp.array(X), weights)  # list of (batch,) expvals
        zvec = pnp.stack(out, axis=-1)  # (batch, n_qubits)
        return zvec @ readout[:-1] + readout[-1]

    @property
    def n_params(self) -> int:
        return int(np.prod(self.weight_shape)) + self.n_qubits + 1  # + linear readout

    def fit(self, X_train, y_train, X_val=None, y_val=None, verbose=False):
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed)
        weights, readout = self._init_params(rng)
        opt = qml.AdamOptimizer(stepsize=cfg.lr)

        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train, dtype=float)
        n = len(X_train)

        def loss_fn(weights, readout, Xb, yb):
            pred = self._forward(Xb, weights, readout)
            return pnp.mean((pred - yb) ** 2)

        best_val = np.inf
        best = (weights, readout)
        patience = 0
        for epoch in range(cfg.epochs):
            perm = rng.permutation(n)
            for s in range(0, n, cfg.batch_size):
                idx = perm[s : s + cfg.batch_size]
                Xb = pnp.array(X_train[idx])
                yb = pnp.array(y_train[idx])
                (weights, readout), _ = opt.step_and_cost(
                    lambda w, r: loss_fn(w, r, Xb, yb), weights, readout
                )

            tr_loss = float(loss_fn(weights, readout, pnp.array(X_train), pnp.array(y_train)))
            self.history_["train_loss"].append(tr_loss)
            if X_val is not None and len(X_val):
                vl = float(
                    loss_fn(weights, readout, pnp.array(X_val), pnp.array(np.asarray(y_val, float)))
                )
                self.history_["val_loss"].append(vl)
                if vl < best_val - 1e-5:
                    best_val, best, patience = vl, (weights.copy(), readout.copy()), 0
                else:
                    patience += 1
                    if patience >= cfg.early_stopping_patience:
                        if verbose:
                            print(f"  early stop @ epoch {epoch} (val={best_val:.4f})")
                        break
            else:
                best = (weights.copy(), readout.copy())
            if verbose and epoch % 20 == 0:
                print(f"  epoch {epoch:3d}  train={tr_loss:.4f}")

        self.weights_, self.readout_ = best
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        out = self._forward(pnp.array(X), self.weights_, self.readout_)
        return np.asarray(out, dtype=float)

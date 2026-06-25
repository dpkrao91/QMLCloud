"""Quantum-kernel regression for forecasting.

A fidelity (quantum) kernel is computed from a shallow embedding circuit:

    K(x, x') = |<phi(x') | phi(x)>|^2

where ``|phi(x)>`` is produced by angle-encoding the lookback window (optionally with
``IQPEmbedding`` for richer, entangling feature maps). The kernel is then used inside
classical **kernel ridge regression**. This isolates the contribution of the quantum
feature map from any variational training and gives a second, training-light quantum
baseline.

The model has **no trainable circuit parameters**; its only hyper-parameter is the
ridge regularisation ``alpha`` (and the embedding choice). We report the kernel-matrix
size as its effective parameter count proxy.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pennylane as qml


@dataclass
class QKConfig:
    n_qubits: int = 6
    embedding: str = "angle"   # "angle" or "iqp"
    reps: int = 1
    alpha: float = 0.05
    encoding_scale: float = 0.6


class QuantumKernelRegressor:
    def __init__(self, config: QKConfig | None = None, **kwargs):
        self.cfg = config or QKConfig(**kwargs)
        self.n_qubits = self.cfg.n_qubits
        self._build()
        self.X_train_ = None
        self.dual_coef_ = None

    def _build(self):
        dev = qml.device("default.qubit", wires=self.n_qubits)
        scale = self.cfg.encoding_scale
        reps = self.cfg.reps
        emb = self.cfg.embedding

        def feature_map(x):
            # Bounded, monotonic encoding (matches the VQC) for stable kernels.
            ang = scale * np.tanh(x)
            if emb == "iqp":
                qml.IQPEmbedding(ang, wires=range(self.n_qubits), n_repeats=reps)
            else:
                for _ in range(reps):
                    qml.AngleEmbedding(ang, wires=range(self.n_qubits), rotation="Y")
                    for i in range(self.n_qubits - 1):
                        qml.CNOT(wires=[i, i + 1])

        @qml.qnode(dev)
        def kernel_circuit(x1, x2):
            feature_map(x1)
            qml.adjoint(feature_map)(x2)
            return qml.probs(wires=range(self.n_qubits))

        self._kernel_circuit = kernel_circuit

    def _kernel(self, x1, x2) -> float:
        probs = self._kernel_circuit(np.asarray(x1, float), np.asarray(x2, float))
        return float(probs[0])  # |<phi(x2)|phi(x1)>|^2

    def _gram(self, A, B):
        A = np.asarray(A, float)
        B = np.asarray(B, float)
        B_t = np.asarray(B, float)
        K = np.empty((len(A), len(B)))
        # Broadcast over B for each row of A: one simulator call per row instead of
        # len(A) * len(B) calls.
        for i in range(len(A)):
            a_tiled = np.tile(A[i], (len(B), 1))
            probs = self._kernel_circuit(a_tiled, B_t)  # (len(B), 2**n)
            K[i] = np.asarray(probs)[:, 0]
        return K

    @property
    def n_params(self) -> int:
        # Kernel ridge has one dual coefficient per training point.
        return 0 if self.X_train_ is None else int(len(self.X_train_))

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        X_train = np.asarray(X_train, float)
        y_train = np.asarray(y_train, float)
        self.X_train_ = X_train
        K = self._gram(X_train, X_train)
        n = len(X_train)
        self.dual_coef_ = np.linalg.solve(K + self.cfg.alpha * np.eye(n), y_train)
        return self

    def predict(self, X):
        K = self._gram(np.asarray(X, float), self.X_train_)
        return K @ self.dual_coef_

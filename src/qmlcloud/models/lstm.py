"""LSTM regressor for one-step-ahead forecasting (PyTorch).

Kept deliberately small so the parameter-efficiency comparison against the VQC is
meaningful: a single LSTM layer with a configurable hidden size feeding a linear head.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

import torch
import torch.nn as nn


@dataclass
class LSTMConfig:
    hidden_size: int = 32
    num_layers: int = 1
    lr: float = 0.01
    epochs: int = 200
    batch_size: int = 64
    seed: int = 0
    early_stopping_patience: int = 25


class _Net(nn.Module):
    def __init__(self, hidden_size, num_layers):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1, hidden_size=hidden_size, num_layers=num_layers, batch_first=True
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):  # x: (B, L, 1)
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class LSTMRegressor:
    def __init__(self, config: LSTMConfig | None = None, **kwargs):
        self.cfg = config or LSTMConfig(**kwargs)
        torch.manual_seed(self.cfg.seed)
        self.net = _Net(self.cfg.hidden_size, self.cfg.num_layers)
        self.history_ = {"train_loss": [], "val_loss": []}

    @property
    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))

    def _to_seq(self, X):
        X = np.asarray(X, dtype=np.float32)
        return torch.from_numpy(X).unsqueeze(-1)  # (N, L, 1)

    def fit(self, X_train, y_train, X_val=None, y_val=None, verbose=False):
        cfg = self.cfg
        Xt = self._to_seq(X_train)
        yt = torch.from_numpy(np.asarray(y_train, np.float32))
        opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr)
        loss_fn = nn.MSELoss()
        n = len(Xt)
        g = torch.Generator().manual_seed(cfg.seed)

        has_val = X_val is not None and len(X_val)
        if has_val:
            Xv = self._to_seq(X_val)
            yv = torch.from_numpy(np.asarray(y_val, np.float32))

        best_val, best_state, patience = np.inf, None, 0
        for epoch in range(cfg.epochs):
            self.net.train()
            perm = torch.randperm(n, generator=g)
            for s in range(0, n, cfg.batch_size):
                idx = perm[s : s + cfg.batch_size]
                opt.zero_grad()
                pred = self.net(Xt[idx])
                loss = loss_fn(pred, yt[idx])
                loss.backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                tr = float(loss_fn(self.net(Xt), yt))
                self.history_["train_loss"].append(tr)
                if has_val:
                    vl = float(loss_fn(self.net(Xv), yv))
                    self.history_["val_loss"].append(vl)
                    if vl < best_val - 1e-6:
                        best_val, best_state, patience = vl, {
                            k: v.clone() for k, v in self.net.state_dict().items()
                        }, 0
                    else:
                        patience += 1
                        if patience >= cfg.early_stopping_patience:
                            break
            if verbose and epoch % 25 == 0:
                print(f"  epoch {epoch:3d} train={tr:.4f}")
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    def predict(self, X):
        self.net.eval()
        with torch.no_grad():
            return self.net(self._to_seq(X)).numpy()

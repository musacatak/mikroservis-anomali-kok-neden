"""LSTM otokodlayıcı ile anomali tespiti (Malhotra ve ark., 2016 tarzı).

Her t anı için X[t-w+1 .. t] penceresi yeniden kurulur; skor, son adımdaki
özellik başına mutlak hatanın k'ıncı en büyüğüdür (robust_z ile aynı oylama).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .detection import Detector, floored_scale


class _AE(nn.Module):
    def __init__(self, n_features: int, hidden: int):
        super().__init__()
        self.enc = nn.LSTM(n_features, hidden, batch_first=True)
        self.dec = nn.LSTM(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_features)

    def forward(self, x):
        _, (h, _) = self.enc(x)
        z = h[-1].unsqueeze(1).repeat(1, x.shape[1], 1)
        y, _ = self.dec(z)
        return self.out(y)


def windows(X: np.ndarray, w: int) -> np.ndarray:
    """Her satırın kendisiyle biten w uzunluklu penceresi (başta ilk satır tekrarlanır)."""
    pad = np.repeat(X[:1], w - 1, axis=0)
    Xp = np.vstack([pad, X])
    return np.lib.stride_tricks.sliding_window_view(Xp, w, axis=0).transpose(0, 2, 1)


class LSTMAEDetector(Detector):
    name = "lstm_ae"
    quantile = 0.99
    margin = 1.5
    persistence = 10

    def __init__(self, window: int = 20, hidden: int = 32, epochs: int = 40, k: int = 5,
                 lr: float = 1e-2, clip: float = 10.0, seed: int = 0):
        self.window, self.hidden, self.epochs, self.k = window, hidden, epochs, k
        self.lr, self.clip, self.seed = lr, clip, seed

    def _transform(self, X):
        return np.clip((X - self.med_) / self.scale_, -self.clip, self.clip).astype(np.float32)

    def fit(self, X):
        torch.manual_seed(self.seed)
        self.med_, self.scale_ = floored_scale(X)
        W = torch.from_numpy(windows(self._transform(X), self.window).copy())
        self.model_ = _AE(X.shape[1], self.hidden)
        opt = torch.optim.Adam(self.model_.parameters(), lr=self.lr)
        self.model_.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            loss = nn.functional.mse_loss(self.model_(W), W)
            loss.backward()
            opt.step()
        self.model_.eval()
        return self

    def score(self, X):
        W = torch.from_numpy(windows(self._transform(X), self.window).copy())
        with torch.no_grad():
            err = (self.model_(W)[:, -1, :] - W[:, -1, :]).abs().numpy()
        k = min(self.k, err.shape[1])
        return np.partition(err, -k, axis=1)[:, -k]

from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn


class CNN1DJudge:
    def __init__(self, seed=0, epochs=150, lr=1e-2, weight_decay=1e-3):
        self.seed = seed
        self.epochs = epochs
        self.lr = lr
        self.wd = weight_decay
        self.net = None

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.net = nn.Sequential(
            nn.Conv1d(1, 8, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(8, 8, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(8, 2))
        self.mu = X.mean(0)
        self.sd = np.maximum(X.std(0), 1e-9)
        Xt = torch.tensor(((X - self.mu) / self.sd)[:, None, :],
                          dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.long)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr,
                               weight_decay=self.wd)
        lossf = nn.CrossEntropyLoss()
        self.net.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            loss = lossf(self.net(Xt), yt)
            loss.backward()
            opt.step()
        self.net.eval()
        return self

    def _logits(self, X):
        Xt = torch.tensor(((X - self.mu) / self.sd)[:, None, :],
                          dtype=torch.float32)
        with torch.no_grad():
            return self.net(Xt).numpy()

    def predict(self, X):
        return self._logits(X).argmax(1)

    def predict_proba(self, X):
        z = self._logits(X)
        e = np.exp(z - z.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def score(self, X, y):
        return float((self.predict(X) == np.asarray(y)).mean())

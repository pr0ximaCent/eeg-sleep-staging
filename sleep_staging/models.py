"""A simple baseline on brain-wave power, and a small neural network."""

import copy

import numpy as np
import torch
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from .data import RATE

BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 12), "sigma": (12, 16), "beta": (16, 30)}


def band_power(x):
    """Share of the signal's power in each brain-wave band, plus overall log power."""
    freq, power = welch(x, fs=RATE, nperseg=4 * RATE, axis=-1)
    total = power[..., (freq >= 0.5) & (freq < 30)].sum(-1)
    parts = [power[..., (freq >= lo) & (freq < hi)].sum(-1) / (total + 1e-12) for lo, hi in BANDS.values()]
    return np.concatenate([*parts, np.log(total + 1e-12)], axis=1)


class BandPowerModel:
    """Logistic regression on band power. Fast, and easy to explain."""

    def fit(self, x, y, x_val, y_val):
        self.model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        self.model.fit(band_power(x), y)
        return self

    def predict(self, x):
        return self.model.predict(band_power(x))


def build_cnn(n_channels=2, n_classes=5):
    def block(n_in, n_out, width, stride=1):
        return [nn.Conv1d(n_in, n_out, width, stride, width // 2, bias=False), nn.BatchNorm1d(n_out), nn.ReLU()]

    return nn.Sequential(
        *block(n_channels, 32, 51, 5),  # half-second filters, long enough to see slow waves
        nn.MaxPool1d(4),
        *block(32, 64, 9),
        nn.MaxPool1d(4),
        *block(64, 128, 9),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Dropout(0.5),
        nn.Linear(128, n_classes),
    )


class CNNModel:
    """Learns its own filters from the raw signal. Keeps the best validation epoch."""

    def __init__(self, epochs=20, lr=1e-3, batch_size=128, seed=0):
        self.epochs, self.lr, self.batch_size, self.seed = epochs, lr, batch_size, seed
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def fit(self, x, y, x_val, y_val):
        torch.manual_seed(self.seed)
        self.net = build_cnn(x.shape[1]).to(self.device)
        x, y = torch.from_numpy(x), torch.from_numpy(y)
        counts = torch.bincount(y, minlength=5).float()
        # Rare stages such as N1 count for more, but not in full proportion.
        weight = (counts.sum() / counts.clamp(min=1)).sqrt()
        loss_fn = nn.CrossEntropyLoss(weight=(weight / weight.mean()).to(self.device))
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-2)
        best, best_state = -1.0, None
        for _ in range(self.epochs):
            self.net.train()
            for idx in torch.randperm(len(x)).split(self.batch_size):
                if len(idx) < 2:
                    continue  # batch norm needs at least two examples
                opt.zero_grad()
                loss_fn(self.net(x[idx].to(self.device)), y[idx].to(self.device)).backward()
                opt.step()
            score = f1_score(y_val, self.predict(x_val), average="macro", zero_division=0)
            if score > best:
                best, best_state = score, copy.deepcopy(self.net.state_dict())
        self.net.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def predict(self, x):
        self.net.eval()
        batches = torch.from_numpy(x).split(512)
        return torch.cat([self.net(b.to(self.device)).argmax(1).cpu() for b in batches]).numpy()


MODELS = {"bandpower": BandPowerModel, "cnn": CNNModel}

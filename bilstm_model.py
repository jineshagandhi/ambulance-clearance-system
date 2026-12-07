"""
bilstm_model.py — Attention-augmented bidirectional LSTM
=========================================================
Architecture::

    observed offsets (B, SEQ_LEN, 2)
        → MLP embedding (2 → 32 → 64)
        → 2-layer BiLSTM (hidden 64 per direction)
        → temporal attention (softmax over time)  → context (B, 256)
        → MLP decoder → correction (B, PRED_LEN, 2)
    prediction = constant-velocity extrapolation + correction

The network is *residual*: it only learns how the future deviates from
constant-velocity motion. With little training data this keeps it anchored
to a strong physical baseline instead of memorising scene-specific paths.

Inputs and targets are expressed relative to the *last* observed point, in
reference pixels (see ``config.py``), so the model is translation-invariant
and resolution-independent.

The attention layer learns which past steps matter most (e.g. a recent
braking event over smooth motion further back); its weights are returned so
they can be inspected.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

import config as cfg


class TemporalAttention(nn.Module):
    """Additive score → softmax attention over the time axis."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1, bias=False),
        )

    def forward(self, lstm_out):
        scores = self.net(lstm_out)                  # (B, T, 1)
        weights = torch.softmax(scores, dim=1)       # (B, T, 1)
        context = (weights * lstm_out).sum(dim=1)    # (B, H)
        return context, weights


class AttentionBiLSTM(nn.Module):

    def __init__(self, input_size: int = 2, hidden_size: int = cfg.BILSTM_HIDDEN,
                 num_layers: int = cfg.BILSTM_LAYERS, pred_len: int = cfg.PRED_LEN,
                 dropout: float = cfg.BILSTM_DROPOUT, cv_window: int = 5,
                 residual: bool = True):
        super().__init__()
        self.pred_len = pred_len
        self.residual = residual
        self.cv_window = cv_window
        self.register_buffer("steps", torch.arange(1, pred_len + 1, dtype=torch.float32)
                             .view(1, pred_len, 1), persistent=False)

        self.embed = nn.Sequential(
            nn.Linear(input_size, 32), nn.ReLU(),
            nn.Linear(32, 64), nn.ReLU(),
        )
        self.bilstm = nn.LSTM(
            input_size=64, hidden_size=hidden_size, num_layers=num_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        h = hidden_size * 2
        self.attention = TemporalAttention(h)
        self.decoder = nn.Sequential(
            nn.Linear(h, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, pred_len * 2),
        )
        self._init_weights()

    def _init_weights(self):
        for name, p in self.bilstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(p.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(p.data)
            elif "bias" in name:
                p.data.fill_(0)
                n = p.size(0)
                p.data[n // 4: n // 2].fill_(1.0)     # forget-gate bias = 1

    def baseline(self, x):
        """Constant-velocity extrapolation of x (offsets from the last point)."""
        n = max(2, min(self.cv_window, x.shape[1]))
        vel = (x[:, -1] - x[:, -n]) / (n - 1)               # mean of the last n-1 steps
        return vel.unsqueeze(1) * self.steps + x[:, -1:]

    def forward(self, x):
        """x: (B, SEQ_LEN, 2) → (pred (B, PRED_LEN, 2), attention (B, SEQ_LEN, 1))"""
        h = self.embed(x)
        lstm_out, _ = self.bilstm(h)
        context, attn = self.attention(lstm_out)
        out = self.decoder(context).view(-1, self.pred_len, 2)
        return (self.baseline(x) + out if self.residual else out), attn


def make_windows(tracks: list[np.ndarray], seq_len: int = cfg.SEQ_LEN,
                 pred_len: int = cfg.PRED_LEN, step: int = 1):
    """
    Slice each (N, 2) track into (observed, future) windows, both expressed
    relative to the last observed point.
    Returns (obs (M, seq_len, 2), fut (M, pred_len, 2)) float32 arrays.
    """
    obs, fut = [], []
    for coords in tracks:
        coords = np.asarray(coords, dtype=np.float32)
        for i in range(0, len(coords) - seq_len - pred_len + 1, step):
            seq = coords[i: i + seq_len]
            tgt = coords[i + seq_len: i + seq_len + pred_len]
            origin = seq[-1]
            obs.append(seq - origin)
            fut.append(tgt - origin)
    if not obs:
        return (np.zeros((0, seq_len, 2), np.float32),
                np.zeros((0, pred_len, 2), np.float32))
    return np.stack(obs), np.stack(fut)


class TrajectoryDataset(torch.utils.data.Dataset):
    """Sliding-window dataset over a list of (N, 2) tracks."""

    def __init__(self, tracks: list[np.ndarray], seq_len: int = cfg.SEQ_LEN,
                 pred_len: int = cfg.PRED_LEN, augment: str | bool = False):
        """augment: False, "mirror" (horizontal flip) or "rotate" (random rotation + flip)."""
        self.obs, self.fut = make_windows(tracks, seq_len, pred_len)
        self.augment = "rotate" if augment is True else augment

    def __len__(self):
        return len(self.obs)

    def __getitem__(self, idx):
        o, f = self.obs[idx].copy(), self.fut[idx].copy()
        if self.augment:
            # random rotation (+ mirror): new cameras see traffic in any direction
            a = np.random.uniform(0, 2 * np.pi) if self.augment == "rotate" else 0.0
            r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
            if np.random.rand() < 0.5:
                r = r @ np.diag([-1.0, 1.0]).astype(np.float32)
            o, f = o @ r.T, f @ r.T
        return torch.from_numpy(o), torch.from_numpy(f)

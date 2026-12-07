"""
metrics.py — Trajectory-prediction metrics and baseline
========================================================
ADE — Average Displacement Error: mean L2 error over all predicted steps.
FDE — Final Displacement Error : L2 error at the last predicted step.

``constant_velocity`` is the baseline every learned predictor is compared to:
it extrapolates the mean velocity of the last few observed steps.
"""

from __future__ import annotations

import numpy as np


def ade(pred: np.ndarray, actual: np.ndarray) -> float:
    """pred/actual: (..., T, 2). Mean L2 distance over every step."""
    return float(np.linalg.norm(pred - actual, axis=-1).mean())


def fde(pred: np.ndarray, actual: np.ndarray) -> float:
    """pred/actual: (..., T, 2). Mean L2 distance at the final step."""
    return float(np.linalg.norm(pred[..., -1, :] - actual[..., -1, :], axis=-1).mean())


def constant_velocity(observed: np.ndarray, pred_len: int, n_last: int = 5) -> np.ndarray:
    """
    observed: (T, 2) or (B, T, 2) with T >= 2.
    Returns (pred_len, 2) or (B, pred_len, 2): last position + k * mean velocity.
    """
    obs = np.asarray(observed, dtype=np.float32)
    n = max(2, min(n_last, obs.shape[-2]))
    vel = np.diff(obs[..., -n:, :], axis=-2).mean(axis=-2, keepdims=True)
    steps = np.arange(1, pred_len + 1, dtype=np.float32)[:, None]
    return obs[..., -1:, :] + steps * vel


def compute_all(pred: np.ndarray, actual: np.ndarray) -> dict:
    return {"ade": round(ade(pred, actual), 4), "fde": round(fde(pred, actual), 4)}

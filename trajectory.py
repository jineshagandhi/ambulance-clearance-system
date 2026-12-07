"""
trajectory.py — Turn raw tracks into evenly-timed sequences
============================================================
Tracks are stored as ``(x, y, frame_index)`` at the video's own frame rate
(24, 25, 30, 50 fps …) and have holes where a vehicle was missed. The BiLSTM
expects samples exactly ``1 / cfg.FPS`` seconds apart, so training and live
inference both go through the same time-based resampling:

* frame indices are converted to seconds with the video's fps;
* positions are linearly interpolated onto a ``1 / cfg.FPS`` time grid;
* gaps up to ``MAX_GAP_S`` seconds are bridged, longer gaps split the track.
"""

from __future__ import annotations

import numpy as np

import config as cfg


def _as_array(points) -> np.ndarray:
    pts = np.asarray([(p[0], p[1], p[2]) for p in points], dtype=np.float64)
    return pts.reshape(-1, 3)


def _resample(seg: np.ndarray, t: np.ndarray, grid: np.ndarray) -> np.ndarray:
    return np.stack([np.interp(grid, t, seg[:, 0]),
                     np.interp(grid, t, seg[:, 1])], axis=1).astype(np.float32)


def split_and_fill(points, fps: float, out_fps: float = cfg.FPS,
                   max_gap_s: float = cfg.MAX_GAP_S) -> list[np.ndarray]:
    """
    points : iterable of (x, y, frame_index) — any order
    fps    : frame rate of the video the frame indices refer to
    Returns a list of (M, 2) float32 arrays sampled every 1/out_fps seconds.
    """
    pts = _as_array(points)
    if len(pts) == 0:
        return []
    pts = pts[np.argsort(pts[:, 2], kind="stable")]
    t = pts[:, 2] / fps
    cut = np.where(np.diff(t) > max_gap_s + 1e-9)[0] + 1
    out = []
    for seg, ts in zip(np.split(pts, cut), np.split(t, cut)):
        grid = np.arange(ts[0], ts[-1] + 1e-9, 1.0 / out_fps)
        out.append(_resample(seg, ts, grid))
    return out


def recent_segment(points, fps: float, out_fps: float = cfg.FPS,
                   max_gap_s: float = cfg.MAX_GAP_S) -> np.ndarray:
    """
    Live use: the most recent gap-free stretch of a track, resampled every
    1/out_fps seconds and aligned so the last sample is the newest point.
    Returns (M, 2) float32 (M may be 0).
    """
    pts = _as_array(points)
    if len(pts) == 0:
        return np.zeros((0, 2), np.float32)
    t = pts[:, 2] / fps
    breaks = np.where(np.diff(t) > max_gap_s + 1e-9)[0]
    start = breaks[-1] + 1 if len(breaks) else 0
    seg, ts = pts[start:], t[start:]
    grid = np.arange(ts[-1], ts[0] - 1e-9, -1.0 / out_fps)[::-1]
    return _resample(seg, ts, grid)

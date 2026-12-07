"""
blocking_logic.py — Corridor-blocking risk and ETA
====================================================
Builds a rectangular *corridor* that starts at the ambulance's front bumper
and extends along its direction of travel, then checks every other vehicle's
current position and predicted path against it. Positions beside or behind
the ambulance never count. While the ambulance has not moved enough to know
its heading, no alerts are raised (guessing a direction gives false alarms).

For each vehicle the closest approach to the corridor gives:

* **risk score** (0–100): a heuristic, piecewise-linear function of that
  distance — *not* a calibrated probability.
* **ETA** (s): time until the vehicle is predicted to reach that closest
  point (0 s = already in / next to the corridor).

All thresholds are in reference pixels (``config.REF_SIZE``); pass
``px_per_ref`` to work on frames of any resolution.

Example alert:  Vehicle #4 — risk 87 — ETA 0.6 s — HIGH
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import config as cfg
from trajectory import recent_segment


@dataclass
class Alert:
    track_id: int
    risk_score: float      # 0–100, heuristic
    eta: float             # seconds
    min_dist: float        # reference pixels to the corridor at closest approach
    position: tuple        # (x, y) video pixels at closest approach
    risk: str              # CRITICAL / HIGH / MEDIUM / LOW


@dataclass
class Corridor:
    center: np.ndarray     # (2,) ambulance box centre, video px
    heading: np.ndarray    # (2,) unit vector of travel direction
    half_width: float      # video px
    front: float           # video px from the centre to the front bumper
    length: float          # video px from the centre to the corridor end

    def polygon(self) -> np.ndarray:
        """4 corner points (video px) for drawing."""
        u = self.heading
        n = np.array([-u[1], u[0]])
        c = self.center
        return np.array([c + u * self.front + n * self.half_width,
                         c + u * self.length + n * self.half_width,
                         c + u * self.length - n * self.half_width,
                         c + u * self.front - n * self.half_width])

    def distance(self, p) -> float | None:
        """Distance (video px) from p to the corridor; None if not ahead of the ambulance."""
        v = np.asarray(p, dtype=np.float64) - self.center
        along = float(v @ self.heading)
        if along < self.front:                       # beside or behind the ambulance
            return None
        lateral = abs(float(v[0] * self.heading[1] - v[1] * self.heading[0]))
        dx = max(0.0, lateral - self.half_width)
        dy = max(0.0, along - self.length)
        return float(np.hypot(dx, dy))


class BlockingDetector:

    def __init__(self, proximity: float = cfg.PROXIMITY_THRESHOLD,
                 critical: float = cfg.CRITICAL_THRESHOLD,
                 corridor_w: float = cfg.CORRIDOR_WIDTH,
                 corridor_len: float = cfg.CORRIDOR_LENGTH):
        self.proximity = proximity
        self.critical = critical
        self.corridor_w = corridor_w
        self.corridor_len = corridor_len
        self.last_corridor: Corridor | None = None

    # ────────────────────────────────────────────────────────────
    @staticmethod
    def heading(amb_traj, px_per_ref: float = 1.0, fps: float = cfg.FPS) -> np.ndarray | None:
        """
        Unit vector of the ambulance's motion over the last HEADING_S seconds of
        its latest gap-free stretch, or None if it moved less than MIN_HEADING_MOVE.
        """
        if amb_traj is None or len(amb_traj) < 2:
            return None
        seg = recent_segment(amb_traj, fps=fps)
        pts = seg[-(cfg.frames(cfg.HEADING_S, cfg.FPS) + 1):].astype(np.float64)
        if len(pts) < 2:
            return None
        d = pts[-1] - pts[0]
        n = float(np.linalg.norm(d))
        return d / n if n >= cfg.MIN_HEADING_MOVE * px_per_ref else None

    def build_corridor(self, amb_bbox, heading: np.ndarray, px_per_ref: float = 1.0) -> Corridor:
        x1, y1, x2, y2 = amb_bbox
        c = np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=np.float64)
        # half of the box's extent along the heading = distance to the front bumper
        front = abs(heading[0]) * (x2 - x1) / 2 + abs(heading[1]) * (y2 - y1) / 2
        return Corridor(center=c, heading=heading,
                        half_width=self.corridor_w / 2 * px_per_ref,
                        front=front, length=front + self.corridor_len * px_per_ref)

    def check(self, predictions: dict, amb_bbox, amb_traj=None,
              exclude_ids=(), px_per_ref: float = 1.0, fps: float = cfg.FPS,
              step_seconds: float = 1.0 / cfg.FPS) -> list[Alert]:
        """
        predictions  : {tid: {"current": (2,), "positions": (T, 2),
                              "radius": float (optional, video px)}}
        amb_bbox     : ambulance box (x1, y1, x2, y2) or None
        amb_traj     : ambulance trajectory [(x, y, frame), …] (video frames)
        exclude_ids  : track ids never scored (the ambulance(s) themselves)
        fps          : video frame rate (for the heading estimate)
        step_seconds : time between consecutive predicted positions
        """
        self.last_corridor = None
        if amb_bbox is None:
            return []
        heading = self.heading(amb_traj, px_per_ref, fps)
        if heading is None:
            return []
        cor = self.build_corridor(amb_bbox, heading, px_per_ref)
        self.last_corridor = cor

        exclude = set(exclude_ids)
        alerts = []
        for tid, pred in predictions.items():
            if tid in exclude:
                continue
            a = self._score(tid, pred, cor, px_per_ref, step_seconds)
            if a is not None:
                alerts.append(a)
        alerts.sort(key=lambda a: (-a.risk_score, a.eta))
        return alerts

    # ────────────────────────────────────────────────────────────
    def risk_from_distance(self, d: float) -> float | None:
        """Piecewise-linear heuristic: distance (ref px) → risk score."""
        if d <= self.critical:
            return min(95 + (self.critical - d) * 0.125, 99.0)
        if d <= self.proximity:
            return 50 + (self.proximity - d) / (self.proximity - self.critical) * 45
        if d <= self.proximity * 2:
            return max(5.0, 50 * (1 - (d - self.proximity) / self.proximity))
        return None

    def _score(self, tid, pred, cor: Corridor, px_per_ref, step_seconds) -> Alert | None:
        path = [pred.get("current")] if pred.get("current") is not None else []
        path += list(pred["positions"])
        offset = 0 if pred.get("current") is not None else 1

        # a vehicle is a box, not a point: its body reaches `radius` px past its centre
        radius = float(pred.get("radius", 0.0))
        best = None
        for i, p in enumerate(path):
            d = cor.distance(p)
            if d is None:
                continue
            d = max(0.0, d - radius)
            if best is None or d < best[0]:
                best = (d, i, p)
        if best is None:
            return None

        d_ref = best[0] / px_per_ref
        score = self.risk_from_distance(d_ref)
        if score is None:
            return None
        risk = ("CRITICAL" if score >= 85 else "HIGH" if score >= 60
                else "MEDIUM" if score >= 30 else "LOW")
        return Alert(track_id=tid, risk_score=round(score, 1),
                     eta=round((best[1] + offset) * step_seconds, 2),
                     min_dist=round(d_ref, 1),
                     position=(float(best[2][0]), float(best[2][1])), risk=risk)

    # ────────────────────────────────────────────────────────────
    @staticmethod
    def recommendations(alerts: list[Alert], ambulance_present: bool = True,
                        heading_known: bool = True) -> list[str]:
        if not ambulance_present:
            return ["No ambulance detected — corridor monitoring idle"]
        if not heading_known:
            return ["🚑 Ambulance detected — waiting for it to move to know its heading"]

        crit = [a for a in alerts if a.risk == "CRITICAL"]
        high = [a for a in alerts if a.risk == "HIGH"]
        recs = []
        if crit:
            min_eta = min(a.eta for a in crit)
            ids = ", ".join(f"#{a.track_id}" for a in crit)
            when = "now" if min_eta == 0 else f"in {min_eta:.1f}s"
            recs.append(f"🚨 Vehicles {ids} block the ambulance path {when}")
            recs.append("🚦 Suggested: hold cross-traffic signals on RED")
            recs.append(f"📢 Suggested: broadcast lane-clear warning to {ids}")
        for a in high:
            recs.append(f"⚠️ Vehicle #{a.track_id} — risk {a.risk_score:.0f} — "
                        f"ETA {a.eta:.1f}s - suggest lane change")
        if not crit and not high:
            recs.append("✅ Corridor clear — no imminent blockage")
        return recs

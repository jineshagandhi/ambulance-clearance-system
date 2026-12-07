"""
heatmap.py — OpenCV visual overlays
=====================================
* Ambulance corridor (translucent band ahead of the ambulance)
* Colour-coded boxes  (blue = ambulance, red = blocking, green = safe)
* Past trajectory (fading solid line) + predicted path (dotted)
* Danger heatmap on the predicted positions of blocking vehicles
* HUD bar: FPS / vehicle count / threat count

Line widths, font sizes and radii scale with the frame (``px_per_ref``) so
the overlay looks the same on 640x360 and on 4K footage.
"""

from __future__ import annotations

import cv2
import numpy as np

import config as cfg

THREAT_LEVELS = ("CRITICAL", "HIGH")


def draw_frame(frame, tracked_objects, predictions, alerts, trajectories,
               fps: float = 0.0, corridor=None, px_per_ref: float = 1.0):
    out = frame.copy()
    s = max(px_per_ref, 0.5)
    blocking_ids = {a.track_id for a in alerts if a.risk in THREAT_LEVELS}
    alert_map = {a.track_id: a for a in alerts}

    if corridor is not None:
        out = _corridor(out, corridor)
    out = _heatmap(out, predictions, blocking_ids, s)
    _trajectories(out, tracked_objects, predictions, trajectories, blocking_ids, s)
    _boxes(out, tracked_objects, blocking_ids, alert_map, s)
    _hud(out, fps, len(tracked_objects), len(blocking_ids), s)
    return out


def _corridor(frame, corridor):
    overlay = frame.copy()
    poly = corridor.polygon().astype(np.int32)
    cv2.fillPoly(overlay, [poly], cfg.COL_CORRIDOR)
    out = cv2.addWeighted(overlay, 0.18, frame, 0.82, 0)
    cv2.polylines(out, [poly], True, cfg.COL_CORRIDOR, 1, cv2.LINE_AA)
    return out


def _heatmap(frame, predictions, blocking_ids, s):
    if not blocking_ids:
        return frame
    overlay = frame.copy()
    r = int(32 * s)
    for tid in blocking_ids:
        pred = predictions.get(tid)
        if pred is None:
            continue
        for x, y in pred["positions"]:
            cv2.circle(overlay, (int(x), int(y)), r, cfg.COL_HEATMAP, -1)
    return cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)


def _boxes(frame, objects, blocking_ids, alert_map, s):
    fs, th_txt = 0.5 * s, max(1, int(round(s)))
    for o in objects:
        tid = o["track_id"]
        x1, y1, x2, y2 = o["bbox"]
        if o.get("is_ambulance"):
            col, lbl, thick = cfg.COL_AMBULANCE, f"#{tid} AMBULANCE", 3
        elif tid in blocking_ids:
            a = alert_map[tid]
            col, lbl, thick = cfg.COL_BLOCKING, f"#{tid} BLOCK {a.risk_score:.0f}", 2
        else:
            cid = o["class_id"]
            name = cfg.CLASS_NAMES[cid] if 0 <= cid < len(cfg.CLASS_NAMES) else "vehicle"
            col, lbl, thick = cfg.COL_SAFE, f"#{tid} {name}", 1
        thick = max(1, int(round(thick * s)))

        cv2.rectangle(frame, (x1, y1), (x2, y2), col, thick)
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, fs, th_txt)
        ty = max(y1, th + 8)                         # keep label inside the frame
        cv2.rectangle(frame, (x1, ty - th - 8), (x1 + tw + 4, ty), col, -1)
        cv2.putText(frame, lbl, (x1 + 2, ty - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    fs, (255, 255, 255), th_txt, cv2.LINE_AA)


def _trajectories(frame, objects, predictions, all_traj, blocking_ids, s):
    lw = max(1, int(round(s)))
    for o in objects:
        tid = o["track_id"]
        traj = all_traj.get(tid, [])
        if len(traj) >= 2:                           # past — fading solid line
            pts = [(int(p[0]), int(p[1])) for p in traj[-15:]]
            for i in range(1, len(pts)):
                c = _lerp(cfg.COL_TRAJECTORY, (255, 255, 255), 1 - i / len(pts))
                cv2.line(frame, pts[i - 1], pts[i], c, lw, cv2.LINE_AA)

        pred = predictions.get(tid)                  # future — dotted
        if pred is None:
            continue
        col = cfg.COL_BLOCKING if tid in blocking_ids else cfg.COL_PREDICTED
        fp = [(int(x), int(y)) for x, y in pred["positions"]]
        for i, pt in enumerate(fp):
            if i % 2 == 0:
                cv2.circle(frame, pt, max(2, int(3 * s)), col, -1, cv2.LINE_AA)
            if i > 0:
                _dotted(frame, fp[i - 1], pt, col, lw, gap=max(4, int(8 * s)))


def _dotted(img, p1, p2, col, lw=1, gap=8):
    d = np.hypot(p2[0] - p1[0], p2[1] - p1[1])
    if d == 0:
        return
    n = max(int(d // gap), 1)
    for i in range(0, n, 2):
        t1, t2 = i / n, min((i + 1) / n, 1.0)
        a = (int(p1[0] + t1 * (p2[0] - p1[0])), int(p1[1] + t1 * (p2[1] - p1[1])))
        b = (int(p1[0] + t2 * (p2[0] - p1[0])), int(p1[1] + t2 * (p2[1] - p1[1])))
        cv2.line(img, a, b, col, lw, cv2.LINE_AA)


def _lerp(c1, c2, t):
    return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))


def _hud(frame, fps, n_veh, n_threats, s):
    w = frame.shape[1]
    bar, fs, th = int(38 * s), 0.6 * s, max(1, int(round(2 * s)))
    cv2.rectangle(frame, (0, 0), (w, bar), (20, 20, 20), -1)
    x = int(14 * s)
    for txt, col in ((f"FPS: {fps:.1f}", (200, 200, 200)),
                     (f"Vehicles: {n_veh}", (200, 200, 200)),
                     (f"Threats: {n_threats}", (0, 0, 255) if n_threats else (200, 200, 200))):
        cv2.putText(frame, txt, (x, int(26 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                    fs, col, th, cv2.LINE_AA)
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        x += tw + int(36 * s)

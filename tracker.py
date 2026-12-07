"""
tracker.py — Multi-object tracking (DeepSORT)
==============================================
Assigns persistent IDs to detections across frames and keeps a per-track
trajectory of box centres ``(x, y, frame_index)`` that feeds the BiLSTM.

* All time-based settings (track age, confirmation, class-vote window,
  history length) are in seconds in ``config.py`` and converted with the
  video's frame rate, so 24, 30 and 50 fps footage are tracked alike.
* The class of a track is a majority vote over the vote window, so a single
  mis-classified frame does not change its label. A track only counts as an
  **ambulance** when at least ``AMB_MIN_HIT_FRACTION`` of the window are
  ambulance detections with confidence >= ``AMB_CONF``; this suppresses many
  false "ambulance" detections on buses and vans.
* A track is reported when it was matched in this frame or the previous one
  (one frame of Kalman coasting bridges a single missed detection). Its
  ``confidence`` is that of its last matched detection.
* Without ``deep-sort-realtime``, a greedy nearest-centroid tracker is used
  (fine for tests, not for real evaluation).
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque

import numpy as np

import config as cfg

try:
    from deep_sort_realtime.deepsort_tracker import DeepSort
    _HAS_DEEPSORT = True
except ImportError:                                   # pragma: no cover
    _HAS_DEEPSORT = False


class VehicleTracker:

    def __init__(self, use_deepsort: bool = True, keep_history: bool = False,
                 id_offset: int = 0, fps: float = cfg.FPS,
                 max_centroid_dist: float = 80.0):
        """
        use_deepsort       : fall back to centroid matching when False/unavailable
        keep_history       : keep the *full* trajectory of every track (training data)
        id_offset          : added to every track id (unique ids across videos)
        fps                : frame rate of the video being tracked
        max_centroid_dist  : gating distance (px) for the centroid fallback
        """
        self.use_deepsort = use_deepsort and _HAS_DEEPSORT
        if use_deepsort and not _HAS_DEEPSORT:
            print("[tracker] deep-sort-realtime not installed - centroid fallback")
        self.keep_history = keep_history
        self.id_offset = id_offset
        self.max_centroid_dist = max_centroid_dist
        self.reset(fps)

    # ────────────────────────────────────────────────────────────
    def reset(self, fps: float | None = None) -> None:
        """Forget all tracks (call before a new video); optionally set its fps."""
        if fps is not None and fps > 0:
            self.fps = float(fps)
        self.max_age = cfg.frames(cfg.TRACKER_MAX_AGE_S, self.fps)
        self.n_init = cfg.frames(cfg.TRACKER_N_INIT_S, self.fps, minimum=2)
        self.max_len = cfg.frames(cfg.MAX_TRAJECTORY_S, self.fps)
        self.vote_window = cfg.frames(cfg.CLASS_VOTE_S, self.fps, minimum=3)
        self.amb_min_hits = max(2, int(np.ceil(self.vote_window * cfg.AMB_MIN_HIT_FRACTION)))

        self.frame_idx = 0
        self.trajectories: dict[int, list] = defaultdict(list)
        self.history: dict[int, list] = defaultdict(list)
        self._last_seen: dict[int, int] = {}
        self._cls_votes: dict[int, deque] = {}
        self._last_conf: dict[int, float] = {}
        self._n_active = 0
        self._seen_ids: set[int] = set()

        if self.use_deepsort:
            self._ds = DeepSort(max_age=self.max_age, n_init=self.n_init,
                                max_cosine_distance=cfg.TRACKER_MAX_COS_DIST,
                                max_iou_distance=0.7)
        else:
            self._ds = None
            self._centroids: dict[int, tuple[float, float]] = {}
            self._next_id = 1

    # ────────────────────────────────────────────────────────────
    def update(self, detections: list, frame: np.ndarray | None) -> list[dict]:
        """
        detections : [[x1, y1, x2, y2, conf, cls], …]  (pixel coordinates)
        frame      : BGR image (needed by the DeepSORT appearance embedder)
        Returns the list of tracked-object dicts for this frame.
        """
        self.frame_idx += 1
        raw = (self._run_deepsort(detections, frame) if self._ds is not None
               else self._run_centroid(detections))

        objects = []
        for tid, (x1, y1, x2, y2), cls, conf in raw:
            tid += self.id_offset
            if cls is not None:                       # matched in this frame
                self._cls_votes.setdefault(
                    tid, deque(maxlen=self.vote_window)).append((cls, float(conf)))
                self._last_conf[tid] = float(conf)
            cls_id, is_amb = self._classify(self._cls_votes.get(tid, ()))
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

            point = (float(cx), float(cy), self.frame_idx)
            traj = self.trajectories[tid]
            traj.append(point)
            if len(traj) > self.max_len:
                del traj[:-self.max_len]
            if self.keep_history:
                self.history[tid].append(point)

            self._last_seen[tid] = self.frame_idx
            self._seen_ids.add(tid)
            objects.append(dict(
                track_id=tid,
                bbox=(int(x1), int(y1), int(x2), int(y2)),
                center=(float(cx), float(cy)),
                class_id=int(cls_id),
                confidence=self._last_conf.get(tid, 0.0),
                is_ambulance=is_amb,
            ))

        self._n_active = len(objects)
        self._prune()
        return objects

    def _classify(self, votes) -> tuple[int, bool]:
        """
        (class_id, is_ambulance) from recent (class, confidence) votes.
        Otherwise the track gets the majority of its non-ambulance votes,
        or -1 ("vehicle") if it has none.
        """
        amb = cfg.AMBULANCE_CLASS_ID
        hits = sum(c == amb and p >= cfg.AMB_CONF for c, p in votes)
        if hits >= self.amb_min_hits:
            return amb, True
        others = Counter(c for c, _ in votes if c != amb)
        return (others.most_common(1)[0][0] if others else -1), False

    # ────────────────────────────────────────────────────────────
    def get_trajectory(self, tid: int, last_n: int | None = None) -> list:
        t = self.trajectories.get(tid, [])
        return t[-last_n:] if last_n else list(t)

    def get_all_trajectories(self) -> dict:
        return dict(self.trajectories)

    def stats(self) -> dict:
        return dict(total_tracks=len(self._seen_ids),
                    active_tracks=self._n_active,
                    frames=self.frame_idx)

    # ────────────────────────────────────────────────────────────
    def _prune(self) -> None:
        """Drop live state of tracks that have been gone too long."""
        horizon = self.frame_idx - self.max_age
        for tid in [t for t, f in self._last_seen.items() if f < horizon]:
            self._last_seen.pop(tid, None)
            self.trajectories.pop(tid, None)
            self._cls_votes.pop(tid, None)
            self._last_conf.pop(tid, None)
            if self._ds is None:
                self._centroids.pop(tid - self.id_offset, None)

    def _run_deepsort(self, dets, frame):
        ds_dets = []
        for d in dets:
            x1, y1, x2, y2 = (float(v) for v in d[:4])
            conf = float(d[4]) if len(d) > 4 else 0.5
            cls = int(d[5]) if len(d) > 5 else 0
            ds_dets.append(([x1, y1, x2 - x1, y2 - y1], conf, cls))

        tracks = self._ds.update_tracks(ds_dets, frame=frame)
        out = []
        for t in tracks:
            if not t.is_confirmed() or t.time_since_update > 1:
                continue
            l, tp, r, b = t.to_ltrb()
            matched = t.time_since_update == 0
            cls = int(t.det_class) if matched and t.det_class is not None else None
            conf = t.det_conf if matched and t.det_conf is not None else 0.0
            out.append((int(t.track_id), (l, tp, r, b), cls, conf))
        return out

    def _run_centroid(self, dets):
        """Greedy one-to-one nearest-centroid matching (fallback only)."""
        out, free = [], dict(self._centroids)
        for d in sorted(dets, key=lambda d: -(d[4] if len(d) > 4 else 0)):
            x1, y1, x2, y2 = (float(v) for v in d[:4])
            conf = float(d[4]) if len(d) > 4 else 0.5
            cls = int(d[5]) if len(d) > 5 else 0
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            best, best_d = None, self.max_centroid_dist
            for tid, (px, py) in free.items():
                dist = float(np.hypot(cx - px, cy - py))
                if dist < best_d:
                    best, best_d = tid, dist
            if best is None:
                best = self._next_id
                self._next_id += 1
            else:
                free.pop(best)
            self._centroids[best] = (cx, cy)
            out.append((best, (x1, y1, x2, y2), cls, conf))
        return out

"""
main.py — Core pipeline
=========================
YOLOv8 detection → DeepSORT tracking → BiLSTM trajectory prediction
→ corridor-blocking analysis → annotated frame.

Usage:
    python main.py --source traffic.mp4
    python main.py --source traffic.mp4 --output output_demo.mp4 --no-show
    python main.py --source traffic.mp4 --ambulance-id 12
"""

from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

import config as cfg
from blocking_logic import BlockingDetector
from heatmap import draw_frame
from predictor import TrajectoryPredictor
from tracker import VehicleTracker


_DETECT_LOCK = threading.Lock()


def load_detector(weights: str | None = None) -> YOLO:
    w = weights or str(cfg.YOLO_WEIGHTS)
    if not Path(w).exists():
        print(f"[pipeline] {w} not found - falling back to {cfg.YOLO_BASE} "
              "(COCO classes, no ambulance class!)")
        w = cfg.YOLO_BASE
    return YOLO(w)


class AmbulanceClearancePipeline:

    def __init__(self, yolo_weights: str | None = None, bilstm_weights: str | None = None,
                 verbose: bool = True, detector: YOLO | None = None,
                 predictor: TrajectoryPredictor | None = None):
        """Pass `detector` / `predictor` to share already-loaded models (e.g. in Streamlit)."""
        self.detector = detector or load_detector(yolo_weights)
        self.predictor = predictor or TrajectoryPredictor(bilstm_weights or str(cfg.BILSTM_WEIGHTS))
        self.tracker = VehicleTracker()
        self.blocker = BlockingDetector()
        self.video_fps = float(cfg.FPS)
        self.ref_per_px: float | None = None
        # Track id of the ambulance supplied from outside (e.g. a GPS/V2X fix
        # matched to a track). None = rely on the detector's ambulance class.
        self.forced_ambulance_id: int | None = None
        if verbose:
            print(f"[pipeline] BiLSTM={'trained' if self.predictor.ready else 'constant-velocity fallback'}")

    # ────────────────────────────────────────────────────────────
    def reset(self, frame_w: int | None = None, frame_h: int | None = None,
              fps: float | None = None) -> None:
        """Start a new video: clear tracks and set resolution / frame-rate scaling."""
        self.video_fps = float(fps) if fps and fps > 0 else float(cfg.FPS)
        self.tracker.reset(self.video_fps)
        self.ref_per_px = cfg.REF_SIZE / max(frame_w, frame_h) if frame_w and frame_h else None

    @property
    def px_per_ref(self) -> float:
        return 1.0 / self.ref_per_px if self.ref_per_px else 1.0

    # ────────────────────────────────────────────────────────────
    def process_frame(self, frame: np.ndarray, conf: float = cfg.YOLO_CONF) -> dict:
        t0 = time.perf_counter()
        if self.ref_per_px is None:                  # reset() not called with a size
            self.ref_per_px = cfg.REF_SIZE / max(frame.shape[:2])

        # 1 — detect
        with _DETECT_LOCK:              # YOLO inference is not thread-safe (shared in Streamlit)
            res = self.detector(frame, conf=conf, verbose=False)[0]
        dets = [[*b.xyxy[0].cpu().numpy(), float(b.conf[0]), int(b.cls[0])]
                for b in res.boxes]

        # 2 — track (class is a per-track majority vote → stable ambulance flag)
        tracked = self.tracker.update(dets, frame)

        # 3 — predict future positions
        min_pts = cfg.frames(0.2, self.video_fps, minimum=3)        # >= 0.2 s of history
        traj = {o["track_id"]: self.tracker.get_trajectory(o["track_id"]) for o in tracked}
        traj = {k: v for k, v in traj.items() if len(v) >= min_pts}
        predictions = self.predictor.predict_batch(traj, self.ref_per_px, self.video_fps)
        for o in tracked:                                             # vehicle half-size
            if o["track_id"] in predictions:
                x1, y1, x2, y2 = o["bbox"]
                predictions[o["track_id"]]["radius"] = 0.5 * min(x2 - x1, y2 - y1)

        # 4 — blocking analysis against the most confident ambulance
        if self.forced_ambulance_id is not None:
            for o in tracked:
                o["is_ambulance"] = o["track_id"] == self.forced_ambulance_id
        ambulances = [o for o in tracked if o["is_ambulance"]]
        amb = max(ambulances, key=lambda o: (o["confidence"],
                  (o["bbox"][2] - o["bbox"][0]) * (o["bbox"][3] - o["bbox"][1])),
                  default=None)
        alerts = self.blocker.check(
            predictions,
            amb["bbox"] if amb else None,
            self.tracker.get_trajectory(amb["track_id"]) if amb else None,
            exclude_ids={o["track_id"] for o in ambulances},
            px_per_ref=self.px_per_ref,
            fps=self.video_fps,
            step_seconds=1.0 / cfg.FPS,
        )
        recs = BlockingDetector.recommendations(
            alerts, ambulance_present=amb is not None,
            heading_known=self.blocker.last_corridor is not None)

        # 5 — draw (FPS = full pipeline latency of this frame)
        fps = 1.0 / max(time.perf_counter() - t0, 1e-6)
        annotated = draw_frame(frame, tracked, predictions, alerts,
                               self.tracker.get_all_trajectories(), fps=fps,
                               corridor=self.blocker.last_corridor,
                               px_per_ref=self.px_per_ref)
        return dict(annotated_frame=annotated, tracked_objects=tracked,
                    predictions=predictions, alerts=alerts, recommendations=recs,
                    ambulance=amb, fps=fps)

    # ────────────────────────────────────────────────────────────
    def run_video(self, source, output=None, show=True, conf=cfg.YOLO_CONF,
                  max_frames: int | None = None) -> dict:
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video: {source}")
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        vfps = cap.get(cv2.CAP_PROP_FPS) or cfg.FPS
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"[pipeline] {source}  ({w}x{h} @ {vfps:.0f} fps, {total} frames)")
        self.reset(w, h, vfps)

        writer = None
        if output:
            Path(output).parent.mkdir(parents=True, exist_ok=True)

        fi, fps_sum, amb_frames, threat_frames = 0, 0.0, 0, 0
        try:
            while max_frames is None or fi < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                fi += 1
                r = self.process_frame(frame, conf=conf)
                fps_sum += r["fps"]
                amb_frames += r["ambulance"] is not None
                threat_frames += any(a.risk in ("CRITICAL", "HIGH") for a in r["alerts"])
                if output and writer is None:       # size from the real (possibly rotated) frame
                    fh, fw = frame.shape[:2]
                    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"),
                                             vfps, (fw, fh))
                if writer:
                    writer.write(r["annotated_frame"])
                if show:
                    cv2.imshow("Ambulance Clearance", r["annotated_frame"])
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                if fi % 50 == 0:
                    print(f"  frame {fi}/{total}  fps={r['fps']:.1f}  "
                          f"vehicles={len(r['tracked_objects'])}  alerts={len(r['alerts'])}")
        finally:
            cap.release()
            if writer:
                writer.release()
            if show:
                cv2.destroyAllWindows()

        summary = dict(frames=fi, avg_fps=round(fps_sum / max(fi, 1), 1),
                       unique_tracks=self.tracker.stats()["total_tracks"],
                       ambulance_frames=amb_frames, threat_frames=threat_frames)
        print(f"\n[done] {summary}")
        return summary


def main():
    ap = argparse.ArgumentParser(description="Run the ambulance-clearance pipeline on a video")
    ap.add_argument("--source", required=True, help="video file to analyse")
    ap.add_argument("--output", default=None, help="write the annotated video here")
    ap.add_argument("--yolo", default=None, help="YOLO weights (default models/best.pt)")
    ap.add_argument("--bilstm", default=None, help="BiLSTM weights (default models/bilstm.pt)")
    ap.add_argument("--conf", type=float, default=cfg.YOLO_CONF)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--ambulance-id", type=int, default=None,
                    help="treat this track id as the ambulance (overrides the detector)")
    ap.add_argument("--no-show", action="store_true", help="do not open a preview window")
    args = ap.parse_args()

    pipe = AmbulanceClearancePipeline(args.yolo, args.bilstm)
    pipe.forced_ambulance_id = args.ambulance_id
    pipe.run_video(args.source, args.output, show=not args.no_show, conf=args.conf,
                   max_frames=args.max_frames)


if __name__ == "__main__":
    main()

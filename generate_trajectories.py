"""
generate_trajectories.py — Build the BiLSTM training set from videos
======================================================================
Runs the fine-tuned YOLOv8 + DeepSORT on traffic videos and writes every
vehicle track to ``data/trajectories.csv``::

    video, fps, track_id, x, y, frame_id

* ``x, y``      box centre in reference pixels (longest side = cfg.REF_SIZE)
* ``frame_id``  video frame index (every frame is tracked, exactly as in the
                live pipeline); ``frame_id / fps`` gives the time in seconds.
                train_bilstm.py resamples tracks onto a 1/cfg.FPS-second grid.
* A fresh tracker is used per video, with globally unique track ids, so a
  track can never jump from one video into the next.
* Files whose name starts with one of ``cfg.EXCLUDE_PREFIXES`` (annotated
  outputs such as ``output_demo.mp4``) are skipped.

Usage:
    python generate_trajectories.py                         # every video in data/
    python generate_trajectories.py --source data/traffic1.mp4
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

import config as cfg
from tracker import VehicleTracker


def list_videos(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(f for f in path.iterdir()
                  if f.suffix.lower() in cfg.VIDEO_EXTS
                  and not f.name.lower().startswith(cfg.EXCLUDE_PREFIXES))


def tracks_from_video(video: Path, yolo: YOLO, conf: float, id_offset: int):
    """Returns (fps, {track_id: [(x_ref, y_ref, frame_idx), …]})."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"[WARN] cannot open {video} - skipped")
        return cfg.FPS, {}
    fps = cap.get(cv2.CAP_PROP_FPS) or cfg.FPS
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    scale = cfg.REF_SIZE / max(w, h)
    print(f"[video] {video.name}: {w}x{h} @ {fps:.2f} fps, {total} frames")

    tracker = VehicleTracker(keep_history=True, id_offset=id_offset, fps=fps)
    fi = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fi += 1
        res = yolo(frame, conf=conf, verbose=False)[0]
        dets = [[*b.xyxy[0].cpu().numpy(), float(b.conf[0]), int(b.cls[0])] for b in res.boxes]
        tracker.update(dets, frame)
        if fi % 300 == 0:
            print(f"  frame {fi}/{total}  tracks={tracker.stats()['total_tracks']}")
    cap.release()

    return fps, {tid: [(x * scale, y * scale, f) for x, y, f in pts]
                 for tid, pts in tracker.history.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--source", default=str(cfg.DATA_DIR),
                    help="a video file or a directory of videos (default: data/)")
    ap.add_argument("--conf", type=float, default=cfg.YOLO_CONF)
    ap.add_argument("--output", default=str(cfg.TRAJECTORIES_CSV))
    args = ap.parse_args()

    if not cfg.YOLO_WEIGHTS.exists():
        raise SystemExit(f"{cfg.YOLO_WEIGHTS} not found - run train_yolo.py first")
    yolo = YOLO(str(cfg.YOLO_WEIGHTS))

    videos = list_videos(Path(args.source))
    if not videos:
        raise SystemExit(f"no videos found in {args.source}")

    rows, id_offset, lengths = [], 0, []
    for v in videos:
        fps, tracks = tracks_from_video(v, yolo, args.conf, id_offset)
        for tid, pts in tracks.items():
            lengths.append(len(pts) / fps)
            rows += [(v.name, f"{fps:.3f}", tid, f"{x:.2f}", f"{y:.2f}", f) for x, y, f in pts]
        id_offset = max([id_offset, *tracks.keys()]) + 1
        print(f"  -> {len(tracks)} tracks")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["video", "fps", "track_id", "x", "y", "frame_id"])
        w.writerows(rows)

    lengths = np.array(lengths)
    need = (cfg.SEQ_LEN + cfg.PRED_LEN - 1) / cfg.FPS
    print()
    print(f"  videos           : {len(videos)}")
    print(f"  tracks           : {len(lengths)}")
    if len(lengths):
        print(f"  median duration  : {np.median(lengths):.2f} s")
        print(f"  tracks >= {need:.2f} s : {(lengths >= need).sum()} (long enough for SEQ+PRED)")
        print(f"  rows             : {len(rows)}")
    print(f"  output           : {args.output}")


if __name__ == "__main__":
    main()

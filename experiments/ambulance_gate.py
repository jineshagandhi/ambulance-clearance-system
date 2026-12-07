"""
ambulance_gate.py — Ambulance confidence analysis, gate effect and speed
=========================================================================
Writes ``models/experiments/ambulance_gate.json`` with:

1. ``heldout_confidence`` — for each unseen ambulance test image (same set as
   evaluate_yolo.py), the best "ambulance" confidence the detector produces.
2. ``videos`` — for every fixed-camera video in data/:
     * confidence distribution of all "ambulance" detections (on these stock
       traffic clips they are false positives: no real ambulance appears);
     * frames with an ambulance detection at the default confidence
       (no gate) vs. frames where the tracker confirms an ambulance (gate);
     * end-to-end pipeline FPS.

    python experiments/ambulance_gate.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as cfg  # noqa: E402
from evaluate_yolo import near_duplicates  # noqa: E402
from generate_trajectories import list_videos  # noqa: E402
from main import AmbulanceClearancePipeline  # noqa: E402


def pct(a, q):
    return [round(float(x), 3) for x in np.percentile(a, q)] if len(a) else None


def main():
    pipe = AmbulanceClearancePipeline(verbose=False)
    out = {"amb_conf": cfg.AMB_CONF, "amb_min_hit_fraction": round(cfg.AMB_MIN_HIT_FRACTION, 3),
           "vote_window_s": cfg.CLASS_VOTE_S}

    # 1 — unseen ambulance images
    test = sorted((cfg.AMBULANCE_DIR / "test" / "images").glob("*"))
    if test:
        train = [p for s in ("train", "valid") for p in (cfg.AMBULANCE_DIR / s / "images").glob("*")]
        dups = near_duplicates(test, train)
        best = []
        for p in test:
            if p.name in dups:
                continue
            r = pipe.detector(str(p), conf=0.05, verbose=False)[0]
            c = [float(b.conf) for b in r.boxes if int(b.cls) == cfg.AMBULANCE_CLASS_ID]
            best.append(max(c, default=0.0))
        best = np.array(best)
        out["heldout_confidence"] = {
            "images": int(len(best)), "percentiles_10_25_50": pct(best, [10, 25, 50]),
            "fraction_ge_amb_conf": round(float((best >= cfg.AMB_CONF).mean()), 3)}

    # 2 — fixed-camera videos
    out["videos"] = {}
    for v in list_videos(cfg.DATA_DIR):
        if v.name in cfg.NON_STATIC_VIDEOS:
            continue
        cap = cv2.VideoCapture(str(v))
        pipe.reset(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                   cap.get(cv2.CAP_PROP_FPS))
        confs, raw_frames, gated_frames, fps, n = [], 0, 0, [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
            r = pipe.process_frame(frame)
            fps.append(r["fps"])
            gated_frames += r["ambulance"] is not None
            # raw detector output for the same frame (low threshold for the distribution)
            res = pipe.detector(frame, conf=0.1, verbose=False)[0]
            c = [float(b.conf) for b in res.boxes if int(b.cls) == cfg.AMBULANCE_CLASS_ID]
            confs += c
            raw_frames += any(x >= cfg.YOLO_CONF for x in c)
        cap.release()
        confs = np.array(confs)
        out["videos"][v.name] = {
            "frames": n,
            "ambulance_detections": int(len(confs)),
            "confidence_percentiles_50_90_99": pct(confs, [50, 90, 99]),
            "fraction_ge_amb_conf": round(float((confs >= cfg.AMB_CONF).mean()), 3) if len(confs) else None,
            "frames_with_ambulance_no_gate": raw_frames,
            "frames_with_ambulance_gated": gated_frames,
            "pipeline_fps_mean": round(float(np.mean(fps)), 1) if fps else None,
        }
        print(v.name, out["videos"][v.name], flush=True)

    path = cfg.MODELS_DIR / "experiments" / "ambulance_gate.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print(f"-> {path}")


if __name__ == "__main__":
    main()

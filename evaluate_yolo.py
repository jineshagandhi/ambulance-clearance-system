"""
evaluate_yolo.py — Per-class detection metrics
================================================
Writes ``models/yolo_metrics.json`` with two evaluations of ``models/best.pt``:

1. ``valid`` — the merged UA-DETRAC + ambulance validation split.
   CAVEAT: Roboflow's UA-DETRAC export splits *frames*, not *sequences*:
   every validation sequence (MVI_xxxxx) also appears in training, so
   these numbers are optimistic (near-duplicate frames).

2. ``ambulance_heldout`` — the ambulance dataset's own ``test`` split, which
   ``merge_ambulance.py`` never copies into training, after removing images
   that are near-duplicates of training photos (Roboflow re-uses source
   photos across splits). This is the honest estimate of ambulance
   detection on unseen images.

    python evaluate_yolo.py
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

import config as cfg

DUP_THRESHOLD = 12.0     # mean |Δ| on 32x32 grey thumbnails (0-255 scale)


def _summary(res) -> dict:
    per_class = {}
    for i, c in enumerate(res.box.ap_class_index):
        p, r, ap50, ap = res.box.class_result(i)
        per_class[cfg.CLASS_NAMES[int(c)]] = {
            "precision": round(float(p), 4), "recall": round(float(r), 4),
            "mAP50": round(float(ap50), 4), "mAP50-95": round(float(ap), 4)}
    return {"mAP50": round(float(res.box.map50), 4),
            "mAP50-95": round(float(res.box.map), 4),
            "precision": round(float(res.box.mp), 4),
            "recall": round(float(res.box.mr), 4),
            "per_class": per_class}


def _thumb(path: Path) -> np.ndarray | None:
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return None if im is None else cv2.resize(im, (32, 32)).astype(np.float32)


def near_duplicates(candidates: list[Path], references: list[Path],
                    threshold: float = DUP_THRESHOLD) -> set[str]:
    """Names of candidates whose 32x32 grey thumbnail is within `threshold`
    mean absolute difference of any reference image."""
    refs = [t for t in map(_thumb, references) if t is not None]
    if not refs:
        return set()
    refs = np.stack(refs)
    dups = set()
    for p in candidates:
        t = _thumb(p)
        if t is not None and np.abs(refs - t).mean(axis=(1, 2)).min() < threshold:
            dups.add(p.name)
    return dups


def heldout_ambulance_yaml(tmp: Path) -> tuple[Path | None, int, int]:
    """
    Copy the ambulance test split with labels remapped to class 4, dropping
    images that are near-duplicates of any training/validation image
    (Roboflow exports can contain the same source photo in several splits).
    Returns (yaml path, images kept, near-duplicates removed).
    """
    src = cfg.AMBULANCE_DIR / "test"
    if not (src / "images").exists():
        return None, 0, 0
    test_imgs = sorted((src / "images").iterdir())
    train_imgs = [p for s in ("train", "valid")
                  for p in (cfg.AMBULANCE_DIR / s / "images").glob("*")]
    dups = near_duplicates(test_imgs, train_imgs)

    (tmp / "images").mkdir(parents=True)
    (tmp / "labels").mkdir()
    for img in test_imgs:
        if img.name in dups:
            continue
        shutil.copy2(img, tmp / "images" / img.name)
        lbl = src / "labels" / f"{img.stem}.txt"
        if lbl.exists():
            lines = [" ".join([str(cfg.AMBULANCE_CLASS_ID), *ln.split()[1:]])
                     for ln in lbl.read_text().splitlines() if len(ln.split()) >= 5]
            (tmp / "labels" / lbl.name).write_text("\n".join(lines) + "\n")
    y = tmp / "data.yaml"
    y.write_text(yaml.safe_dump({"path": str(tmp), "train": "images", "val": "images",
                                 "nc": cfg.NUM_CLASSES, "names": cfg.CLASS_NAMES}))
    return y, len(test_imgs) - len(dups), len(dups)


def main():
    if not cfg.YOLO_WEIGHTS.exists():
        raise SystemExit(f"{cfg.YOLO_WEIGHTS} not found - run train_yolo.py first")
    model = YOLO(str(cfg.YOLO_WEIGHTS))
    kw = dict(device=cfg.DEVICE, imgsz=cfg.YOLO_IMG_SIZE, plots=False,
              project=str(cfg.MODELS_DIR / "eval"), exist_ok=True, verbose=False)

    out = {"weights": cfg.YOLO_WEIGHTS.name}
    print("[eval] merged validation split")
    out["valid"] = _summary(model.val(data=str(cfg.DATASET_YAML), name="valid", **kw))
    out["valid"]["note"] = ("frame-level split: validation sequences also occur in "
                            "training, so these numbers are optimistic")

    with tempfile.TemporaryDirectory() as td:
        y, kept, removed = heldout_ambulance_yaml(Path(td) / "amb_test")
        if y is not None:
            print(f"[eval] held-out ambulance test split: {kept} images "
                  f"({removed} near-duplicates of training images removed)")
            r = _summary(model.val(data=str(y), name="ambulance_heldout", **kw))
            r["images"] = kept
            r["near_duplicates_removed"] = removed
            r["note"] = ("ambulance dataset test split (never merged into training), "
                         "minus near-duplicates of training images")
            out["ambulance_heldout"] = r

    cfg.YOLO_METRICS.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"[eval] -> {cfg.YOLO_METRICS}")


if __name__ == "__main__":
    main()

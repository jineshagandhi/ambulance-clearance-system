"""
train_yolo.py — Fine-tune YOLOv8n on UA-DETRAC + ambulance images
==================================================================
Prerequisite: the ambulance images have been merged into the UA-DETRAC
folder with ``merge_ambulance.py`` (class 4 = ambulance).

    python train_yolo.py

Outputs:
    models/yolo_train/          training logs, curves, weights
    models/best.pt              copy of the best weights (used by the pipeline)

Then run ``python evaluate_yolo.py`` for per-class metrics.
"""

import shutil

from ultralytics import YOLO

import config as cfg


def main():
    for d in (cfg.TRAIN_IMAGES, cfg.VALID_IMAGES):
        if not d.exists():
            raise SystemExit(f"images not found: {d} (see README -> Datasets)")
    n_train = len(list(cfg.TRAIN_IMAGES.glob("*.jpg")))
    n_val = len(list(cfg.VALID_IMAGES.glob("*.jpg")))
    n_amb = len(list(cfg.TRAIN_IMAGES.glob("amb_*")))
    print(f"[data] train={n_train} (ambulance {n_amb})  val={n_val}  classes={cfg.CLASS_NAMES}")
    if n_amb == 0:
        print("[warn] no ambulance images in the training set - run merge_ambulance.py first")

    cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(cfg.YOLO_BASE)
    model.train(
        data=str(cfg.DATASET_YAML),
        epochs=cfg.YOLO_EPOCHS,
        imgsz=cfg.YOLO_IMG_SIZE,
        batch=cfg.YOLO_BATCH,
        device=cfg.DEVICE,
        project=str(cfg.MODELS_DIR),
        name="yolo_train",
        exist_ok=True,
        patience=10,
        seed=cfg.SEED,
        plots=True,
    )

    src = cfg.MODELS_DIR / "yolo_train" / "weights" / "best.pt"
    if not src.exists():
        raise SystemExit(f"{src} not found - check the training log")
    shutil.copy2(src, cfg.YOLO_WEIGHTS)
    print(f"\n[done] best weights -> {cfg.YOLO_WEIGHTS}")
    print("Next: python evaluate_yolo.py")


if __name__ == "__main__":
    main()

"""
merge_ambulance.py — Merge the ambulance dataset into UA-DETRAC
================================================================
Copies the ambulance dataset's ``train`` and ``valid`` splits (Roboflow,
YOLOv8 format) into the UA-DETRAC folder, remapping every label to class 4
(ambulance). Files get an ``amb_`` prefix to avoid name collisions; running
the script twice simply overwrites the same files.

The ambulance ``test`` split is deliberately NOT merged: ``evaluate_yolo.py``
uses it as a held-out test set.

    python merge_ambulance.py                                  # default folders
    python merge_ambulance.py --ambulance-dir <path> --target-dir <path>
"""

import argparse
import shutil
from pathlib import Path

import config as cfg


def find_splits(amb_dir: Path):
    """Find train/valid/test image+label directories in the ambulance dataset."""
    splits = {}
    for split_name in ["train", "valid", "val", "test"]:
        img_dir = amb_dir / split_name / "images"
        lbl_dir = amb_dir / split_name / "labels"
        if img_dir.exists() and lbl_dir.exists():
            # map "val" to "valid" for consistency
            key = "valid" if split_name == "val" else split_name
            splits[key] = {"images": img_dir, "labels": lbl_dir}
    return splits


def remap_and_copy_labels(src_label: Path, dst_label: Path, target_class: int = cfg.AMBULANCE_CLASS_ID):
    """
    Read a YOLOv8 label file and remap every class id to `target_class`.
    """
    lines = src_label.read_text().strip().splitlines()
    remapped = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 5:
            # replace class id with target_class, keep bbox coordinates
            parts[0] = str(target_class)
            remapped.append(" ".join(parts))
    if remapped:
        dst_label.write_text("\n".join(remapped) + "\n")
        return len(remapped)
    return 0


def merge(amb_dir: Path, target_dir: Path):
    splits = find_splits(amb_dir)

    if not splits:
        print(f"[ERROR] No train/valid splits found in {amb_dir}")
        print("  Expected structure:")
        print(f"    {amb_dir}/train/images/*.jpg")
        print(f"    {amb_dir}/train/labels/*.txt")
        print(f"    {amb_dir}/valid/images/*.jpg")
        print(f"    {amb_dir}/valid/labels/*.txt")
        return

    total_images = 0
    total_labels = 0

    for split, dirs in splits.items():
        # skip test split — we only need train and valid
        if split == "test":
            continue

        dst_img = target_dir / split / "images"
        dst_lbl = target_dir / split / "labels"

        images = list(dirs["images"].glob("*.*"))
        images = [f for f in images if f.suffix.lower() in (".jpg", ".jpeg", ".png")]

        print(f"\n[{split}] Found {len(images)} ambulance images")

        copied = 0
        for img_path in images:
            # find matching label
            lbl_name = img_path.stem + ".txt"
            lbl_path = dirs["labels"] / lbl_name

            if not lbl_path.exists():
                continue

            # copy image with "amb_" prefix to avoid name collision
            dst_img_path = dst_img / f"amb_{img_path.name}"
            dst_lbl_path = dst_lbl / f"amb_{img_path.stem}.txt"

            # copy image
            shutil.copy2(img_path, dst_img_path)

            # remap labels and copy
            n = remap_and_copy_labels(lbl_path, dst_lbl_path, target_class=cfg.AMBULANCE_CLASS_ID)
            if n > 0:
                copied += 1
                total_labels += n

        total_images += copied
        print(f"  Copied {copied} images + labels to {dst_img}")

    print(f"\n{'='*50}")
    print("  MERGE COMPLETE")
    print(f"  Total ambulance images added : {total_images}")
    print(f"  Total ambulance labels added : {total_labels}")
    print(f"  Target dataset               : {target_dir}")
    print(f"{'='*50}")

    # verify final counts
    for split in ["train", "valid"]:
        img_dir = target_dir / split / "images"
        if img_dir.exists():
            n = len(list(img_dir.glob("*.*")))
            n_amb = len(list(img_dir.glob("amb_*")))
            print(f"  {split}: {n} total images ({n_amb} ambulance)")


def main():
    ap = argparse.ArgumentParser(
        description="Merge ambulance dataset into UA-DETRAC for YOLOv8 training")
    ap.add_argument("--ambulance-dir", default=str(cfg.AMBULANCE_DIR),
                    help="Path to extracted ambulance dataset (Roboflow YOLOv8 format)")
    ap.add_argument("--target-dir", default=str(cfg.DATASET_DIR),
                    help="Path to UA-DETRAC dataset (default: UA-DETRAC-DATASET.yolov8)")
    args = ap.parse_args()

    amb_dir = Path(args.ambulance_dir)
    target_dir = Path(args.target_dir)

    if not amb_dir.exists():
        print(f"[ERROR] Ambulance dataset not found: {amb_dir}")
        return

    if not target_dir.exists():
        print(f"[ERROR] Target dataset not found: {target_dir}")
        return

    print(f"[merge] Ambulance source : {amb_dir}")
    print(f"[merge] Target dataset   : {target_dir}")
    print(f"[merge] Ambulance class  : {cfg.AMBULANCE_CLASS_ID}")

    merge(amb_dir, target_dir)


if __name__ == "__main__":
    main()

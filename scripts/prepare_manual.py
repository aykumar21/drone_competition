"""Prepare dataset_manual for the two-model competition pipeline.

dataset_manual classes.txt:
    0 = civilian_vehicle (car)
    1 = roof_marker      (marker)

This script:
  1. Moves UNANNOTATED images (empty or missing label file) to
     dataset_manual/removed_unannotated/  (i.e. removes them from the set).
  2. Splits the remaining annotated images 85/15 (deterministic).
  3. Adds CAR boxes (class 0 kept, markers dropped) to the existing VisDrone
     YOLO dataset (dataset/yolo) as extra train/val images, prefixed 'manual_'.
     VisDrone data is left untouched.
  4. Builds a NEW marker-only dataset (dataset_marker) where roof_marker is
     relabeled to class 0 and car boxes are dropped.
"""

import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANUAL = ROOT / "dataset_manual"
IMG_DIR = MANUAL / "images"
LBL_DIR = MANUAL / "labels"
REMOVED = MANUAL / "removed_unannotated"

YOLO = ROOT / "dataset/yolo"                 # existing VisDrone car dataset
MARKER = ROOT / "dataset_marker"             # new marker-only dataset

CAR_SRC_CLASS = 0        # civilian_vehicle in dataset_manual
MARKER_SRC_CLASS = 1     # roof_marker in dataset_manual
VAL_FRACTION = 0.15
SEED = 42
IMG_EXTS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


def find_image(stem: str) -> Path | None:
    for ext in IMG_EXTS:
        p = IMG_DIR / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def parse_label(path: Path) -> list[tuple[int, str]]:
    """Return list of (class_id, 'cx cy w h') for valid YOLO rows."""
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            cls = int(float(parts[0]))
            coords = " ".join(f"{float(p):.6f}" for p in parts[1:])
        except ValueError:
            continue
        rows.append((cls, coords))
    return rows


def clean_unannotated() -> list[str]:
    """Move images with empty/missing labels to REMOVED. Return annotated stems."""
    (REMOVED / "images").mkdir(parents=True, exist_ok=True)
    (REMOVED / "labels").mkdir(parents=True, exist_ok=True)

    images = [p for p in IMG_DIR.iterdir() if p.suffix in IMG_EXTS]
    annotated, removed = [], 0
    for img in images:
        lbl = LBL_DIR / f"{img.stem}.txt"
        has_ann = lbl.exists() and lbl.stat().st_size > 0 and len(parse_label(lbl)) > 0
        if has_ann:
            annotated.append(img.stem)
        else:
            shutil.move(str(img), REMOVED / "images" / img.name)
            if lbl.exists():
                shutil.move(str(lbl), REMOVED / "labels" / lbl.name)
            removed += 1
    print(f"[clean] annotated={len(annotated)}  removed(unannotated)={removed}")
    return sorted(annotated)


def clear_previous_manual() -> None:
    """Remove manual_* files previously added to the VisDrone dataset (idempotent)."""
    for split in ("train", "val"):
        for sub in ("images", "labels"):
            d = YOLO / sub / split
            if d.exists():
                for f in d.glob("manual_*"):
                    f.unlink()


def build() -> None:
    random.seed(SEED)
    stems = clean_unannotated()
    random.shuffle(stems)
    n_val = int(len(stems) * VAL_FRACTION)
    val_set = set(stems[:n_val])

    clear_previous_manual()
    for split in ("train", "val"):
        (MARKER / "images" / split).mkdir(parents=True, exist_ok=True)
        (MARKER / "labels" / split).mkdir(parents=True, exist_ok=True)

    stats = {
        "car_train_img": 0, "car_val_img": 0, "car_boxes": 0,
        "mk_train_img": 0, "mk_val_img": 0, "mk_boxes": 0,
    }

    for stem in stems:
        img = find_image(stem)
        if img is None:
            continue
        split = "val" if stem in val_set else "train"
        rows = parse_label(LBL_DIR / f"{stem}.txt")

        car_lines = [f"0 {c}" for cls, c in rows if cls == CAR_SRC_CLASS]
        marker_lines = [f"0 {c}" for cls, c in rows if cls == MARKER_SRC_CLASS]

        # --- add cars to the VisDrone dataset (single 'car' class) ---
        if car_lines:
            name = f"manual_{img.name}"
            shutil.copy2(img, YOLO / "images" / split / name)
            (YOLO / "labels" / split / f"manual_{stem}.txt").write_text("\n".join(car_lines))
            stats["car_boxes"] += len(car_lines)
            stats[f"car_{split}_img"] += 1

        # --- add markers to the new marker-only dataset ---
        if marker_lines:
            shutil.copy2(img, MARKER / "images" / split / img.name)
            (MARKER / "labels" / split / f"{stem}.txt").write_text("\n".join(marker_lines))
            stats["mk_boxes"] += len(marker_lines)
            stats[f"mk_{split}_img"] += 1

    # marker dataset config
    (MARKER / "data.yaml").write_text(
        f"path: {MARKER}\ntrain: images/train\nval: images/val\n\nnames:\n  0: marker\n"
    )

    print("[car dataset additions] "
          f"train_imgs={stats['car_train_img']} val_imgs={stats['car_val_img']} "
          f"boxes={stats['car_boxes']}")
    print("[marker dataset] "
          f"train_imgs={stats['mk_train_img']} val_imgs={stats['mk_val_img']} "
          f"boxes={stats['mk_boxes']}")


if __name__ == "__main__":
    build()

"""Convert VisDrone-DET annotations to YOLO format for a single-class car detector.

VisDrone annotation columns (per line):
    bbox_left, bbox_top, bbox_width, bbox_height, score, category, truncation, occlusion

Category codes:
    0 ignored-regions, 1 pedestrian, 2 people, 3 bicycle, 4 car, 5 van,
    6 truck, 7 tricycle, 8 awning-tricycle, 9 bus, 10 motor, 11 others

We keep ONLY category == 4 (car) and drop boxes with score == 0 (ignored).
Output YOLO label line: `0 cx cy w h` (all normalized to [0, 1]).
Images are split deterministically into train/val and copied into a
YOLO-style folder layout.
"""

import random
import shutil
from pathlib import Path

from PIL import Image

# ----- config -----
CAR_CATEGORY = 4            # VisDrone "car"
VAL_FRACTION = 0.2          # 20% held out for validation
SEED = 42

RAW = Path(__file__).resolve().parents[1] / "dataset/raw/VisDrone2019-DET-val/VisDrone2019-DET-val"
# fall back if the double-nested path is not present
if not RAW.exists():
    RAW = Path(__file__).resolve().parents[1] / "dataset/raw/VisDrone2019-DET-val"

OUT = Path(__file__).resolve().parents[1] / "dataset/yolo"

IMG_SRC = RAW / "images"
ANN_SRC = RAW / "annotations"


def convert_one(ann_path: Path, img_w: int, img_h: int) -> list[str]:
    """Return YOLO label lines for car boxes in a VisDrone annotation file."""
    lines: list[str] = []
    for raw_line in ann_path.read_text().splitlines():
        raw_line = raw_line.strip().rstrip(",")
        if not raw_line:
            continue
        parts = raw_line.split(",")
        if len(parts) < 6:
            continue
        try:
            x, y, w, h = (int(float(p)) for p in parts[:4])
            score = int(float(parts[4]))
            category = int(float(parts[5]))
        except ValueError:
            continue
        if score == 0:                 # ignored region
            continue
        if category != CAR_CATEGORY:   # keep cars only
            continue
        if w <= 0 or h <= 0:
            continue
        # clip to image bounds
        x = max(0, min(x, img_w - 1))
        y = max(0, min(y, img_h - 1))
        w = min(w, img_w - x)
        h = min(h, img_h - y)
        cx = (x + w / 2) / img_w
        cy = (y + h / 2) / img_h
        nw = w / img_w
        nh = h / img_h
        lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    return lines


def main() -> None:
    random.seed(SEED)

    images = sorted(p for p in IMG_SRC.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images:
        raise SystemExit(f"No images found under {IMG_SRC}")

    random.shuffle(images)
    n_val = int(len(images) * VAL_FRACTION)
    val_set = set(images[:n_val])

    for split in ("train", "val"):
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

    stats = {"train": 0, "val": 0}
    box_stats = {"train": 0, "val": 0}
    empty = {"train": 0, "val": 0}

    for img_path in images:
        split = "val" if img_path in val_set else "train"
        try:
            with Image.open(img_path) as im:
                img_w, img_h = im.size
        except Exception as exc:  # noqa: BLE001
            print(f"skip unreadable image {img_path.name}: {exc}")
            continue

        ann_path = ANN_SRC / (img_path.stem + ".txt")
        label_lines = convert_one(ann_path, img_w, img_h) if ann_path.exists() else []

        shutil.copy2(img_path, OUT / "images" / split / img_path.name)
        (OUT / "labels" / split / (img_path.stem + ".txt")).write_text("\n".join(label_lines))

        stats[split] += 1
        box_stats[split] += len(label_lines)
        if not label_lines:
            empty[split] += 1

    print("=== conversion summary ===")
    for split in ("train", "val"):
        print(f"{split}: {stats[split]} images | {box_stats[split]} car boxes | "
              f"{empty[split]} images with no cars")


if __name__ == "__main__":
    main()

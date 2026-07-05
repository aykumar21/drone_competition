"""Build the YOLO dataset using the canonical VisDrone split.

    train  <- VisDrone2019-DET-train  (~6471 images)
    val    <- VisDrone2019-DET-val    (548 images)

Single-class car detector: keep VisDrone category 4 (car), drop ignored
regions (score == 0). Output normalized YOLO labels `0 cx cy w h`.
"""

import shutil
from pathlib import Path

from PIL import Image

CAR_CATEGORY = 4
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "dataset/raw"
OUT = ROOT / "dataset/yolo"

SPLITS = {
    "train": RAW / "VisDrone2019-DET-train",
    "val": RAW / "VisDrone2019-DET-val/VisDrone2019-DET-val",
}


def convert_one(ann_path: Path, img_w: int, img_h: int) -> list[str]:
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
        if score == 0 or category != CAR_CATEGORY or w <= 0 or h <= 0:
            continue
        x = max(0, min(x, img_w - 1))
        y = max(0, min(y, img_h - 1))
        w = min(w, img_w - x)
        h = min(h, img_h - y)
        cx, cy = (x + w / 2) / img_w, (y + h / 2) / img_h
        lines.append(f"0 {cx:.6f} {cy:.6f} {w / img_w:.6f} {h / img_h:.6f}")
    return lines


def build_split(name: str, src: Path) -> None:
    if not src.exists():
        # handle single vs double nested val path
        alt = src.parent
        src = alt if (alt / "images").exists() else src
    img_dir, ann_dir = src / "images", src / "annotations"
    out_img = OUT / "images" / name
    out_lbl = OUT / "labels" / name
    # clean previous contents for a fresh, correct split
    for d in (out_img, out_lbl):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    n_img = n_box = n_empty = 0
    for img_path in images:
        try:
            with Image.open(img_path) as im:
                img_w, img_h = im.size
        except Exception as exc:  # noqa: BLE001
            print(f"skip {img_path.name}: {exc}")
            continue
        ann_path = ann_dir / (img_path.stem + ".txt")
        labels = convert_one(ann_path, img_w, img_h) if ann_path.exists() else []
        shutil.copy2(img_path, out_img / img_path.name)
        (out_lbl / (img_path.stem + ".txt")).write_text("\n".join(labels))
        n_img += 1
        n_box += len(labels)
        n_empty += 0 if labels else 1
    print(f"{name}: {n_img} images | {n_box} car boxes | {n_empty} images with no cars")


def main() -> None:
    for name, src in SPLITS.items():
        build_split(name, src)
    print("done -> dataset/yolo")


if __name__ == "__main__":
    main()

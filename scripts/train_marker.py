"""Train a dedicated YOLOv11 model to detect ONLY roof markers.

Uses dataset_marker (built from dataset_manual, roof_marker relabeled to
class 0, car boxes dropped). Markers are small, and the training set is small,
so we use high resolution + strong augmentation + more epochs with patience.
Single class: marker.
"""

from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset_marker/data.yaml"


def main() -> None:
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Training device: {device}")

    model = YOLO("yolo11s.pt")

    model.train(
        data=str(DATA),
        epochs=150,
        imgsz=1280,
        batch=16,
        device=device,
        patience=40,
        optimizer="auto",
        cos_lr=True,
        mosaic=1.0,
        close_mosaic=15,
        scale=0.5,
        fliplr=0.5,
        flipud=0.5,          # markers have no canonical orientation from above
        degrees=10.0,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        workers=16,
        project=str(ROOT / "runs"),
        name="marker_yolov11s_1280",
        exist_ok=True,
        plots=True,
        seed=42,
    )

    metrics = model.val()
    print("=== MARKER validation metrics ===")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"mAP50:    {metrics.box.map50:.4f}")
    print(f"precision:{metrics.box.mp:.4f}")
    print(f"recall:   {metrics.box.mr:.4f}")


if __name__ == "__main__":
    main()

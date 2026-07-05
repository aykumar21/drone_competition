"""Retrain the car detector on VisDrone + manual (dataset_manual) car boxes.

Warm-starts from the previous full-VisDrone best.pt so it keeps everything it
already learned and just adapts to the added competition-domain images.
Single class: car.
"""

from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset/yolo/data.yaml"
PREV_BEST = ROOT / "runs/car_yolov11s_1280_full/weights/best.pt"


def main() -> None:
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Training device: {device}")

    # warm-start from previous car model if available, else COCO-pretrained
    start = str(PREV_BEST) if PREV_BEST.exists() else "yolo11s.pt"
    print(f"Starting weights: {start}")
    model = YOLO(start)

    model.train(
        data=str(DATA),
        epochs=80,
        imgsz=1280,
        batch=16,
        device=device,
        patience=20,
        optimizer="auto",
        cos_lr=True,
        mosaic=1.0,
        close_mosaic=10,
        scale=0.5,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        workers=16,
        project=str(ROOT / "runs"),
        name="car_yolov11s_1280_v2",
        exist_ok=True,
        plots=True,
        seed=42,
    )

    metrics = model.val()
    print("=== CAR validation metrics ===")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"mAP50:    {metrics.box.map50:.4f}")
    print(f"precision:{metrics.box.mp:.4f}")
    print(f"recall:   {metrics.box.mr:.4f}")


if __name__ == "__main__":
    main()

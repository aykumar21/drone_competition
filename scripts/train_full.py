"""Train YOLOv11 on the FULL VisDrone dataset (DET-train + DET-val split).

Same precise-small-car recipe as train.py, scaled to the full 6471-image
training set. Uses the canonical DET-val (548 imgs) for validation.
"""

from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset/yolo/data.yaml"


def main() -> None:
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Training device: {device} "
          f"({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    model = YOLO("yolo11s.pt")

    model.train(
        data=str(DATA),
        epochs=100,
        imgsz=1280,
        batch=16,
        device=device,
        patience=25,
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
        name="car_yolov11s_1280_full",
        exist_ok=True,
        plots=True,
        seed=42,
    )

    metrics = model.val()
    print("=== validation metrics ===")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"mAP50:    {metrics.box.map50:.4f}")
    print(f"precision:{metrics.box.mp:.4f}")
    print(f"recall:   {metrics.box.mr:.4f}")


if __name__ == "__main__":
    main()

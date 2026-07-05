"""Train YOLOv11 to detect cars in drone imagery (VisDrone).

Optimised for PRECISE detection of small cars in aerial views:
  * high input resolution (imgsz=1280) so tiny cars survive downsampling
  * COCO-pretrained weights for transfer learning
  * augmentation tuned for aerial scenes (scale/mosaic, no vertical flip)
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

    # yolo11s = good accuracy/speed for small aerial objects.
    # Bump to yolo11m.pt / yolo11l.pt for even higher precision if desired.
    model = YOLO("yolo11s.pt")

    model.train(
        data=str(DATA),
        epochs=100,
        imgsz=1280,          # high res -> small cars stay detectable
        batch=16,
        device=device,
        patience=25,         # early stop if val mAP plateaus
        optimizer="auto",
        cos_lr=True,
        # augmentation
        mosaic=1.0,
        close_mosaic=10,     # disable mosaic for last 10 epochs -> cleaner convergence
        scale=0.5,
        fliplr=0.5,
        flipud=0.0,          # aerial cars have no meaningful up/down flip
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        # bookkeeping
        project=str(ROOT / "runs"),
        name="car_yolov11s_1280",
        exist_ok=True,
        plots=True,
        seed=42,
    )

    # Evaluate best weights on the val split.
    metrics = model.val()
    print("=== validation metrics ===")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"mAP50:    {metrics.box.map50:.4f}")
    print(f"precision:{metrics.box.mp:.4f}")
    print(f"recall:   {metrics.box.mr:.4f}")


if __name__ == "__main__":
    main()

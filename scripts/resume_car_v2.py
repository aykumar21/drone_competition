"""Resume the interrupted car_yolov11s_1280_v2 training from its last checkpoint."""

from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
LAST = ROOT / "runs/car_yolov11s_1280_v2/weights/last.pt"


def main() -> None:
    if not LAST.exists():
        raise SystemExit(f"No checkpoint to resume from: {LAST}")
    print(f"Resuming from {LAST}")
    model = YOLO(str(LAST))
    model.train(resume=True)   # continues with the saved config/epoch

    metrics = model.val()
    print("=== CAR validation metrics ===")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"mAP50:    {metrics.box.map50:.4f}")
    print(f"precision:{metrics.box.mp:.4f}")
    print(f"recall:   {metrics.box.mr:.4f}")


if __name__ == "__main__":
    main()

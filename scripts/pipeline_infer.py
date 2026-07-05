"""Two-stage competition pipeline: detect cars, then find roof markers.

Stage 1: car model detects every car in the full drone image.
Stage 2: each detected car bounding box is cropped and passed to the marker
         model, which decides whether that car has a roof marker.

Output: annotated image(s) + a printed/JSON summary of which cars are marked.

Usage:
    python scripts/pipeline_infer.py --source path/to/img_or_folder \
        [--car-weights ...best.pt] [--marker-weights ...best.pt] \
        [--car-conf 0.25] [--marker-conf 0.25] [--pad 0.10] [--out runs/pipeline]
"""

import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CAR = ROOT / "runs/car_yolov11s_1280_v2/weights/best.pt"
DEFAULT_MARKER = ROOT / "runs/marker_yolov11s_1280/weights/best.pt"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG"}


def gather_images(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    return sorted(p for p in source.rglob("*") if p.suffix in IMG_EXTS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--car-weights", default=str(DEFAULT_CAR))
    ap.add_argument("--marker-weights", default=str(DEFAULT_MARKER))
    ap.add_argument("--car-conf", type=float, default=0.25)
    ap.add_argument("--marker-conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--pad", type=float, default=0.10, help="fractional padding around car crop")
    ap.add_argument("--device", default=None, help="cuda device index or 'cpu'")
    ap.add_argument("--out", default=str(ROOT / "runs/pipeline"))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    car_model = YOLO(args.car_weights)
    marker_model = YOLO(args.marker_weights)

    images = gather_images(Path(args.source))
    if not images:
        raise SystemExit(f"No images found at {args.source}")

    summary = []
    for img_path in images:
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"skip unreadable {img_path}")
            continue
        h, w = image.shape[:2]

        car_res = car_model.predict(image, conf=args.car_conf, imgsz=args.imgsz,
                                     device=args.device, verbose=False)[0]
        cars = []
        for box in car_res.boxes:
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            car_conf = float(box.conf[0])

            # pad the crop a little so an edge marker isn't clipped
            pw, ph = int((x2 - x1) * args.pad), int((y2 - y1) * args.pad)
            cx1, cy1 = max(0, x1 - pw), max(0, y1 - ph)
            cx2, cy2 = min(w, x2 + pw), min(h, y2 + ph)
            crop = image[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                continue

            mk_res = marker_model.predict(crop, conf=args.marker_conf, imgsz=args.imgsz,
                                          device=args.device, verbose=False)[0]
            markers = []
            for mb in mk_res.boxes:
                mx1, my1, mx2, my2 = (int(v) for v in mb.xyxy[0].tolist())
                # map crop coords back to full-image coords
                markers.append({
                    "conf": round(float(mb.conf[0]), 3),
                    "xyxy": [cx1 + mx1, cy1 + my1, cx1 + mx2, cy1 + my2],
                })

            has_marker = len(markers) > 0
            cars.append({
                "car_conf": round(car_conf, 3),
                "xyxy": [x1, y1, x2, y2],
                "has_marker": has_marker,
                "markers": markers,
            })

            # draw: marked car = red, unmarked = green
            color = (0, 0, 255) if has_marker else (0, 200, 0)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            if has_marker:
                best_mk = max(m["conf"] for m in markers)
                label = f"car {car_conf:.2f} +MARKER {best_mk:.2f}"
            else:
                label = f"car {car_conf:.2f}"
            cv2.putText(image, label, (x1, max(0, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            for m in markers:
                bx1, by1, bx2, by2 = m["xyxy"]
                cv2.rectangle(image, (bx1, by1), (bx2, by2), (0, 165, 255), 2)
                cv2.putText(image, f"{m['conf']:.2f}", (bx1, max(0, by1 - 3)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)

        n_marked = sum(1 for c in cars if c["has_marker"])
        out_path = out_dir / img_path.name
        cv2.imwrite(str(out_path), image)
        print(f"{img_path.name}: {len(cars)} cars, {n_marked} with roof marker -> {out_path.name}")
        summary.append({"image": img_path.name, "cars": len(cars),
                        "marked_cars": n_marked, "detections": cars})

    (out_dir / "results.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved annotated images + results.json to {out_dir}")


if __name__ == "__main__":
    main()

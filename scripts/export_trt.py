#!/usr/bin/env python3
"""Export TensorRT engines for the car + marker YOLO models (Jetson Orin).

Run with the webapp stopped so GPU memory is free::

    pkill -f webapp.py
    python3 scripts/export_trt.py

Engines are written next to the ``.pt`` weights and picked up automatically
via :func:`pipeline_live.resolve_weights`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

from pipeline_live import DEFAULT_CAR, DEFAULT_MARKER

ROOT = Path(__file__).resolve().parents[1]


def export_one(weights: Path, imgsz: int, batch: int = 1, workspace: int = 2) -> Path:
    print(f"\n=== Export {weights.name} imgsz={imgsz} batch={batch} ===")
    out = YOLO(str(weights)).export(
        format="engine",
        imgsz=imgsz,
        half=True,
        device=0,
        simplify=True,
        workspace=workspace,
        batch=batch,
    )
    engine = Path(out)
    print(f"    -> {engine} ({engine.stat().st_size / 1e6:.1f} MB)")
    return engine


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--car-weights", default=str(DEFAULT_CAR))
    ap.add_argument("--marker-weights", default=str(DEFAULT_MARKER))
    ap.add_argument("--car-imgsz", type=int, default=960)
    ap.add_argument("--marker-imgsz", type=int, default=384)
    ap.add_argument("--marker-batch", type=int, default=8,
                    help="max batched car-crops for marker engine")
    args = ap.parse_args()

    car = Path(args.car_weights)
    mk = Path(args.marker_weights)
    if not car.is_file():
        raise SystemExit(f"car weights not found: {car}")
    if not mk.is_file():
        raise SystemExit(f"marker weights not found: {mk}")

    export_one(car, args.car_imgsz, batch=1, workspace=4)
    export_one(mk, args.marker_imgsz, batch=args.marker_batch, workspace=2)
    print("\nDone. Restart webapp — it will auto-load .engine files.")


if __name__ == "__main__":
    main()

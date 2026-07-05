"""RT-DETR wrapper. Single responsibility: frame in -> annotated frame + detections out.

Pure and testable: no streaming, no threads, no web concerns here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ultralytics import RTDETR


@dataclass(frozen=True)
class Detection:
    """One detection in pixel coords, decoupled from ultralytics objects."""

    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls_id: int
    name: str


class Detector:
    def __init__(self, model_path: str, device, conf: float = 0.25, imgsz: int = 640):
        # RT-DETR weights must be loaded via the RTDETR class (not YOLO) so the
        # correct architecture/postprocess is used. Matches uav-yolo-detection.
        self.model = RTDETR(model_path)
        self.device = device
        self.conf = conf
        self.imgsz = imgsz
        # Warm up so the first real frame isn't slowed by lazy CUDA init.
        self._warmup()

    def _warmup(self) -> None:
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        try:
            self.infer(dummy)
        except Exception:
            # Warmup is best-effort; real inference will surface any real error.
            pass

    def infer(self, frame: np.ndarray):
        """Run detection on a single BGR frame.

        Returns (annotated_bgr_frame, boxes) where boxes is the ultralytics
        Boxes object (may be empty). annotated frame has the same shape as input.
        """
        results = self.model.predict(
            frame,
            device=self.device,
            conf=self.conf,
            imgsz=self.imgsz,
            verbose=False,
        )
        result = results[0]
        annotated = result.plot()  # BGR ndarray with boxes/labels drawn
        return annotated, result.boxes

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run detection and return structured detections (no drawing)."""
        results = self.model.predict(
            frame,
            device=self.device,
            conf=self.conf,
            imgsz=self.imgsz,
            verbose=False,
        )
        result = results[0]
        names = result.names
        out: list[Detection] = []
        for box in result.boxes:
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
            cls_id = int(box.cls[0])
            out.append(
                Detection(
                    x1=x1, y1=y1, x2=x2, y2=y2,
                    conf=float(box.conf[0]),
                    cls_id=cls_id,
                    name=names.get(cls_id, str(cls_id)),
                )
            )
        return out

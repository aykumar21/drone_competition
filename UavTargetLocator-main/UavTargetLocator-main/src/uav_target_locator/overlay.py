"""Drawing. Single responsibility: render boxes + labels (and GPS when available)
onto a frame. Kept apart from the pipeline so drawing is easy to tweak/test.

Font and line sizes scale with frame width so labels stay legible at 720p..4K.
"""

from __future__ import annotations

import cv2
import numpy as np

from .detector import Detection
from .tracker import Track
from .geolocate import LocationEstimate

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_BOX_COLOR = (255, 128, 0)      # BGR, blue-ish
_TEXT_COLOR = (255, 255, 255)
_TEXT_BG = (0, 0, 0)
_TARGET_COLOR = (0, 255, 0)     # BGR green: confirmed target
_BEST_COLOR = (0, 255, 255)     # BGR yellow: the one reported over MAVLink


def _scale(width: int) -> tuple[float, int]:
    """Return (font_scale, thickness) appropriate for the frame width."""
    s = max(0.5, width / 1920.0)
    return s, max(1, round(2 * s))


def _label(img, x: int, y: int, lines: list[str], font_scale: float, thick: int) -> None:
    """Draw a multi-line label with a dark background anchored at (x, y) top-left."""
    pad = max(2, round(4 * font_scale))
    sizes = [cv2.getTextSize(t, _FONT, font_scale, thick)[0] for t in lines]
    lh = max(h for _, h in sizes) + pad
    w = max(wd for wd, _ in sizes) + 2 * pad
    y = max(y, lh * len(lines))
    cv2.rectangle(img, (x, y - lh * len(lines)), (x + w, y), _TEXT_BG, -1)
    for i, t in enumerate(lines):
        ty = y - lh * (len(lines) - 1 - i) - pad
        cv2.putText(img, t, (x + pad, ty), _FONT, font_scale, _TEXT_COLOR, thick, cv2.LINE_AA)


def draw_detections(
    frame: np.ndarray,
    items: list[tuple[Detection, LocationEstimate | None]],
) -> np.ndarray:
    h, w = frame.shape[:2]
    font_scale, thick = _scale(w)

    for det, est in items:
        p1 = (round(det.x1), round(det.y1))
        p2 = (round(det.x2), round(det.y2))
        cv2.rectangle(frame, p1, p2, _BOX_COLOR, thick)

        lines = [f"{det.name} {det.conf:.2f}"]
        if est is not None and est.valid and est.target_lat_deg is not None:
            lines.append(f"{est.target_lat_deg:.6f},{est.target_lon_deg:.6f}")
            lines.append(f"d={est.distance_m:.0f}m {est.relative_direction} +/-{est.error_radius_m:.0f}m")
            if est.quality_flags:
                lines.append("!" + ",".join(est.quality_flags))
        _label(frame, p1[0], p1[1], lines, font_scale, thick)

    return frame


def draw_status(frame: np.ndarray, fps: float, telemetry_state: str) -> None:
    _, thick = _scale(frame.shape[1])
    cv2.putText(frame, f"{fps:4.1f} FPS  telem:{telemetry_state}", (10, 30),
                _FONT, 0.7, (0, 255, 0), max(1, thick), cv2.LINE_AA)


def draw_targets(
    frame: np.ndarray,
    items: list[tuple[Track, "LocationEstimate | None"]],
    best_id: int | None = None,
) -> np.ndarray:
    """Draw confirmed targets on top of the raw detections. The best target (the one
    reported over MAVLink) is drawn in yellow with a '*'; others in green."""
    h, w = frame.shape[:2]
    font_scale, thick = _scale(w)

    for tr, est in items:
        is_best = best_id is not None and tr.track_id == best_id
        color = _BEST_COLOR if is_best else _TARGET_COLOR
        p1 = (round(tr.car.x1), round(tr.car.y1))
        p2 = (round(tr.car.x2), round(tr.car.y2))
        cv2.rectangle(frame, p1, p2, color, thick + 1)

        tag = "TARGET*" if is_best else "TARGET"
        lines = [f"{tag} #{tr.track_id} c={tr.containment:.2f}"]
        if est is not None and est.valid and est.target_lat_deg is not None:
            lines.append(f"{est.target_lat_deg:.6f},{est.target_lon_deg:.6f}")
        _label(frame, p1[0], p2[1], lines, font_scale, thick)   # anchor at box bottom

    return frame

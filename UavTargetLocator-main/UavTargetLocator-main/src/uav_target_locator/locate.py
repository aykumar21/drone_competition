"""Glue between a Detection and the vendored geolocate estimator.

Single responsibility: given one detection + frame size + telemetry + intrinsics
(+ the commanded gimbal orientation), return a LocationEstimate (or None when GPS
can't be computed)."""

from __future__ import annotations

from .geolocate import (
    BoundingBox,
    CameraIntrinsics,
    DroneTelemetry,
    FrameSize,
    GimbalOrientation,
    LocationEstimate,
    LocatorConfig,
    estimate_target_location,
)

from .detector import Detection


def locate(
    det: Detection,
    width: int,
    height: int,
    telemetry: DroneTelemetry | None,
    intrinsics: CameraIntrinsics | None,
    camera_to_body_yaw_offset_deg: float = 0.0,
    gimbal: GimbalOrientation | None = None,
) -> LocationEstimate | None:
    if telemetry is None or intrinsics is None:
        return None
    bbox = BoundingBox(
        x1=det.x1, y1=det.y1, x2=det.x2, y2=det.y2,
        confidence=det.conf, class_name=det.name,
    )
    return estimate_target_location(
        bbox=bbox,
        frame=FrameSize(width=width, height=height),
        telemetry=telemetry,
        intrinsics=intrinsics,
        gimbal=gimbal,
        config=LocatorConfig(camera_to_body_yaw_offset_deg=camera_to_body_yaw_offset_deg),
    )

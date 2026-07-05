"""Vendored bbox->GPS geolocation. Upstream: ../drone-GPS-locate (package target_gps_locate).

Kept line-comparable to upstream so future algorithm fixes can be diffed across, with one
deliberate deviation: the `unexpected_frame_size` fatal check is removed — the runtime's
bbox and frame always come from the same image, and dev mode plays arbitrary-resolution
videos. cli.py/event.py/calibration.py are not vendored (unused by this runtime)."""

from .locator import estimate_target_location
from .models import (
    BoundingBox,
    CameraIntrinsics,
    DroneTelemetry,
    FrameSize,
    GimbalOrientation,
    LocatorConfig,
    LocationEstimate,
)

__all__ = [
    "BoundingBox",
    "CameraIntrinsics",
    "DroneTelemetry",
    "FrameSize",
    "GimbalOrientation",
    "LocatorConfig",
    "LocationEstimate",
    "estimate_target_location",
]

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Any


@dataclass(frozen=True)
class BoundingBox:
    """YOLO-style xyxy bounding box in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float | None = None
    class_name: str = "car"

    def bottom_center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, self.y2)

    def as_xyxy(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    def validate(self, frame: FrameSize) -> list[str]:
        flags: list[str] = []
        values = [self.x1, self.y1, self.x2, self.y2]
        if not all(isfinite(v) for v in values):
            return ["invalid_bbox"]
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            return ["invalid_bbox"]
        if self.x1 < 0 or self.y1 < 0 or self.x2 > frame.width or self.y2 > frame.height:
            flags.append("bbox_outside_frame")
        return flags


@dataclass(frozen=True)
class FrameSize:
    width: int
    height: int

    def validate(self) -> list[str]:
        if self.width <= 0 or self.height <= 0:
            return ["invalid_frame_size"]
        return []


@dataclass(frozen=True)
class DroneTelemetry:
    lat_deg: float
    lon_deg: float
    agl_altitude_m: float
    heading_deg: float
    timestamp: str | float | int | None = None

    def validate(self) -> list[str]:
        flags: list[str] = []
        if not isfinite(self.lat_deg) or not -90.0 <= self.lat_deg <= 90.0:
            flags.append("invalid_drone_lat")
        if not isfinite(self.lon_deg) or not -180.0 <= self.lon_deg <= 180.0:
            flags.append("invalid_drone_lon")
        if not isfinite(self.agl_altitude_m) or self.agl_altitude_m <= 0:
            flags.append("invalid_agl_altitude")
        if not isfinite(self.heading_deg):
            flags.append("invalid_heading")
        return flags


@dataclass(frozen=True)
class GimbalOrientation:
    """Tarot gimbal orientation in degrees.

    pitch_deg uses the common gimbal convention:
    -90 means the camera points straight down, 0 means horizontal forward.
    yaw_deg is relative to the drone nose; positive yaw points to the right.
    roll_deg is kept for future use and defaults to level.
    """

    pitch_deg: float = -90.0
    yaw_deg: float = 0.0
    roll_deg: float = 0.0

    def validate(self) -> list[str]:
        flags: list[str] = []
        if not isfinite(self.pitch_deg):
            flags.append("invalid_gimbal_pitch")
        if not isfinite(self.yaw_deg):
            flags.append("invalid_gimbal_yaw")
        if not isfinite(self.roll_deg):
            flags.append("invalid_gimbal_roll")
        return flags


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    distortion_coeffs: tuple[float, ...] = ()
    distortion_model: str = "opencv"

    def validate(self) -> list[str]:
        flags: list[str] = []
        if not all(isfinite(v) for v in [self.fx, self.fy, self.cx, self.cy]):
            flags.append("invalid_camera_intrinsics")
        if self.fx <= 0 or self.fy <= 0:
            flags.append("invalid_camera_intrinsics")
        if not all(isfinite(v) for v in self.distortion_coeffs):
            flags.append("invalid_distortion_coeffs")
        if self.distortion_model not in {"none", "opencv"}:
            flags.append("unsupported_distortion_model")
        return flags

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> CameraIntrinsics:
        if "camera_matrix" in data:
            matrix = data["camera_matrix"]
            fx = float(matrix[0][0])
            fy = float(matrix[1][1])
            cx = float(matrix[0][2])
            cy = float(matrix[1][2])
        else:
            fx = float(data["fx"])
            fy = float(data["fy"])
            cx = float(data["cx"])
            cy = float(data["cy"])

        coeffs = data.get("distortion_coeffs", data.get("dist_coeffs", ()))
        return cls(
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            distortion_coeffs=tuple(float(v) for v in coeffs),
            distortion_model=str(data.get("distortion_model", "opencv")),
        )


@dataclass(frozen=True)
class LocatorConfig:
    camera_to_body_yaw_offset_deg: float = 0.0
    min_operating_altitude_m: float = 60.0
    max_operating_altitude_m: float = 120.0
    edge_margin_ratio: float = 0.08
    center_deadband_m: float = 1.0
    min_ground_ray_down_component: float = 1e-6
    base_error_m: float = 3.0
    assumed_level_error_deg: float = 3.0
    heading_error_deg: float = 3.0
    gimbal_pitch_error_deg: float = 2.0
    gimbal_yaw_error_deg: float = 2.0
    altitude_error_ratio: float = 0.03


@dataclass(frozen=True)
class LocationEstimate:
    valid: bool
    target_lat_deg: float | None
    target_lon_deg: float | None
    x_right_m: float | None
    y_forward_m: float | None
    east_m: float | None
    north_m: float | None
    distance_m: float | None
    bearing_deg: float | None
    relative_direction: str | None
    error_radius_m: float | None
    quality_flags: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "target_lat": self.target_lat_deg,
            "target_lon": self.target_lon_deg,
            "x_right_m": self.x_right_m,
            "y_forward_m": self.y_forward_m,
            "east_m": self.east_m,
            "north_m": self.north_m,
            "distance_m": self.distance_m,
            "bearing_deg": self.bearing_deg,
            "relative_direction": self.relative_direction,
            "error_radius_m": self.error_radius_m,
            "quality_flags": list(self.quality_flags),
        }

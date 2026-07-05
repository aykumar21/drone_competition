from __future__ import annotations

from math import isclose

from uav_target_locator.geolocate import (
    BoundingBox,
    CameraIntrinsics,
    DroneTelemetry,
    FrameSize,
    GimbalOrientation,
    LocatorConfig,
    estimate_target_location,
)
from uav_target_locator.geolocate.locator import body_to_enu


def intrinsics() -> CameraIntrinsics:
    return CameraIntrinsics(
        fx=1000.0,
        fy=1000.0,
        cx=960.0,
        cy=540.0,
        distortion_coeffs=(),
        distortion_model="none",
    )


def telemetry(altitude: float = 100.0, heading: float = 0.0) -> DroneTelemetry:
    return DroneTelemetry(
        lat_deg=25.0,
        lon_deg=121.0,
        agl_altitude_m=altitude,
        heading_deg=heading,
    )


def gimbal(pitch: float = -90.0, yaw: float = 0.0, roll: float = 0.0) -> GimbalOrientation:
    return GimbalOrientation(pitch_deg=pitch, yaw_deg=yaw, roll_deg=roll)


def test_center_bbox_returns_drone_position() -> None:
    estimate = estimate_target_location(
        bbox=BoundingBox(900, 480, 1020, 540),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(),
        intrinsics=intrinsics(),
    )

    assert estimate.valid
    assert estimate.relative_direction == "center"
    assert isclose(estimate.x_right_m or 0.0, 0.0, abs_tol=1e-9)
    assert isclose(estimate.y_forward_m or 0.0, 0.0, abs_tol=1e-9)
    assert isclose(estimate.target_lat_deg or 0.0, 25.0, abs_tol=1e-9)
    assert isclose(estimate.target_lon_deg or 0.0, 121.0, abs_tol=1e-9)


def test_image_top_maps_to_drone_front() -> None:
    estimate = estimate_target_location(
        bbox=BoundingBox(900, 380, 1020, 440),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(),
        intrinsics=intrinsics(),
    )

    assert estimate.valid
    assert estimate.relative_direction == "front"
    assert isclose(estimate.y_forward_m or 0.0, 10.0, abs_tol=1e-9)
    assert (estimate.target_lat_deg or 0.0) > 25.0


def test_image_right_maps_to_drone_right() -> None:
    estimate = estimate_target_location(
        bbox=BoundingBox(1000, 480, 1120, 540),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(),
        intrinsics=intrinsics(),
    )

    assert estimate.valid
    assert estimate.relative_direction == "right"
    assert isclose(estimate.x_right_m or 0.0, 10.0, abs_tol=1e-9)
    assert (estimate.target_lon_deg or 0.0) > 121.0


def test_altitude_scales_ground_offset() -> None:
    estimate_60m = estimate_target_location(
        bbox=BoundingBox(900, 380, 1020, 440),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(altitude=60.0),
        intrinsics=intrinsics(),
    )
    estimate_120m = estimate_target_location(
        bbox=BoundingBox(900, 380, 1020, 440),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(altitude=120.0),
        intrinsics=intrinsics(),
    )

    assert estimate_60m.valid
    assert estimate_120m.valid
    assert isclose((estimate_120m.y_forward_m or 0.0), 2.0 * (estimate_60m.y_forward_m or 0.0))


def test_heading_rotates_forward_offset_to_east() -> None:
    estimate = estimate_target_location(
        bbox=BoundingBox(900, 380, 1020, 440),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(heading=90.0),
        intrinsics=intrinsics(),
    )

    assert estimate.valid
    assert isclose(estimate.east_m or 0.0, 10.0, abs_tol=1e-9)
    assert isclose(estimate.north_m or 0.0, 0.0, abs_tol=1e-9)
    assert (estimate.target_lon_deg or 0.0) > 121.0


def test_camera_to_body_yaw_offset_rotates_image_top_to_right() -> None:
    estimate = estimate_target_location(
        bbox=BoundingBox(900, 380, 1020, 440),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(),
        intrinsics=intrinsics(),
        config=LocatorConfig(camera_to_body_yaw_offset_deg=90.0),
    )

    assert estimate.valid
    assert estimate.relative_direction == "right"
    assert isclose(estimate.x_right_m or 0.0, 10.0, abs_tol=1e-9)
    assert isclose(estimate.y_forward_m or 0.0, 0.0, abs_tol=1e-9)


def test_gimbal_yaw_rotates_image_top_to_right() -> None:
    estimate = estimate_target_location(
        bbox=BoundingBox(900, 380, 1020, 440),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(),
        intrinsics=intrinsics(),
        gimbal=gimbal(pitch=-90.0, yaw=90.0),
    )

    assert estimate.valid
    assert estimate.relative_direction == "right"
    assert isclose(estimate.x_right_m or 0.0, 10.0, abs_tol=1e-9)
    assert isclose(estimate.y_forward_m or 0.0, 0.0, abs_tol=1e-9)


def test_gimbal_pitch_projects_center_forward() -> None:
    estimate = estimate_target_location(
        bbox=BoundingBox(900, 480, 1020, 540),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(),
        intrinsics=intrinsics(),
        gimbal=gimbal(pitch=-45.0, yaw=0.0),
    )

    assert estimate.valid
    assert estimate.relative_direction == "front"
    assert isclose(estimate.x_right_m or 0.0, 0.0, abs_tol=1e-9)
    assert isclose(estimate.y_forward_m or 0.0, 100.0, abs_tol=1e-9)


def test_gimbal_horizontal_center_ray_is_invalid() -> None:
    estimate = estimate_target_location(
        bbox=BoundingBox(900, 480, 1020, 540),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(),
        intrinsics=intrinsics(),
        gimbal=gimbal(pitch=0.0, yaw=0.0),
    )

    assert not estimate.valid
    assert "ray_parallel_to_ground" in estimate.quality_flags
    assert estimate.target_lat_deg is None


def test_gimbal_upward_center_ray_is_invalid() -> None:
    estimate = estimate_target_location(
        bbox=BoundingBox(900, 480, 1020, 540),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(),
        intrinsics=intrinsics(),
        gimbal=gimbal(pitch=10.0, yaw=0.0),
    )

    assert not estimate.valid
    assert "ray_points_above_horizon" in estimate.quality_flags
    assert estimate.target_lat_deg is None


def test_non_fullhd_frame_is_valid() -> None:
    # Deliberate deviation from upstream: the runtime feeds bbox and frame from the same
    # image, and dev mode plays arbitrary-resolution videos, so any frame size is accepted.
    estimate = estimate_target_location(
        bbox=BoundingBox(600, 320, 680, 360),
        frame=FrameSize(1280, 720),
        telemetry=telemetry(),
        intrinsics=CameraIntrinsics(
            fx=1000.0, fy=1000.0, cx=640.0, cy=360.0,
            distortion_coeffs=(), distortion_model="none",
        ),
    )

    assert estimate.valid
    assert "unexpected_frame_size" not in estimate.quality_flags


def test_bbox_outside_frame_is_invalid() -> None:
    estimate = estimate_target_location(
        bbox=BoundingBox(1900, 480, 2020, 540),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(),
        intrinsics=intrinsics(),
    )

    assert not estimate.valid
    assert "bbox_outside_frame" in estimate.quality_flags
    assert estimate.target_lat_deg is None


def test_invalid_altitude_returns_invalid_estimate() -> None:
    estimate = estimate_target_location(
        bbox=BoundingBox(900, 480, 1020, 540),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(altitude=0.0),
        intrinsics=intrinsics(),
    )

    assert not estimate.valid
    assert "invalid_agl_altitude" in estimate.quality_flags
    assert estimate.target_lat_deg is None


def test_edge_target_adds_quality_flag() -> None:
    estimate = estimate_target_location(
        bbox=BoundingBox(0, 100, 100, 200),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(),
        intrinsics=intrinsics(),
    )

    assert estimate.valid
    assert "edge_target" in estimate.quality_flags


def test_oblique_pitch_increases_error_radius() -> None:
    nadir = estimate_target_location(
        bbox=BoundingBox(900, 480, 1020, 540),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(),
        intrinsics=intrinsics(),
        gimbal=gimbal(pitch=-90.0),
    )
    oblique = estimate_target_location(
        bbox=BoundingBox(900, 480, 1020, 540),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(),
        intrinsics=intrinsics(),
        gimbal=gimbal(pitch=-10.0),
    )

    assert nadir.valid
    assert oblique.valid
    assert (oblique.distance_m or 0.0) > (nadir.distance_m or 0.0)
    assert (oblique.error_radius_m or 0.0) > 10.0 * (nadir.error_radius_m or 0.0)


def test_body_to_enu_heading_zero_and_east() -> None:
    assert body_to_enu(x_right_m=5.0, y_forward_m=10.0, heading_deg=0.0) == (5.0, 10.0)
    east, north = body_to_enu(x_right_m=0.0, y_forward_m=10.0, heading_deg=90.0)
    assert isclose(east, 10.0, abs_tol=1e-9)
    assert isclose(north, 0.0, abs_tol=1e-9)

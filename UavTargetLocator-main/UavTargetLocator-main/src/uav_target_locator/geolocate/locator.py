from __future__ import annotations

from math import atan2, cos, degrees, hypot, radians, sin, sqrt, tan

from .models import (
    BoundingBox,
    CameraIntrinsics,
    DroneTelemetry,
    FrameSize,
    GimbalOrientation,
    LocatorConfig,
    LocationEstimate,
)

EARTH_RADIUS_M = 6_378_137.0


def estimate_target_location(
    bbox: BoundingBox,
    frame: FrameSize,
    telemetry: DroneTelemetry,
    intrinsics: CameraIntrinsics,
    gimbal: GimbalOrientation | None = None,
    config: LocatorConfig | None = None,
) -> LocationEstimate:
    """Estimate target GPS from a YOLO bbox and one drone telemetry sample."""

    cfg = config or LocatorConfig()
    gimbal_orientation = gimbal or GimbalOrientation()
    flags: list[str] = []
    flags.extend(frame.validate())
    flags.extend(bbox.validate(frame))
    flags.extend(telemetry.validate())
    flags.extend(intrinsics.validate())
    flags.extend(gimbal_orientation.validate())

    if flags and _has_fatal_flags(flags):
        return _invalid(flags)

    if not cfg.min_operating_altitude_m <= telemetry.agl_altitude_m <= cfg.max_operating_altitude_m:
        flags.append("altitude_out_of_range")

    u_px, v_px = bbox.bottom_center()
    if _is_near_edge(u_px, v_px, frame, cfg.edge_margin_ratio):
        flags.append("edge_target")

    x_norm, y_norm = undistort_pixel_to_normalized_point(u_px, v_px, intrinsics)
    ray_body = camera_ray_to_body(
        x_norm=x_norm,
        y_norm=y_norm,
        gimbal=gimbal_orientation,
        camera_to_body_yaw_offset_deg=cfg.camera_to_body_yaw_offset_deg,
    )
    ray_enu = body_vector_to_enu(
        x_right=ray_body[0],
        y_forward=ray_body[1],
        z_up=ray_body[2],
        heading_deg=telemetry.heading_deg,
    )

    ray_up = ray_enu[2]
    if abs(ray_up) < cfg.min_ground_ray_down_component:
        flags.append("ray_parallel_to_ground")
        return _invalid(flags)
    if ray_up >= 0.0:
        flags.append("ray_points_above_horizon")
        return _invalid(flags)

    scale = -telemetry.agl_altitude_m / ray_up
    east_m = scale * ray_enu[0]
    north_m = scale * ray_enu[1]
    x_right_m = scale * ray_body[0]
    y_forward_m = scale * ray_body[1]

    target_lat, target_lon = add_enu_to_gps(
        lat_deg=telemetry.lat_deg,
        lon_deg=telemetry.lon_deg,
        east_m=east_m,
        north_m=north_m,
    )

    distance_m = hypot(x_right_m, y_forward_m)
    bearing_deg = compass_bearing_deg(east_m=east_m, north_m=north_m)
    relative_direction = classify_relative_direction(
        x_right_m=x_right_m,
        y_forward_m=y_forward_m,
        center_deadband_m=cfg.center_deadband_m,
    )
    error_radius_m = estimate_error_radius_m(
        altitude_m=telemetry.agl_altitude_m,
        distance_m=distance_m,
        ray_down_component=-ray_up,
        edge_target="edge_target" in flags,
        config=cfg,
    )

    return LocationEstimate(
        valid=True,
        target_lat_deg=target_lat,
        target_lon_deg=target_lon,
        x_right_m=x_right_m,
        y_forward_m=y_forward_m,
        east_m=east_m,
        north_m=north_m,
        distance_m=distance_m,
        bearing_deg=bearing_deg,
        relative_direction=relative_direction,
        error_radius_m=error_radius_m,
        quality_flags=tuple(flags),
    )


def undistort_pixel_to_normalized_point(
    u_px: float,
    v_px: float,
    intrinsics: CameraIntrinsics,
    iterations: int = 5,
) -> tuple[float, float]:
    x_distorted = (u_px - intrinsics.cx) / intrinsics.fx
    y_distorted = (v_px - intrinsics.cy) / intrinsics.fy

    if intrinsics.distortion_model == "none" or not intrinsics.distortion_coeffs:
        return (x_distorted, y_distorted)
    if intrinsics.distortion_model != "opencv":
        raise ValueError(f"unsupported distortion model: {intrinsics.distortion_model}")

    coeffs = list(intrinsics.distortion_coeffs) + [0.0] * 12
    k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4 = coeffs[:12]
    x = x_distorted
    y = y_distorted

    for _ in range(iterations):
        r2 = x * x + y * y
        r4 = r2 * r2
        r6 = r4 * r2
        radial_num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
        radial_den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
        if radial_num == 0.0:
            break
        inverse_radial = radial_den / radial_num
        delta_x = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x) + s1 * r2 + s2 * r4
        delta_y = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y + s3 * r2 + s4 * r4
        x = (x_distorted - delta_x) * inverse_radial
        y = (y_distorted - delta_y) * inverse_radial

    return (x, y)


def camera_ray_to_body(
    x_norm: float,
    y_norm: float,
    gimbal: GimbalOrientation,
    camera_to_body_yaw_offset_deg: float = 0.0,
) -> tuple[float, float, float]:
    """Convert an image ray into body coordinates.

    Camera coordinates are x=image right, y=image down, z=optical axis.
    Body coordinates are x=right, y=forward, z=up.
    """

    yaw_rad = radians(gimbal.yaw_deg + camera_to_body_yaw_offset_deg)
    pitch_rad = radians(gimbal.pitch_deg)
    roll_rad = radians(gimbal.roll_deg)

    optical_axis = (
        sin(yaw_rad) * cos(pitch_rad),
        cos(yaw_rad) * cos(pitch_rad),
        sin(pitch_rad),
    )
    image_right_axis = (
        cos(yaw_rad),
        -sin(yaw_rad),
        0.0,
    )
    image_down_axis = cross_product(optical_axis, image_right_axis)

    if roll_rad:
        c = cos(roll_rad)
        s = sin(roll_rad)
        image_right_axis, image_down_axis = (
            add_vectors(scale_vector(image_right_axis, c), scale_vector(image_down_axis, s)),
            add_vectors(scale_vector(image_right_axis, -s), scale_vector(image_down_axis, c)),
        )

    ray = add_vectors(
        add_vectors(scale_vector(image_right_axis, x_norm), scale_vector(image_down_axis, y_norm)),
        optical_axis,
    )
    return normalize_vector(ray)


def body_vector_to_enu(
    x_right: float,
    y_forward: float,
    z_up: float,
    heading_deg: float,
) -> tuple[float, float, float]:
    east, north = body_to_enu(
        x_right_m=x_right,
        y_forward_m=y_forward,
        heading_deg=heading_deg,
    )
    return (east, north, z_up)


def body_to_enu(
    x_right_m: float,
    y_forward_m: float,
    heading_deg: float,
) -> tuple[float, float]:
    heading_rad = radians(heading_deg)
    east_m = x_right_m * cos(heading_rad) + y_forward_m * sin(heading_rad)
    north_m = y_forward_m * cos(heading_rad) - x_right_m * sin(heading_rad)
    return (east_m, north_m)


def add_enu_to_gps(
    lat_deg: float,
    lon_deg: float,
    east_m: float,
    north_m: float,
) -> tuple[float, float]:
    lat_rad = radians(lat_deg)
    target_lat = lat_deg + degrees(north_m / EARTH_RADIUS_M)
    cos_lat = cos(lat_rad)
    if abs(cos_lat) < 1e-12:
        raise ValueError("longitude is undefined near the poles")
    target_lon = lon_deg + degrees(east_m / (EARTH_RADIUS_M * cos_lat))
    return (target_lat, target_lon)


def compass_bearing_deg(east_m: float, north_m: float) -> float:
    bearing = degrees(atan2(east_m, north_m))
    return bearing % 360.0


def classify_relative_direction(
    x_right_m: float,
    y_forward_m: float,
    center_deadband_m: float,
) -> str:
    if hypot(x_right_m, y_forward_m) <= center_deadband_m:
        return "center"
    if abs(y_forward_m) >= abs(x_right_m):
        return "front" if y_forward_m >= 0.0 else "back"
    return "right" if x_right_m >= 0.0 else "left"


def estimate_error_radius_m(
    altitude_m: float,
    distance_m: float,
    ray_down_component: float,
    edge_target: bool,
    config: LocatorConfig,
) -> float:
    vertical_geometry_gain = 1.0 / max(
        ray_down_component * ray_down_component,
        config.min_ground_ray_down_component,
    )
    level_error_m = altitude_m * tan(radians(config.assumed_level_error_deg)) * vertical_geometry_gain
    heading_error_m = distance_m * tan(radians(config.heading_error_deg))
    gimbal_pitch_error_m = altitude_m * tan(radians(config.gimbal_pitch_error_deg)) * vertical_geometry_gain
    gimbal_yaw_error_m = distance_m * tan(radians(config.gimbal_yaw_error_deg))
    altitude_error_m = altitude_m * config.altitude_error_ratio
    error_m = sqrt(
        config.base_error_m * config.base_error_m
        + level_error_m * level_error_m
        + heading_error_m * heading_error_m
        + gimbal_pitch_error_m * gimbal_pitch_error_m
        + gimbal_yaw_error_m * gimbal_yaw_error_m
        + altitude_error_m * altitude_error_m
    )
    if edge_target:
        error_m *= 1.5
    return error_m


def cross_product(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def add_vectors(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def scale_vector(
    vector: tuple[float, float, float],
    scale: float,
) -> tuple[float, float, float]:
    return (vector[0] * scale, vector[1] * scale, vector[2] * scale)


def normalize_vector(vector: tuple[float, float, float]) -> tuple[float, float, float]:
    norm = sqrt(vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2])
    if norm == 0.0:
        raise ValueError("cannot normalize zero-length vector")
    return (vector[0] / norm, vector[1] / norm, vector[2] / norm)


def _has_fatal_flags(flags: list[str]) -> bool:
    fatal_prefixes = (
        "invalid_",
        "unsupported_",
    )
    fatal_flags = {
        "bbox_outside_frame",
    }
    return any(flag.startswith(fatal_prefixes) or flag in fatal_flags for flag in flags)


def _invalid(flags: list[str]) -> LocationEstimate:
    return LocationEstimate(
        valid=False,
        target_lat_deg=None,
        target_lon_deg=None,
        x_right_m=None,
        y_forward_m=None,
        east_m=None,
        north_m=None,
        distance_m=None,
        bearing_deg=None,
        relative_direction=None,
        error_radius_m=None,
        quality_flags=tuple(flags),
    )


def _is_near_edge(
    u_px: float,
    v_px: float,
    frame: FrameSize,
    edge_margin_ratio: float,
) -> bool:
    margin_x = frame.width * edge_margin_ratio
    margin_y = frame.height * edge_margin_ratio
    return (
        u_px <= margin_x
        or u_px >= frame.width - margin_x
        or v_px <= margin_y
        or v_px >= frame.height - margin_y
    )

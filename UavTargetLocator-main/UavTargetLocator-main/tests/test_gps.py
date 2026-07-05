"""Unit tests for the GPS integration: intrinsics derivation, the static telemetry
provider, and the locate() glue. No network/model needed."""

from math import isclose

from uav_target_locator.detector import Detection
from uav_target_locator.intrinsics import intrinsics_from_fov
from uav_target_locator.locate import locate
from uav_target_locator.telemetry import StaticTelemetryProvider


def test_intrinsics_from_fov_centre_and_focal():
    intr = intrinsics_from_fov(1920, 1080, 82.1)
    assert intr.cx == 960.0 and intr.cy == 540.0
    # fx = (W/2)/tan(HFOV/2); ~1102 px for 82.1 deg at 1920 wide
    assert isclose(intr.fx, 1102.4, abs_tol=2.0)
    assert intr.fx == intr.fy


def test_static_provider_returns_fixed_telemetry():
    p = StaticTelemetryProvider(25.0, 121.0, 90.0, 0.0).start()
    t = p.get()
    assert t is not None
    assert t.lat_deg == 25.0 and t.agl_altitude_m == 90.0


def test_locate_none_without_telemetry():
    det = Detection(900, 460, 1020, 540, 0.9, 0, "car")
    assert locate(det, 1920, 1080, None, None) is None


def test_locate_centre_target_is_near_drone():
    # A box whose bottom-centre sits at the image centre should map to ~0 offset
    # (target directly below the drone), so distance is small.
    intr = intrinsics_from_fov(1920, 1080, 82.1)
    tel = StaticTelemetryProvider(25.0, 121.0, 90.0, 0.0).get()
    det = Detection(940, 520, 980, 540, 0.9, 0, "car")  # bottom-centre ~ (960, 540)
    est = locate(det, 1920, 1080, tel, intr)
    assert est is not None and est.valid
    assert est.distance_m < 2.0
    assert est.target_lat_deg is not None

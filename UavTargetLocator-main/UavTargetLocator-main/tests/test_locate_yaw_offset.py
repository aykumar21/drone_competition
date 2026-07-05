from math import isclose

from uav_target_locator.detector import Detection
from uav_target_locator.intrinsics import intrinsics_from_fov
from uav_target_locator.telemetry import StaticTelemetryProvider
from uav_target_locator.locate import locate


def test_yaw_offset_rotates_estimate():
    intr = intrinsics_from_fov(1920, 1080, 82.1)
    tel = StaticTelemetryProvider(25.0, 121.0, 90.0, 0.0).get()
    det = Detection(940, 300, 980, 320, 0.9, 0, "car")   # target forward of the drone
    base = locate(det, 1920, 1080, tel, intr, 0.0)
    rotated = locate(det, 1920, 1080, tel, intr, 90.0)
    assert base is not None and rotated is not None and base.valid and rotated.valid
    # a 90-deg camera->body yaw sends a "front" target to the "right"
    assert base.relative_direction != rotated.relative_direction
    assert not isclose(base.x_right_m or 0.0, rotated.x_right_m or 0.0, abs_tol=1.0)

from math import isclose

from uav_target_locator.detector import Detection
from uav_target_locator.geolocate import GimbalOrientation
from uav_target_locator.intrinsics import intrinsics_from_fov
from uav_target_locator.locate import locate
from uav_target_locator.telemetry import StaticTelemetryProvider


def _setup():
    intr = intrinsics_from_fov(1920, 1080, 82.1)
    tel = StaticTelemetryProvider(25.0, 121.0, 100.0, 0.0).get()
    det = Detection(940, 520, 980, 540, 0.9, 0, "car")   # bottom-centre = principal point
    return det, tel, intr


def test_default_gimbal_is_nadir():
    det, tel, intr = _setup()
    est = locate(det, 1920, 1080, tel, intr)
    assert est is not None and est.valid
    assert isclose(est.x_right_m or 0.0, 0.0, abs_tol=1e-9)
    assert isclose(est.y_forward_m or 0.0, 0.0, abs_tol=1e-9)


def test_oblique_pitch_projects_forward():
    det, tel, intr = _setup()
    est = locate(det, 1920, 1080, tel, intr,
                 gimbal=GimbalOrientation(pitch_deg=-45.0))
    assert est is not None and est.valid
    # AGL 100 m, 45 deg oblique, centred bbox -> exactly 100 m forward
    assert isclose(est.y_forward_m or 0.0, 100.0, abs_tol=0.1)
    assert isclose(est.x_right_m or 0.0, 0.0, abs_tol=1e-9)

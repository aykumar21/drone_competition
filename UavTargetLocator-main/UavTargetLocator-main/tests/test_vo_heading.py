from math import cos, radians, sin

import numpy as np
import pytest

from tools.vo_heading import PairMotion, estimate_pair_motion, solve_headings

FPS = 30.0
STRIDE = 3
K_PX_PER_M = 10.0
LAT0, LON0 = 23.5, 120.4


def synth(headings, world_motions):
    """Build (pairs, latlon_by_index) from ground truth using the same nadir projection
    convention as the vendored geolocate geometry (image up = nose, y down)."""
    lat, lon = LAT0, LON0
    latlon = {0: (lat, lon)}
    pairs = []
    h_prev = headings[0]
    for i, (h, (de, dn)) in enumerate(zip(headings, world_motions)):
        idx = (i + 1) * STRIDE
        m_right = de * cos(radians(h)) - dn * sin(radians(h))
        m_fwd = de * sin(radians(h)) + dn * cos(radians(h))
        pairs.append(PairMotion(index=idx, dtheta_deg=-(h - h_prev),
                                du_px=-K_PX_PER_M * m_right, dv_px=K_PX_PER_M * m_fwd,
                                n_inliers=100))
        lat += dn / 111320.0
        lon += de / (111320.0 * cos(radians(LAT0)))
        latlon[idx] = (lat, lon)
        h_prev = h
    return pairs, latlon


def test_constant_heading_flying_east():
    n = 60
    pairs, latlon = synth([90.0] * n, [(0.5, 0.0)] * n)   # heading 90, moving due east
    headings, stats = solve_headings(pairs, latlon, fps=FPS)
    assert stats["anchors"] > 0
    values = list(headings.values())
    assert max(abs(v - 90.0) for v in values) < 1.0


def _circ_diff(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def test_yaw_through_hover_is_carried_by_integration():
    # north leg (H=0) -> hovering 90-degree yaw -> east leg (H=90)
    legs = [0.0] * 30 + [i * 90.0 / 19 for i in range(20)] + [90.0] * 30
    motion = [(0.0, 0.5)] * 30 + [(0.0, 0.0)] * 20 + [(0.5, 0.0)] * 30
    pairs, latlon = synth(legs, motion)
    headings, stats = solve_headings(pairs, latlon, fps=FPS)
    assert stats["anchors"] > 0
    assert _circ_diff(headings[pairs[10].index], 0.0) < 3.0          # north leg
    assert _circ_diff(headings[pairs[-10].index], 90.0) < 3.0        # east leg
    mid = headings[pairs[40].index]                                  # mid-turn (hover)
    assert 30.0 < mid < 60.0


def test_no_movement_yields_no_anchors():
    n = 40
    pairs, latlon = synth([45.0] * n, [(0.0, 0.0)] * n)
    headings, stats = solve_headings(pairs, latlon, fps=FPS)
    assert stats["anchors"] == 0
    assert headings == {}


def test_estimate_pair_motion_recovers_rotation_and_translation():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(7)
    img = np.zeros((540, 960), dtype=np.uint8)
    pts = rng.integers(20, (940, 520), size=(400, 2))
    for x, y in pts:
        cv2.circle(img, (int(x), int(y)), 3, int(rng.integers(80, 255)), -1)

    angle, tx, ty = 5.0, 10.0, -6.0
    m = cv2.getRotationMatrix2D((480, 270), -angle, 1.0)   # cv2 angle is ccw-in-xy-up
    m[0, 2] += tx
    m[1, 2] += ty
    warped = cv2.warpAffine(img, m, (960, 540))

    pm = estimate_pair_motion(img, warped, index=3)
    assert pm is not None and pm.n_inliers >= 24
    assert abs(pm.dtheta_deg - angle) < 0.3
    assert abs(pm.du_px - tx) < 2.0 and abs(pm.dv_px - ty) < 2.0

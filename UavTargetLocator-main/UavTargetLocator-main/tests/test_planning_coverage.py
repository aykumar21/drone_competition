"""planning.coverage: boustrophedon lanes stay inside the region and cover it."""

import math

from planning import venue
from planning.coverage import boustrophedon_lanes, point_in_polygon
from planning.sensor import ALT_FLOOR_M, CameraModel


def _shrunk_contains(poly, p, eps=1.0):
    """point_in_polygon with a small tolerance: nudge toward centroid."""
    cx = sum(q[0] for q in poly) / len(poly)
    cy = sum(q[1] for q in poly) / len(poly)
    d = math.hypot(p[0] - cx, p[1] - cy) or 1.0
    q = (p[0] + (cx - p[0]) / d * eps, p[1] + (cy - p[1]) / d * eps)
    return point_in_polygon(q, poly)


def test_red_zone_lane_count_matches_report():
    cam = CameraModel()
    swath = cam.effective_swath_m(ALT_FLOOR_M)
    assert abs(swath - 81.0) < 0.5  # report section 2
    lanes = boustrophedon_lanes(venue.red_zone_local(), swath, venue.sweep_axis_deg())
    assert 7 <= len(lanes) <= 9  # report worked example: 8 lanes

    total_len = sum(l.length for l in lanes)
    assert total_len > 4_000  # a real sweep, not degenerate slivers


def test_lane_endpoints_inside_region():
    red = venue.red_zone_local()
    lanes = boustrophedon_lanes(red, 81.0, venue.sweep_axis_deg())
    for lane in lanes:
        assert _shrunk_contains(red, lane.a, eps=2.0)
        assert _shrunk_contains(red, lane.b, eps=2.0)


def test_point_in_polygon_basics():
    square = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    assert point_in_polygon((5.0, 5.0), square)
    assert not point_in_polygon((15.0, 5.0), square)

"""2026 Presidential Cup venue facts, straight from the rulebook.

Single responsibility: hold the official coordinates (and our satellite-
imagery-derived target hypotheses) and derive the local-frame polygons the
planner consumes. Every WGS84 constant here is copied verbatim from the
rulebook; derived geometry is computed, never hand-typed.
"""

from __future__ import annotations

import math

from .geodesy import SAMPLE_WGS84, LocalFrame

# --- rulebook page 4: takeoff/landing zone corners (WGS84 lat, lon) ---
LAUNCH_CORNERS_WGS84: list[tuple[float, float]] = [
    (23.451915, 120.286446),
    (23.452011, 120.285761),
    (23.449746, 120.285365),
    (23.449646, 120.286061),
]

# --- rulebook page 10: preliminary flight area, re-ordered counter-clockwise
# (subscripts in docs/report/path-planning-*.tex: V2 V6 V4 V3 V5 V1) ---
FLIGHT_AREA_WGS84: list[tuple[float, float]] = [
    (23.45174, 120.27314),  # V2
    (23.45044, 120.28062),  # V6
    (23.44928, 120.28824),  # V4
    (23.45424, 120.29020),  # V3
    (23.45564, 120.28169),  # V5
    (23.45695, 120.27399),  # V1
]

# Rulebook page 11: the target zone (red) is the WEST side of the flight
# area. Its exact extent is not published; we assume roughly the western
# half, i.e. everything west of this local-frame easting (metres from the
# rulebook reference point). Correct on site.
RED_ZONE_EAST_X = -500.0

# --- our target hypotheses, picked on Esri World Imagery (z=18, 0.55 m/px):
# cars must be DRIVEN in, so the likely spots are the drivable surfaces
# inside the red zone, not the middle of crops. Each entry: (lat, lon, why).
# Priors get a Gaussian bump at each spot; the southern canal levee road was
# rejected because it sits on the zone boundary itself. ---
LIKELY_TARGETS_WGS84: list[tuple[float, float, str]] = [
    (23.452982, 120.275945, "open pad west of the farm-shed cluster, mid red zone"),
    (23.454708, 120.278285, "roadside of the straight E-W farm road crossing the zone"),
    (23.456226, 120.274557, "paved yard by the NW warehouse, off the northern road"),
]

FRAME = LocalFrame(*SAMPLE_WGS84)


def flight_area_local() -> list[tuple[float, float]]:
    return [FRAME.to_local(lat, lon) for lat, lon in FLIGHT_AREA_WGS84]


def launch_zone_local() -> list[tuple[float, float]]:
    return [FRAME.to_local(lat, lon) for lat, lon in LAUNCH_CORNERS_WGS84]


def launch_center_local() -> tuple[float, float]:
    pts = launch_zone_local()
    return (
        sum(p[0] for p in pts) / len(pts),
        sum(p[1] for p in pts) / len(pts),
    )


def likely_targets_local() -> list[tuple[float, float]]:
    return [FRAME.to_local(lat, lon) for lat, lon, _ in LIKELY_TARGETS_WGS84]


def sweep_axis_deg() -> float:
    """Lane orientation: parallel to the polygon's south edge (V2 -> V6)."""
    (x1, y1), (x2, y2), *_ = flight_area_local()
    return math.degrees(math.atan2(y2 - y1, x2 - x1))


def clip_halfplane_west(
    poly: list[tuple[float, float]], east_x: float
) -> list[tuple[float, float]]:
    """Sutherland-Hodgman clip of a polygon to the half-plane x <= east_x."""
    out: list[tuple[float, float]] = []
    n = len(poly)
    for i in range(n):
        cur, nxt = poly[i], poly[(i + 1) % n]
        cur_in, nxt_in = cur[0] <= east_x, nxt[0] <= east_x
        if cur_in:
            out.append(cur)
        if cur_in != nxt_in:
            t = (east_x - cur[0]) / (nxt[0] - cur[0])
            out.append((east_x, cur[1] + t * (nxt[1] - cur[1])))
    return out


def red_zone_local() -> list[tuple[float, float]]:
    return clip_halfplane_west(flight_area_local(), RED_ZONE_EAST_X)

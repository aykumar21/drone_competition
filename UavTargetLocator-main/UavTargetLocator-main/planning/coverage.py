"""Boustrophedon coverage lanes for a convex polygon.

Single responsibility: geometry only — cut a convex region into parallel
sweep lanes at a given spacing and orientation. Priorities, ordering and
timing belong to planner.py. Deterministic: no clock, no I/O.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

Point = tuple[float, float]


@dataclass(frozen=True)
class Lane:
    """One sweep lane: a segment in local metres (unordered endpoints)."""

    a: Point
    b: Point

    @property
    def length(self) -> float:
        return math.hypot(self.b[0] - self.a[0], self.b[1] - self.a[1])


def _rotate(p: Point, ang_rad: float) -> Point:
    c, s = math.cos(ang_rad), math.sin(ang_rad)
    return (c * p[0] - s * p[1], s * p[0] + c * p[1])


def point_in_polygon(p: Point, poly: list[Point]) -> bool:
    """Ray-casting point-in-polygon test (boundary counts as inside-ish;
    fine for prior-density evaluation)."""
    x, y = p
    inside = False
    n = len(poly)
    for i in range(n):
        (ax, ay), (bx, by) = poly[i], poly[(i + 1) % n]
        if (ay > y) != (by > y):
            x_cross = ax + (y - ay) / (by - ay) * (bx - ax)
            if x < x_cross:
                inside = not inside
    return inside


def boustrophedon_lanes(
    poly: list[Point], spacing_m: float, axis_deg: float
) -> list[Lane]:
    """Cut a convex polygon into lanes parallel to axis_deg, spacing_m apart.

    Lanes are centred in the covered band (first lane spacing/2 above the
    lower hull) and returned bottom-to-top in the rotated frame, endpoints
    left-to-right. Convex input assumed: each scanline crosses the boundary
    exactly twice.
    """
    ang = math.radians(axis_deg)
    rot = [_rotate(p, -ang) for p in poly]
    ys = [p[1] for p in rot]
    y0, y1 = min(ys), max(ys)

    lanes: list[Lane] = []
    y = y0 + spacing_m / 2.0
    n = len(rot)
    while y < y1:
        xs: list[float] = []
        for i in range(n):
            (ax, ay), (bx, by) = rot[i], rot[(i + 1) % n]
            if (ay <= y < by) or (by <= y < ay):
                t = (y - ay) / (by - ay)
                xs.append(ax + t * (bx - ax))
        if len(xs) >= 2:
            left, right = min(xs), max(xs)
            if right - left > 1.0:
                lanes.append(
                    Lane(_rotate((left, y), ang), _rotate((right, y), ang))
                )
        y += spacing_m
    return lanes

"""Pure marker-on-car confirmation. Single responsibility: given this frame's
detections, pair each red-X ``marker`` with the ``car`` it sits on, using
*containment* (how much of the marker falls inside the car box) rather than IoU
-- a small marker inside a big car has containment ~1.0 but a tiny IoU.

No state, no I/O: fully unit-testable with synthetic Detection lists."""

from __future__ import annotations

from dataclasses import dataclass

from .detector import Detection


@dataclass(frozen=True)
class ConfirmedTarget:
    car: Detection
    marker: Detection
    containment: float      # intersection(marker, car) / area(marker), in [0, 1]


def _rect_area(x1: float, y1: float, x2: float, y2: float) -> float:
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def containment(marker: Detection, car: Detection) -> float:
    """Fraction of the marker box area that lies inside the car box."""
    inter = _rect_area(
        max(marker.x1, car.x1), max(marker.y1, car.y1),
        min(marker.x2, car.x2), min(marker.y2, car.y2),
    )
    marker_area = _rect_area(marker.x1, marker.y1, marker.x2, marker.y2)
    return inter / marker_area if marker_area > 0 else 0.0


def confirm_targets(
    dets: list[Detection],
    *,
    min_marker_conf: float = 0.30,
    min_car_conf: float = 0.25,
    min_containment: float = 0.80,
) -> list[ConfirmedTarget]:
    """Pair each qualifying marker with the car of highest containment. A car maps
    to at most one marker (highest containment wins on ties). Cars without a marker
    and markers overlapping no car are not targets."""
    markers = [d for d in dets if d.name == "marker" and d.conf >= min_marker_conf]
    cars = [d for d in dets if d.name == "car" and d.conf >= min_car_conf]

    best_by_car: dict[int, tuple[float, Detection, Detection]] = {}
    for m in markers:
        best_car: Detection | None = None
        best_c = min_containment
        for c in cars:
            v = containment(m, c)
            if v >= best_c:
                best_c = v
                best_car = c
        if best_car is not None:
            key = id(best_car)
            if key not in best_by_car or best_c > best_by_car[key][0]:
                best_by_car[key] = (best_c, m, best_car)

    return [
        ConfirmedTarget(car=car, marker=marker, containment=c)
        for c, marker, car in best_by_car.values()
    ]

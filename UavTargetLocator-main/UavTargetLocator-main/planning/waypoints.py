"""QGC WPL 110 waypoint export for Mission Planner.

Single responsibility: serialise a planned path (WGS84) into the plain-text
waypoint format Mission Planner and ArduPilot auto missions consume.
"""

from __future__ import annotations

from pathlib import Path

_NAV_WAYPOINT = 16
_NAV_RTL = 20
_NAV_TAKEOFF = 22
_DO_CHANGE_SPEED = 178
_FRAME_GLOBAL = 0
_FRAME_REL_ALT = 3


def export_qgc_wpl(
    path_wgs84: list[tuple[float, float]],
    home_wgs84: tuple[float, float],
    alt_m: float,
    speed_ms: float,
    out_path: str | Path,
) -> Path:
    """Write the sweep as: home, takeoff, speed, waypoints..., RTL."""
    out = Path(out_path)
    rows: list[tuple[int, int, int, float, float, float, float, float, float, float]] = []

    def add(frame: int, cmd: int, p1: float, p2: float, p3: float, p4: float,
            lat: float, lon: float, alt: float) -> None:
        rows.append((frame, cmd, p1, p2, p3, p4, lat, lon, alt))

    add(_FRAME_GLOBAL, _NAV_WAYPOINT, 0, 0, 0, 0, home_wgs84[0], home_wgs84[1], 0.0)
    add(_FRAME_REL_ALT, _NAV_TAKEOFF, 0, 0, 0, 0, home_wgs84[0], home_wgs84[1], alt_m)
    add(_FRAME_REL_ALT, _DO_CHANGE_SPEED, 1, speed_ms, -1, 0, 0.0, 0.0, 0.0)
    for lat, lon in path_wgs84:
        add(_FRAME_REL_ALT, _NAV_WAYPOINT, 0, 0, 0, 0, lat, lon, alt_m)
    add(_FRAME_REL_ALT, _NAV_RTL, 0, 0, 0, 0, 0.0, 0.0, 0.0)

    lines = ["QGC WPL 110"]
    for seq, (frame, cmd, p1, p2, p3, p4, lat, lon, alt) in enumerate(rows):
        current = 1 if seq == 0 else 0
        lines.append(
            f"{seq}\t{current}\t{frame}\t{cmd}\t{p1:.6f}\t{p2:.6f}\t{p3:.6f}"
            f"\t{p4:.6f}\t{lat:.7f}\t{lon:.7f}\t{alt:.2f}\t1"
        )
    out.write_text("\n".join(lines) + "\n", encoding="ascii")
    return out

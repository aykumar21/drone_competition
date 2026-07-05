"""Camera FOV measured from real DJI flights (video + SRT) -> coverage m².

Single responsibility: turn a DJI SRT log into (a) a CameraModel whose HFOV
comes from the logged 35 mm-equivalent focal length instead of a nominal
spec sheet, and (b) an altitude-banded report of how many square metres the
camera actually sees at the altitudes flown (>= a floor, default the 200 ft
regulatory minimum) — the numbers the PRIORITY-SWEEP planner needs when the
targets could be anywhere and the whole zone must be swept.

CLI:
    PYTHONPATH=. python -m planning.fov flight.SRT [more.SRT ...] \
        [--min-alt 60] [--capture 3840x2160] [--fps 30]
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass

from tools.srt_locate import SrtFrame

from .geodesy import LocalFrame
from .sensor import CAR_LENGTH_M, MARKER_SIZE_M, CameraModel

_FULL_FRAME_WIDTH_MM = 36.0  # 35 mm-equivalent convention: full-frame width


def hfov_deg_from_equiv_focal(focal_mm_equiv: float, dzoom_ratio: float = 1.0) -> float:
    """Horizontal FOV from a 35 mm-equivalent focal length.

    Uses the full-frame *width* (36 mm) convention, which is the angle that
    matters for a 16:9 video swath. Cross-check: 24 mm -> 73.7 deg, within
    1 deg of the HFOV implied by DJI's published 82.1 deg diagonal FOV for
    its 24 mm cameras. Digital zoom narrows the FOV by scaling the focal
    length.
    """
    f_eff = focal_mm_equiv * max(dzoom_ratio, 1e-9)
    return math.degrees(2.0 * math.atan(_FULL_FRAME_WIDTH_MM / (2.0 * f_eff)))


def camera_from_srt(
    frames: list[SrtFrame],
    capture_width_px: int = 3840,
    capture_height_px: int = 2160,
    detector_input_px: int = 1280,
) -> CameraModel:
    """CameraModel with HFOV derived from the median logged focal length."""
    focals = [
        f.focal_len_mm_equiv * f.dzoom_ratio
        for f in frames
        if f.focal_len_mm_equiv is not None
    ]
    if not focals:
        raise ValueError("SRT carries no focal_len fields; cannot derive HFOV")
    return CameraModel(
        hfov_deg=hfov_deg_from_equiv_focal(statistics.median(focals)),
        capture_width_px=capture_width_px,
        capture_height_px=capture_height_px,
        detector_input_px=detector_input_px,
    )


@dataclass(frozen=True)
class CoverageBand:
    """Ground coverage of one altitude band actually flown."""

    alt_lo_m: float
    alt_hi_m: float
    n_frames: int
    seconds: float
    alt_median_m: float
    footprint_w_m: float          # cross-track swath
    footprint_l_m: float          # along-track
    area_m2: float                # instantaneous footprint W x L
    swath_eff_m: float            # central 70% -> lane spacing
    coverage_rate_m2_s: float     # swath_eff x speed: sustained sweep rate
    marker_px: float              # 0.8 m sign in the 1280 px detector input
    car_px: float


def coverage_report(
    frames: list[SrtFrame],
    camera: CameraModel,
    *,
    min_alt_m: float = 60.0,
    band_m: float = 10.0,
    fps: float = 30.0,
    speed_ms: float = 10.0,
) -> list[CoverageBand]:
    """Bin the >= min_alt_m portion of a flight into altitude bands."""
    hi = [f for f in frames if f.rel_alt_m >= min_alt_m]
    bands: list[CoverageBand] = []
    if not hi:
        return bands
    lo_edge = min_alt_m
    top = max(f.rel_alt_m for f in hi)
    while lo_edge <= top:
        hi_edge = lo_edge + band_m
        grp = [f for f in hi if lo_edge <= f.rel_alt_m < hi_edge]
        if grp:
            alt = statistics.median(f.rel_alt_m for f in grp)
            w = camera.footprint_width_m(alt)
            l = camera.footprint_length_m(alt)
            eff = camera.effective_swath_m(alt)
            bands.append(
                CoverageBand(
                    alt_lo_m=lo_edge,
                    alt_hi_m=hi_edge,
                    n_frames=len(grp),
                    seconds=len(grp) / fps,
                    alt_median_m=alt,
                    footprint_w_m=w,
                    footprint_l_m=l,
                    area_m2=w * l,
                    swath_eff_m=eff,
                    coverage_rate_m2_s=eff * speed_ms,
                    marker_px=camera.object_px(alt, MARKER_SIZE_M),
                    car_px=camera.object_px(alt, CAR_LENGTH_M),
                )
            )
        lo_edge = hi_edge
    return bands


def median_ground_speed_ms(
    frames: list[SrtFrame], *, min_alt_m: float = 60.0, fps: float = 30.0
) -> float | None:
    """Median GPS ground speed over the >= min_alt_m frames (1 s stride —
    the 1e-6 deg lat/lon quantisation is too coarse frame-to-frame)."""
    hi = [f for f in frames if f.rel_alt_m >= min_alt_m]
    if len(hi) < 2 * int(fps):
        return None
    anchor = LocalFrame(hi[0].lat_deg, hi[0].lon_deg)
    stride = max(1, int(fps))
    speeds = []
    for a, b in zip(hi, hi[stride:]):
        dt = (b.index - a.index) / fps
        if dt <= 0:
            continue
        xa, ya = anchor.to_local(a.lat_deg, a.lon_deg)
        xb, yb = anchor.to_local(b.lat_deg, b.lon_deg)
        speeds.append(math.hypot(xb - xa, yb - ya) / dt)
    return statistics.median(speeds) if speeds else None


def main() -> None:
    import argparse

    from tools.srt_locate import load_srt

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("srt", nargs="+")
    ap.add_argument("--min-alt", type=float, default=60.0)
    ap.add_argument("--band", type=float, default=10.0)
    ap.add_argument("--capture", default="3840x2160")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--speed", type=float, default=10.0, help="planning cruise m/s")
    args = ap.parse_args()
    cap_w, cap_h = (int(v) for v in args.capture.lower().split("x"))

    for path in args.srt:
        frames = load_srt(path)
        cam = camera_from_srt(frames, cap_w, cap_h)
        spd = median_ground_speed_ms(frames, min_alt_m=args.min_alt, fps=args.fps)
        print(f"\n== {path}")
        print(f"   frames {len(frames)}, HFOV {cam.hfov_deg:.1f} deg "
              f"(from SRT focal_len), capture {cap_w}x{cap_h}, "
              f"detector {cam.detector_input_px}")
        print(f"   marker>=8px altitude ceiling: "
              f"{cam.alt_ceiling_m(MARKER_SIZE_M, 8.0):.1f} m")
        if spd is not None:
            print(f"   observed median ground speed >= {args.min_alt:.0f} m: "
                  f"{spd:.1f} m/s")
        rows = coverage_report(
            frames, cam, min_alt_m=args.min_alt, band_m=args.band,
            fps=args.fps, speed_ms=args.speed,
        )
        if not rows:
            print(f"   no frames at rel_alt >= {args.min_alt} m")
            continue
        print(f"   {'band m':>10} {'sec':>6} {'alt':>6} {'WxL m':>13} "
              f"{'area m2':>8} {'eff swath':>9} {'m2/s':>6} {'marker px':>9} {'car px':>7}")
        for b in rows:
            print(
                f"   {b.alt_lo_m:4.0f}-{b.alt_hi_m:4.0f} {b.seconds:6.1f} "
                f"{b.alt_median_m:6.1f} {b.footprint_w_m:6.1f}x{b.footprint_l_m:6.1f} "
                f"{b.area_m2:8.0f} {b.swath_eff_m:9.1f} {b.coverage_rate_m2_s:6.0f} "
                f"{b.marker_px:9.1f} {b.car_px:7.1f}"
            )


if __name__ == "__main__":
    main()

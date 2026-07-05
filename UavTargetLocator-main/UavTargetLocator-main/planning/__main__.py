"""CLI: build the preliminary-round PRIORITY-SWEEP plan and its artifacts.

    PYTHONPATH=. python -m planning --out-dir docs/report/figures

Emits: a Mission Planner waypoint file, a mission-simulation GIF over Esri
satellite imagery (red-X target hypotheses included) and a static overview
PNG. Network is only needed the first time (tiles are cached).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from . import venue
from .coverage import boustrophedon_lanes, point_in_polygon
from .geodesy import wgs84_to_twd97
from .planner import PlanConfig, PrioritySweepPlanner
from .sensor import ALT_CEIL_M, ALT_FLOOR_M, MARKER_SIZE_M, CameraModel
from .waypoints import export_qgc_wpl

PRIOR_BUMP_AMPL = 4.0
PRIOR_BUMP_SIGMA_M = 60.0


def build_prior_density(red_poly, hint_points):
    """Uniform base over the red zone + Gaussian bumps at drivable spots.

    The bumps encode the same drivability evidence (farm tracks, open pads
    picked on satellite imagery) that produced the target hypotheses, so in
    the demo the priors and the simulated targets agree by construction.
    """

    def density(x: float, y: float) -> float:
        if not point_in_polygon((x, y), red_poly):
            return 0.0
        d = 1.0
        for hx, hy in hint_points:
            d += PRIOR_BUMP_AMPL * math.exp(
                -((x - hx) ** 2 + (y - hy) ** 2) / (2.0 * PRIOR_BUMP_SIGMA_M**2)
            )
        return d

    return density


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="docs/report/figures")
    ap.add_argument("--cache-dir", default="~/.cache/uav-target-locator/tiles")
    ap.add_argument("--zoom", type=int, default=17)
    ap.add_argument("--frames", type=int, default=160)
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--no-gif", action="store_true", help="skip basemap + GIF")
    ap.add_argument("--srt", help="DJI SRT log: derive HFOV from the logged "
                                  "focal length instead of the GoPro nominal")
    ap.add_argument("--capture", default="3840x2160",
                    help="capture WxH used with --srt")
    ap.add_argument("--alt", type=float, default=ALT_FLOOR_M,
                    help=f"sweep altitude AGL m [{ALT_FLOOR_M}, {ALT_CEIL_M}]")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not ALT_FLOOR_M <= args.alt <= ALT_CEIL_M:
        ap.error(f"--alt must stay in the regulatory band "
                 f"[{ALT_FLOOR_M}, {ALT_CEIL_M}] m")
    if args.srt:
        from tools.srt_locate import load_srt

        from .fov import camera_from_srt

        cap_w, cap_h = (int(v) for v in args.capture.lower().split("x"))
        cam = camera_from_srt(load_srt(args.srt), cap_w, cap_h)
        print(f"camera: HFOV {cam.hfov_deg:.1f} deg from {args.srt} "
              f"(capture {cap_w}x{cap_h})")
    else:
        cam = CameraModel()
        print(f"camera: GoPro Linear nominal HFOV {cam.hfov_deg:.1f} deg")
    ceiling = cam.alt_ceiling_m(MARKER_SIZE_M, 8.0)
    if args.alt > ceiling:
        print(f"WARNING: alt {args.alt:.0f} m exceeds the marker>=8px "
              f"ceiling {ceiling:.1f} m — the 80 cm sign may not be detectable")
    swath = cam.effective_swath_m(args.alt)
    cfg = PlanConfig(alt_m=args.alt, swath_m=swath)

    red = venue.red_zone_local()
    targets = venue.likely_targets_local()
    lanes = boustrophedon_lanes(red, swath, venue.sweep_axis_deg())
    planner = PrioritySweepPlanner(
        lanes, build_prior_density(red, targets), venue.launch_center_local(), cfg
    )
    sim = planner.simulate(targets)

    print(f"lanes: {len(lanes)}  (spacing {swath:.1f} m, alt {cfg.alt_m:.0f} m)")
    print(f"planned lanes in budget: {len(planner.order(planner.home))}")
    print(f"mission time: {sim.mission_time_s / 60.0:.2f} min "
          f"(budget {cfg.budget_s / 60.0:.0f} min)")
    if sim.found is not None:
        lat, lon = venue.FRAME.to_wgs84(*sim.found)
        e, n = wgs84_to_twd97(lat, lon)
        print(f"target locked at WGS84 ({lat:.6f}, {lon:.6f}) "
              f"= TWD97 ({e:.1f}, {n:.1f})")
    else:
        print("no target found before abort — returned home (guard OK)")

    wp_path = out_dir / "prelim-sweep.waypoints"
    path_wgs84 = [venue.FRAME.to_wgs84(x, y) for x, y in sim.planned_path]
    home_lat, home_lon = venue.FRAME.to_wgs84(*planner.home)
    export_qgc_wpl(path_wgs84, (home_lat, home_lon), cfg.alt_m, cfg.speed_ms, wp_path)
    print(f"waypoints: {wp_path}")

    if args.no_gif:
        return

    from .animate import render_mission_gif  # imports matplotlib (slow)
    from .basemap import fetch_basemap

    lats = [p[0] for p in venue.FLIGHT_AREA_WGS84]
    lons = [p[1] for p in venue.FLIGHT_AREA_WGS84]
    margin = 0.0015
    basemap = fetch_basemap(
        min(lats) - margin, max(lats) + margin,
        min(lons) - margin, max(lons) + margin,
        args.zoom, args.cache_dir,
    )
    gif = render_mission_gif(
        sim, venue.FRAME, basemap,
        flight_poly=venue.flight_area_local(),
        launch_poly=venue.launch_zone_local(),
        red_poly=red,
        targets_local=targets,
        swath_m=swath,
        out_gif=out_dir / "prelim-priority-sweep.gif",
        out_png=out_dir / "prelim-priority-sweep.png",
        n_frames=args.frames,
        fps=args.fps,
    )
    print(f"gif: {gif}")


if __name__ == "__main__":
    main()

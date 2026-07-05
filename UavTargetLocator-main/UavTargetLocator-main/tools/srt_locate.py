"""Offline DJI-SRT geolocation analysis.

Runs the existing detect -> confirm -> track -> locate chain over a video file plus its
frame-synced DJI SRT telemetry (latitude/longitude/rel_alt per frame) and reports final
GPS coordinates for each confirmed marker-on-car target.

DJI SRT files carry no heading, so estimates are computed with heading=0 and aggregated
with the centre-frame strategy: a nadir estimate's ground offset (`distance_m`) is
heading-invariant, and an unknown heading displaces the estimate by at most
2 x distance_m — so only low-offset frames are used and their median is reported. A
second estimate using the GPS track's movement direction (valid only while the drone is
translating) is recorded per frame as a cross-check.

Usage:
    PYTHONPATH=src python tools/srt_locate.py VIDEO.MP4 VIDEO.SRT \
        --model best.pt [--stride 3] [--out-dir srt_locate_out]

See docs/superpowers/specs/2026-07-02-srt-locate-tool-design.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from dataclasses import dataclass
from math import atan2, cos, degrees, hypot, radians
from pathlib import Path

from uav_target_locator.geolocate import DroneTelemetry

_M_PER_DEG_LAT = 111_320.0


@dataclass(frozen=True)
class SrtFrame:
    index: int              # 0-based frame index (SrtCnt - 1)
    lat_deg: float
    lon_deg: float
    rel_alt_m: float
    abs_alt_m: float | None = None
    # Optics fields (optional: absent in older/edited SRT dumps). DJI logs
    # focal_len in 0.1 mm of 35 mm-equivalent focal length and dzoom_ratio
    # in 1/10000 (10000 == 1.0x); both are pre-scaled here.
    focal_len_mm_equiv: float | None = None
    dzoom_ratio: float = 1.0


_RE_CNT = re.compile(r"SrtCnt\s*:\s*(\d+)")
_RE_LAT = re.compile(r"\[latitude:\s*(-?[\d.]+)\]")
_RE_LON = re.compile(r"\[longitude:\s*(-?[\d.]+)\]")
_RE_ALT = re.compile(r"\[rel_alt:\s*(-?[\d.]+)\s+abs_alt:\s*(-?[\d.]+)\]")
_RE_FOCAL = re.compile(r"\[focal_len\s*:\s*([\d.]+)\]")
_RE_DZOOM = re.compile(r"\[dzoom_ratio:\s*(\d+)")


def parse_srt_text(text: str) -> list[SrtFrame]:
    """Parse DJI SRT content into per-frame telemetry, ordered by frame index."""
    frames: list[SrtFrame] = []
    blocks = [b for b in re.split(r"\n\s*\n", text) if _RE_CNT.search(b)]
    for pos, block in enumerate(blocks):
        cnt = int(_RE_CNT.search(block).group(1))
        m_lat, m_lon, m_alt = _RE_LAT.search(block), _RE_LON.search(block), _RE_ALT.search(block)
        if m_lat is None or m_lon is None or m_alt is None:
            if pos == len(blocks) - 1:
                break        # DJI cuts the file mid-write on stop; drop the tail block
            raise ValueError(f"SrtCnt {cnt}: missing latitude/longitude/rel_alt field")
        m_focal, m_dzoom = _RE_FOCAL.search(block), _RE_DZOOM.search(block)
        frames.append(SrtFrame(
            index=cnt - 1,
            lat_deg=float(m_lat.group(1)),
            lon_deg=float(m_lon.group(1)),
            rel_alt_m=float(m_alt.group(1)),
            abs_alt_m=float(m_alt.group(2)),
            focal_len_mm_equiv=float(m_focal.group(1)) / 10.0 if m_focal else None,
            dzoom_ratio=int(m_dzoom.group(1)) / 10000.0 if m_dzoom else 1.0,
        ))
    frames.sort(key=lambda f: f.index)
    return frames


def load_srt(path: str | Path) -> list[SrtFrame]:
    return parse_srt_text(Path(path).read_text(encoding="utf-8", errors="replace"))


def telemetry_for(frame: SrtFrame, heading_deg: float = 0.0) -> DroneTelemetry:
    return DroneTelemetry(
        lat_deg=frame.lat_deg,
        lon_deg=frame.lon_deg,
        agl_altitude_m=frame.rel_alt_m,
        heading_deg=heading_deg,
    )


def track_heading(
    frames: list[SrtFrame],
    i: int,
    *,
    fps: float,
    window_s: float = 0.5,
    min_speed_mps: float = 1.0,
) -> float | None:
    """Compass bearing of the GPS track around frame i, or None while hovering.

    Uses the displacement between +-window_s; this is the direction of travel, which
    equals the drone heading only when it flies nose-forward — hence a cross-check,
    not ground truth.
    """
    w = max(1, int(round(window_s * fps)))
    a = frames[max(0, i - w)]
    b = frames[min(len(frames) - 1, i + w)]
    if a.index == b.index:
        return None
    north_m = (b.lat_deg - a.lat_deg) * _M_PER_DEG_LAT
    east_m = (b.lon_deg - a.lon_deg) * _M_PER_DEG_LAT * cos(radians(a.lat_deg))
    dt_s = (b.index - a.index) / fps
    if hypot(east_m, north_m) / dt_s < min_speed_mps:
        return None
    return degrees(atan2(east_m, north_m)) % 360.0


def select_center_records(
    recs: list[dict],
    *,
    max_offset_m: float = 8.0,
    min_count: int = 5,
) -> list[dict]:
    """Records where the target sat near the frame centre (heading-insensitive).

    Falls back to the min_count smallest offsets when too few pass the threshold."""
    within = [r for r in recs if r["distance_m"] <= max_offset_m]
    if len(within) >= min_count:
        return within
    return sorted(recs, key=lambda r: r["distance_m"])[:min_count]


def summarize_track(recs: list[dict], **select_kwargs) -> dict:
    used = select_center_records(recs, **select_kwargs)
    return {
        "lat": statistics.median(r["lat"] for r in used),
        "lon": statistics.median(r["lon"] for r in used),
        "n_frames_used": len(used),
        "n_frames_total": len(recs),
        "max_heading_error_m": 2.0 * max(r["distance_m"] for r in used),
        "error_radius_m": statistics.median(r["error_radius_m"] for r in used),
        "containment": statistics.median(r["containment"] for r in used),
    }


def merge_by_gps(summaries: list[dict], radius_m: float = 10.0) -> list[dict]:
    """Merge summaries closer than radius_m — the same physical car re-acquired under a
    new track id. The summary with more used frames absorbs the other (frame counts and
    track ids combine; the looser error bounds win, staying conservative)."""
    merged: list[dict] = []
    for s in sorted(summaries, key=lambda x: -x["n_frames_used"]):
        for m in merged:
            north_m = (s["lat"] - m["lat"]) * _M_PER_DEG_LAT
            east_m = (s["lon"] - m["lon"]) * _M_PER_DEG_LAT * cos(radians(m["lat"]))
            if hypot(east_m, north_m) <= radius_m:
                m["track_ids"] = sorted(set(m["track_ids"]) | set(s["track_ids"]))
                m["n_frames_used"] += s["n_frames_used"]
                m["n_frames_total"] = m.get("n_frames_total", 0) + s.get("n_frames_total", 0)
                m["max_heading_error_m"] = max(m["max_heading_error_m"], s["max_heading_error_m"])
                m["error_radius_m"] = max(m["error_radius_m"], s["error_radius_m"])
                break
        else:
            merged.append(dict(s))
    return merged


class SightingLog:
    """Split confirmed-target frames into sighting episodes: contiguous runs separated
    by more than gap_s without any confirmed target. Each episode keeps the most
    heading-robust coordinate seen so far (the record with the smallest ground offset,
    where an unknown heading displaces the estimate the least)."""

    def __init__(self, gap_s: float = 2.0):
        self._gap_s = gap_s
        self._last_seen_s: float | None = None
        self.episodes: list[dict] = []

    def update(self, time_s: float, frame_records: list[dict]) -> None:
        if not frame_records:
            return
        if self._last_seen_s is None or time_s - self._last_seen_s > self._gap_s:
            self.episodes.append({"start_s": time_s, "lat": None, "lon": None,
                                  "min_offset_m": float("inf")})
        self._last_seen_s = time_s
        ep = self.episodes[-1]
        for r in frame_records:
            if r["distance_m"] < ep["min_offset_m"]:
                ep["min_offset_m"] = r["distance_m"]
                ep["lat"], ep["lon"] = r["lat"], r["lon"]


def sighting_lines(episodes: list[dict], max_shown: int = 2) -> list[str]:
    """Banner lines for the first sightings, plus the S1-S2 separation in metres."""
    lines = [
        f"S{i} @{ep['start_s']:5.1f}s: {ep['lat']:.6f},{ep['lon']:.6f} (off {ep['min_offset_m']:.0f}m)"
        for i, ep in enumerate(episodes[:max_shown], 1)
    ]
    if len(episodes) >= 2:
        a, b = episodes[0], episodes[1]
        north_m = (b["lat"] - a["lat"]) * _M_PER_DEG_LAT
        east_m = (b["lon"] - a["lon"]) * _M_PER_DEG_LAT * cos(radians(a["lat"]))
        lines.append(f"S1-S2 diff: {hypot(east_m, north_m):.1f} m")
    return lines


def annotate_frame(frame, det_items, target_items, best_id, srtf, frame_idx, fps,
                   extra_lines: list[str] | None = None,
                   heading_deg: float | None = None):
    """Draw raw detections, confirmed targets (with GPS labels), a telemetry banner,
    and optional extra banner lines (e.g. first/second sighting coordinates)."""
    import cv2

    from uav_target_locator.overlay import draw_detections, draw_targets

    draw_detections(frame, det_items)
    draw_targets(frame, target_items, best_id=best_id)
    h, w = frame.shape[:2]
    s = max(0.6, w / 1920.0)
    banner = (f"t={frame_idx / fps:6.1f}s  frame {frame_idx}  "
              f"drone {srtf.lat_deg:.6f},{srtf.lon_deg:.6f}  AGL {srtf.rel_alt_m:.1f}m")
    if heading_deg is not None:
        banner += f"  hdg {heading_deg:5.1f}"
    lines = [banner] + list(extra_lines or [])
    (_, th), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, s, 2)
    lh = th + 14
    widest = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, s, 2)[0][0] for t in lines)
    cv2.rectangle(frame, (0, 0), (widest + 20, lh * len(lines) + 6), (0, 0, 0), -1)
    for i, t in enumerate(lines):
        color = (0, 255, 0) if i == 0 else (0, 255, 255)
        cv2.putText(frame, t, (10, lh * (i + 1) - 4), cv2.FONT_HERSHEY_SIMPLEX, s,
                    color, 2, cv2.LINE_AA)
    return frame


def annotate_target_frame(frame, target_items):
    """Target-only display: confirmed marker-on-car targets as yellow boxes plus a
    top-left banner with each target's coordinates. No raw detections, no telemetry
    banner — frames without a confirmed target stay clean."""
    import cv2

    h, w = frame.shape[:2]
    s = max(0.6, w / 1920.0)
    thick = max(2, round(2 * s))
    yellow = (0, 255, 255)

    lines: list[str] = []
    for tr, est in target_items:
        p1 = (round(tr.car.x1), round(tr.car.y1))
        p2 = (round(tr.car.x2), round(tr.car.y2))
        cv2.rectangle(frame, p1, p2, yellow, thick + 1)
        if est is not None and est.valid and est.target_lat_deg is not None:
            lines.append(f"TARGET #{tr.track_id}: "
                         f"{est.target_lat_deg:.6f}, {est.target_lon_deg:.6f}")
    if lines:
        (_, th), _ = cv2.getTextSize(lines[0], cv2.FONT_HERSHEY_SIMPLEX, s, thick)
        lh = th + 14
        widest = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, s, thick)[0][0]
                     for t in lines)
        cv2.rectangle(frame, (0, 0), (widest + 20, lh * len(lines) + 6), (0, 0, 0), -1)
        for i, t in enumerate(lines):
            cv2.putText(frame, t, (10, lh * (i + 1) - 4), cv2.FONT_HERSHEY_SIMPLEX, s,
                        yellow, thick, cv2.LINE_AA)
    return frame


def run(args: argparse.Namespace) -> list[dict]:
    import cv2

    from uav_target_locator.confirm import confirm_targets
    from uav_target_locator.detector import Detector
    from uav_target_locator.intrinsics import intrinsics_from_fov
    from uav_target_locator.locate import locate
    from uav_target_locator.tracker import TargetTracker, pick_best

    srt = load_srt(args.srt)

    vo_headings: dict[int, float] = {}
    if args.heading_mode == "vo":
        try:
            from tools.vo_heading import vo_pass
        except ImportError:            # run as a script: tools/ itself is on sys.path
            from vo_heading import vo_pass
        latlon = {f.index: (f.lat_deg, f.lon_deg) for f in srt}
        print("[srt-locate] VO pass: recovering heading from image motion + GPS track...")
        vo_headings, vo_stats = vo_pass(args.video, latlon, stride=args.stride)
        print(f"[srt-locate] VO heading: {vo_stats}")
        if not vo_headings:
            print("[srt-locate] WARNING: no VO anchors (no translation segments?) — "
                  "falling back to heading=0")
    vo_indices = sorted(vo_headings)

    def heading_for(frame_idx: int) -> float | None:
        """VO heading at frame_idx (nearest processed frame), or None in zero mode."""
        if not vo_indices:
            return None
        import bisect
        pos = bisect.bisect_left(vo_indices, frame_idx)
        candidates = vo_indices[max(0, pos - 1):pos + 1]
        nearest = min(candidates, key=lambda i: abs(i - frame_idx))
        return vo_headings[nearest]

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    intr = intrinsics_from_fov(width, height, args.hfov)
    print(f"[srt-locate] {args.video}: {width}x{height} @ {fps:.2f} fps, "
          f"{len(srt)} SRT frames, stride {args.stride}")

    detector = Detector(args.model, device=args.device, conf=args.conf, imgsz=args.imgsz)
    tracker = TargetTracker(n_frames=args.confirm_frames)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.video).stem

    writer = None
    if args.render:
        rw = int(width * args.render_scale) // 2 * 2
        rh = int(height * args.render_scale) // 2 * 2
        render_path = out_dir / f"{stem}_annotated.mp4"
        writer = cv2.VideoWriter(str(render_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps / args.stride, (rw, rh))
        print(f"[srt-locate] rendering {rw}x{rh} @ {fps / args.stride:.1f} fps -> {render_path}")

    rows: list[dict] = []
    by_track: dict[int, list[dict]] = {}
    sightings = SightingLog(gap_s=args.sighting_gap_s)
    idx = -1
    while True:
        if not cap.grab():
            break
        idx += 1
        if args.max_frames and idx >= args.max_frames:
            break
        if idx % args.stride:
            continue
        srtf = srt[min(idx, len(srt) - 1)]
        if srtf.rel_alt_m < args.min_alt:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break

        dets = detector.detect(frame)
        candidates = confirm_targets(dets, min_containment=args.min_containment)
        tracks = tracker.update(candidates)
        if not tracks and writer is None:
            continue

        heading = track_heading(srt, idx, fps=fps) if tracks else None
        heading_used = heading_for(idx)
        telem = telemetry_for(srtf, heading_deg=heading_used or 0.0)
        est_by_track: dict[int, object] = {}
        frame_rows: list[dict] = []
        for tr in tracks:
            est = locate(tr.car, width, height, telem, intr)
            est_by_track[tr.track_id] = est
            if est is None or not est.valid or est.target_lat_deg is None:
                continue
            est_h = (locate(tr.car, width, height, telemetry_for(srtf, heading), intr)
                     if heading is not None else None)
            row = {
                "frame": idx,
                "time_s": round(idx / fps, 3),
                "heading_deg": round(heading_used, 1) if heading_used is not None else "",
                "track_id": tr.track_id,
                "containment": round(tr.containment, 3),
                "car_conf": round(tr.car.conf, 3),
                "rel_alt_m": srtf.rel_alt_m,
                "distance_m": round(est.distance_m, 2),
                "lat": est.target_lat_deg,
                "lon": est.target_lon_deg,
                "error_radius_m": round(est.error_radius_m, 2),
                "flags": ";".join(est.quality_flags),
                "track_heading_deg": round(heading, 1) if heading is not None else "",
                "lat_hdg": est_h.target_lat_deg if est_h is not None and est_h.valid else "",
                "lon_hdg": est_h.target_lon_deg if est_h is not None and est_h.valid else "",
            }
            rows.append(row)
            frame_rows.append(row)
            by_track.setdefault(tr.track_id, []).append(row)
        sightings.update(idx / fps, frame_rows)

        if writer is not None:
            target_items = [(tr, est_by_track.get(tr.track_id)) for tr in tracks]
            if args.display == "target":
                annotate_target_frame(frame, target_items)
            else:
                det_items = [(d, locate(d, width, height,
                                        telemetry_for(srtf, heading_deg=heading_for(idx) or 0.0),
                                        intr))
                             for d in dets]
                best = pick_best(tracks, width, height)
                annotate_frame(frame, det_items, target_items,
                               best.track_id if best else None, srtf, idx, fps,
                               extra_lines=sighting_lines(sightings.episodes),
                               heading_deg=heading_used)
            writer.write(cv2.resize(frame, (rw, rh)))
    cap.release()
    if writer is not None:
        writer.release()

    frames_csv = out_dir / f"{stem}_frames.csv"
    if rows:
        with frames_csv.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    summaries = []
    for track_id, recs in sorted(by_track.items()):
        s = summarize_track(recs, max_offset_m=args.center_offset_m)
        s["track_ids"] = [track_id]
        if vo_headings:
            # Heading is known to within the VO residual, not fully unknown: the bound
            # shrinks from 2*offset to offset * residual (radians, small-angle chord).
            residual_rad = radians(vo_stats.get("residual_std_deg", 5.0))
            s["max_heading_error_m"] = round(s["max_heading_error_m"] / 2.0 * residual_rad, 1)
        summaries.append(s)
    targets = merge_by_gps(summaries, radius_m=args.merge_radius_m)

    targets_json = out_dir / f"{stem}_targets.json"
    targets_json.write_text(json.dumps({"video": args.video, "targets": targets}, indent=2))

    for line in sighting_lines(sightings.episodes, max_shown=len(sightings.episodes)):
        print(f"[srt-locate] sighting {line}")
    print(f"[srt-locate] {len(rows)} confirmed-frame records -> {frames_csv}")
    print(f"[srt-locate] {len(targets)} distinct target(s) -> {targets_json}")
    for t in targets:
        print(f"  tracks {t['track_ids']}: {t['lat']:.6f}, {t['lon']:.6f}  "
              f"(frames used {t['n_frames_used']}/{t['n_frames_total']}, "
              f"heading-err <= {t['max_heading_error_m']:.1f} m, "
              f"error radius ~{t['error_radius_m']:.1f} m, "
              f"containment {t['containment']:.2f})")
    return targets


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("video")
    p.add_argument("srt")
    p.add_argument("--model", required=True, help="RT-DETR .pt weights")
    p.add_argument("--hfov", type=float, default=82.1, help="horizontal FOV deg (Mini 3 Pro)")
    p.add_argument("--stride", type=int, default=3, help="process every Nth frame")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--device", default="0")
    p.add_argument("--min-containment", type=float, default=0.80)
    p.add_argument("--confirm-frames", type=int, default=3)
    p.add_argument("--min-alt", type=float, default=10.0, help="skip frames below this AGL")
    p.add_argument("--center-offset-m", type=float, default=8.0)
    p.add_argument("--merge-radius-m", type=float, default=10.0)
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (smoke run)")
    p.add_argument("--heading-mode", choices=("zero", "vo"), default="zero",
                   help="zero: assume heading 0 (centre-frame strategy); "
                        "vo: recover per-frame heading via visual odometry + GPS track")
    p.add_argument("--sighting-gap-s", type=float, default=2.0,
                   help="gap (s) without any confirmed target that starts a new sighting")
    p.add_argument("--render", action="store_true",
                   help="write <stem>_annotated.mp4 with boxes, GPS labels and telemetry banner")
    p.add_argument("--display", choices=("full", "target"), default="full",
                   help="full: raw detections + targets + telemetry banner; "
                        "target: only yellow confirmed-target boxes with the target "
                        "coordinates in the top-left corner")
    p.add_argument("--render-scale", type=float, default=0.5,
                   help="annotated video scale relative to source (default 0.5 -> 1920x1080)")
    p.add_argument("--out-dir", default="srt_locate_out")
    args = p.parse_args(argv)
    args.device = args.device if args.device == "cpu" else int(args.device)
    run(args)


if __name__ == "__main__":
    main()

# Offline DJI-SRT Geolocation Analysis Tool — Design

**Date:** 2026-07-02
**Project:** `uav-target-locator`
**Status:** Approved (user), small-scope utility

## Goal

`tools/srt_locate.py`: run the existing detect→confirm→track→locate chain offline over a
DJI video + its frame-synced SRT telemetry (latitude/longitude/rel_alt per frame), and
produce final GPS coordinates for each confirmed marker-on-car target. Pure analysis
utility — no runtime code changes.

## Inputs / constraints (from the provided data)

- DJI Mini 3 Pro, 4K 3840×2160 @ 29.97 fps, nadir gimbal (visually confirmed) → intrinsics
  via `intrinsics_from_fov(w, h, 82.1)`.
- SRT has NO heading and NO gimbal pitch. Heading strategy (user decision):
  **centre-frame selection** — a nadir estimate's ground offset `distance_m` is
  heading-invariant, and heading error displaces the estimate by at most `2 × distance_m`;
  aggregate only low-offset frames and take the median. Cross-check column: heading
  estimated from the GPS track's movement direction (valid only while speed ≥ 1 m/s).
- Skip frames with `rel_alt < 10 m` (takeoff/landing geometry is meaningless).
- `SrtCnt` is 1-based and frame-synced (4802 entries vs 4803 frames — clamp to last).

## Components (single file + tests)

- `SrtFrame` dataclass; `parse_srt_text(text) -> list[SrtFrame]` (regex per block, raises
  `ValueError` naming the block on missing lat/lon/rel_alt); `load_srt(path)`.
- `telemetry_for(srt_frame, heading_deg=0.0) -> DroneTelemetry`.
- `track_heading(frames, i, *, fps, window_s=0.5, min_speed_mps=1.0) -> float | None` —
  compass bearing of GPS displacement over ±window; None when too slow (hover).
- `select_center_records(recs, *, max_offset_m=8.0, min_count=5)` — records with
  `distance_m ≤ max_offset_m`, else the `min_count` smallest offsets.
- `summarize_track(recs)` — median lat/lon over selected records, `n_frames_used`,
  `max_heading_error_m = 2 × max(distance_m)` of used records, median `error_radius_m`,
  median containment.
- `merge_by_gps(summaries, radius_m=10.0)` — merge duplicate track ids of the same
  physical car (re-acquired tracks).
- `main()` — argparse: `video srt --model --hfov 82.1 --stride 3 --conf 0.25 --imgsz 1280
  --device 0 --min-containment 0.8 --min-alt 10 --max-frames --out-dir`. Loop:
  `cv2.VideoCapture`, `grab()` every frame / decode on stride hits, `Detector.detect` →
  `confirm_targets` → `TargetTracker.update` → `locate(tr.car, ..., heading=0)` per
  confirmed track (+ a second estimate with track-heading when available). Writes
  `<stem>_frames.csv`, `<stem>_targets.json`, prints a summary table.

## Testing

`tests/test_srt_locate.py`, fully offline: SRT parsing (real-format blocks, 0-based index,
missing-field error), telemetry mapping, centre-record selection + fallback, median
summary + heading-error bound, track-heading (north/east/hover), GPS merge.
Detector/video I/O are not unit-tested (exercised by the real runs).

## Out of scope

Realtime pipeline changes; SRT telemetry provider for the runtime; heading recovery from
flight logs (none available).

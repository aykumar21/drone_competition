# Vendored Gimbal-Aware Geolocation — Design

**Date:** 2026-07-02
**Project:** `uav-target-locator`
**Status:** Approved design, pending spec review

## Goal

Vendor the full 3D-ray geolocation algorithm from the sibling `drone-GPS-locate` repo into
this project, remove the external `target_gps_locate` dependency, and feed the
`GimbalController`'s commanded orientation into the geolocation geometry. This fixes a real
decoupling bug — today a configured `nadir_pitch_deg ≠ -90` changes what the gimbal is
commanded to but **not** what the geolocation assumes — and enables fixed oblique-angle
scanning as a supported configuration.

This supersedes the "off-nadir geolocation" non-goal in
`2026-07-02-gimbal-control-design.md`: scanning at a fixed commanded pitch is now supported.
ROI lock remains a geolocation-invalid state (IDLE), because during ROI tracking ArduPilot
computes the mount angles and the open-loop Tarot reports nothing back.

Non-goals: geolocation during ROI lock; gimbal angle feedback (hardware provides none);
terrain models (flat-ground assumption stands); oblique support for the `gimbal.enabled: false`
rig (a disabled gimbal is assumed physically nadir, as today).

## Key Decisions (settled during brainstorming)

1. **Vendor, don't depend** (user decision): the algorithm moves into
   `src/uav_target_locator/geolocate/`; `target-gps-locate` is removed from `pyproject.toml`.
   Rationale: ends the three-repo drift (`uav_gps_locate` nadir-only copy vs. gimbal-aware
   `drone-GPS-locate`), makes the runtime self-contained and offline-testable.
2. **Commanded angles reach `locate()` via callback injection**, mirroring the existing
   `locked_fn` seam: `Pipeline(gimbal_fn=...)`, wired by `app.build()`. The pipeline still
   never imports `GimbalController`.
3. **One source of truth for scan pitch**: the same configured value drives both the gimbal
   command and the geolocation geometry. Oblique scanning = set `gimbal.scan_pitch_deg` to
   something other than -90.
4. **ROI lock still gates to IDLE** — unchanged behaviour and rationale.
5. **Vendored copy stays line-comparable to upstream** except one deliberate change: the
   `unexpected_frame_size` fatal check is dropped (it guarded CLI misuse; in the runtime the
   bbox and frame come from the same image, and dev mode plays arbitrary-resolution videos).

## Architecture

```
capture → detect → confirm → track ─┬→ locate(det, w, h, telem, intr, yaw_offset, gimbal)
                                    │        └── uav_target_locator.geolocate (vendored)
        GimbalController ───────────┤
          .commanded_orientation() ─┘   (gimbal_fn callback; None when gimbal disabled → nadir)
          .is_locked() ────────────────→ pipeline output gate (IDLE while ROI-locked, unchanged)
```

## Components

### 1. `src/uav_target_locator/geolocate/` (new, vendored)

- `models.py` — `BoundingBox`, `FrameSize`, `DroneTelemetry`, `GimbalOrientation`,
  `CameraIntrinsics`, `LocatorConfig`, `LocationEstimate` (includes `east_m`/`north_m`).
  `LocatorConfig` loses `expected_frame_width/height` (see Key Decision 5).
- `locator.py` — the full estimator from `drone-GPS-locate`: iterative undistortion →
  `camera_ray_to_body` (gimbal pitch/yaw/roll rotation) → body→ENU → ground-plane
  intersection → GPS, plus the error-radius model with gimbal pitch/yaw error terms and the
  1/cos²-style oblique geometry gain. Horizon guards (`ray_points_above_horizon`,
  `ray_parallel_to_ground`) return `valid=False` estimates.
- Not vendored: `cli.py`, `event.py`, `calibration.py` — unused by this runtime
  (`intrinsics.py` already owns intrinsics loading).

### 2. Import switch (6 files)

`locate.py`, `intrinsics.py`, `telemetry.py`, `mavlink_sink.py`, `mavlink_link.py`,
`overlay.py` change `from target_gps_locate import ...` → `from .geolocate import ...`.
`pyproject.toml` drops `target-gps-locate`. Additive side effect: the `gps` dicts served by
`/detections` and `/targets` gain `east_m`/`north_m` keys.

### 3. Gimbal wiring

- `GimbalController`: constructor param `nadir_pitch_deg` renamed `scan_pitch_deg`
  (semantics: the scanning orientation, default -90 = nadir); `point_nadir()` renamed
  `point_scan()`; new `commanded_orientation() -> GimbalOrientation` returning the last
  commanded angles (yaw is always 0 in current command set; roll 0). During ROI lock the
  returned value is not meaningful — the `is_locked()` gate already suppresses output.
- `Pipeline`: new `gimbal_fn` parameter (default `None` → assume nadir, bit-identical to
  today). `_process()` samples it once per frame and passes the orientation to `locate()`.
- `locate()`: new `gimbal` parameter, passed through to `estimate_target_location`.
- `app.build()`: gimbal enabled → `gimbal_fn=controller.commanded_orientation`; disabled →
  `None`.
- Config: `gimbal.scan_pitch_deg` (new key, default -90.0); `gimbal.nadir_pitch_deg` still
  read as a backward-compatible alias (new key wins if both present). Settings field renamed
  `gimbal_scan_pitch_deg`.
- Operator endpoint `POST /gimbal/nadir` keeps its URL (documented operator interface);
  its docstring notes it returns the gimbal to the configured scan orientation.

## Error handling / validity

- ROI lock → IDLE via `locked_fn`: unchanged.
- Oblique scan → geolocation is **valid**; the error radius inflates automatically through
  the gimbal error terms and oblique gain, and reaches Mission Planner as `h_acc` in
  `CAMERA_TRACKING_GEO_STATUS` — the GCS sees the uncertainty grow with the angle.
- Horizon-guard invalid estimates flow through the existing `est.valid` check in
  `mavlink_sink.send_best` and become IDLE with no new code.
- Telemetry heading fallback (`hdg == 65535` → 0.0) matters more off-nadir; unchanged in
  this design but noted in `docs/mavlink.md`.

## Testing

- Port the 18 upstream locator tests as `tests/test_geolocate.py` (drop the
  `unexpected_frame_size` cases; keep gimbal-geometry, horizon-guard, and error-model cases).
- Existing suite (63 tests) passes after the import switch.
- New tests: oblique sanity (pitch -45°, AGL 100 m, distortion-free bbox at the principal
  point → forward offset 100 m within 0.1 m);
  `commanded_orientation()` after `point_scan()`/`lock_location()`/`release()`;
  pipeline `gimbal_fn` wiring (oblique orientation changes the estimate);
  config alias (`nadir_pitch_deg` still honoured, `scan_pitch_deg` wins);
  ROI-locked frames still emit IDLE.
- All offline — no camera, FC, or network.

## Docs

- `CLAUDE.md`: sibling-projects section — `../uav_gps_locate` is no longer a dependency; the
  algorithm's upstream reference is `../drone-GPS-locate`; geolocation now lives in
  `uav_target_locator.geolocate`.
- `README.md`: pipeline description and sibling-projects section.
- `docs/gimbal.md`: scan-pitch semantics, oblique scanning, renamed config key.
- `docs/mavlink.md`: geolocation assumptions (commanded-angle trust, oblique error growth).
- `config.example.yaml`: `scan_pitch_deg` with comments.

## Limitations

- **Open-loop trust**: the geometry uses the *commanded* pitch. Servo-mount calibration error
  (`MNT1_PITCH_MIN/MAX` vs. real PWM travel) translates directly into position error and is
  invisible to the software. Bench-verify the commanded-vs-actual angle before trusting
  oblique geolocation in scoring runs; at nadir the sensitivity is minimal (cos² gain ≈ 1).
- Vehicle attitude is not modelled; the self-stabilising gimbal is assumed to hold the
  commanded orientation while the airframe tilts.
- Flat-ground / AGL assumptions unchanged.

## Erratum (post-review)

The vendored error model adds two terms the old `target_gps_locate` dependency lacked:
`gimbal_pitch_error_deg=2°` and `gimbal_yaw_error_deg=2°`. As a result, reported
`error_radius_m` (and therefore the `h_acc` seen by Mission Planner) grows by roughly 12% at
nadir on every rig — e.g. ~6.75 m → ~7.6 m at 100 m AGL for a centred target — even with the
gimbal disabled. This is intentional and conservative (a more honest error model, not a
regression): estimated positions are unchanged to float-epsilon, only the reported uncertainty
radius increases. Expect a post-merge step change in `h_acc` on every rig; that step change is
not a bug.

# uav-target-locator — Design

**Date:** 2026-07-02
**Status:** Approved design, pending spec review
**Location:** `/mnt/8tb_hdd2/johnson/uav-target-locator/`

## Goal

An **onboard target-geolocation runtime** for the 2026 總統盃無人機競賽, deployed on a
**non-DJI drone carrying a GoPro + NVIDIA Jetson Orin + ArduPilot flight controller (Mission
Planner GCS)**. It captures GoPro video, runs the RT-DETR `car`/`marker` detector, confirms a
red-X marker sitting on a car, geolocates the car via the `target_gps_locate` algorithm, and
reports the single best confirmed target to Mission Planner over MAVLink
`CAMERA_TRACKING_GEO_STATUS`. Scoring rewards recognition + geolocation accuracy (≤50 m → full).

This project is the **real deployable**. `dji-control` was the DJI-transport reference; the
drone-agnostic core proven and reviewed there is ported here and generalized for GoPro/USB input,
Jetson Orin, and an ArduPilot MAVLink link. `target_gps_locate` is reused unchanged.

Non-goals: modifying `target_gps_locate`; training the detector (owned by `uav-yolo-detection`);
pitch/roll compensation (still assumes a near-nadir camera + flat ground — same as `target_gps_locate`).

## Key Decisions (settled during brainstorming)

1. **Self-contained core.** The new project contains its own copies of the drone-agnostic modules
   (`confirm`, `tracker`, `mavlink_link`, `mavlink_sink`, `locate`, `overlay`, `intrinsics`),
   ported **verbatim** from the reviewed `dji-control` versions — including the sticky-confirmation
   fix (a confirmed target keeps its MAVLink lock through short detection gaps up to `max_misses`)
   and the `MavlinkLink.send()` lock-scope fix. `dji-control` is left untouched as the DJI variant.
2. **Dual-source capture.** A `FrameSource` accepts either a V4L2 device (HDMI→USB capture card →
   `/dev/video0`) **or** a stream URL / GStreamer pipeline (GoPro Webcam-mode UDP, RTSP). Both USB
   paths are first-class.
3. **GoPro calibration is mandatory.** GoPro wide/SuperView barrel distortion is large; a chessboard
   calibration produces an `opencv`-model intrinsics JSON that feeds the full undistort already
   implemented in `target_gps_locate/locator.py`. Tooling to produce it ships with the project.
4. **`config.yaml` + overrides.** A single YAML config (source, model, intrinsics, MAVLink, thresholds)
   with CLI/env overrides — cleaner than scattered env vars for a deployed Orin service.
5. **Model as `.pt` or Jetson `.engine`.** The detector loads either; dev box uses the `.pt`,
   Orin uses a TensorRT `.engine` built on the Orin.
6. **MAVLink only for downstream** (`CAMERA_TRACKING_GEO_STATUS`), same as the reference. Optional
   local web view (`/detections`, `/targets`, MJPEG) for bench monitoring, not a comms channel.

## Architecture

```
GoPro ──USB──▶ FrameSource ──▶ Detector(RT-DETR .pt/.engine) ──▶ [Detection...]
 (capture card /dev/videoN                                          │
  or webcam UDP/RTSP)                                               ├─▶ confirm_targets() (containment)
                                                                    ▼
                                                          TargetTracker (N consecutive frames, sticky)
                                                                    │
                              locate(car box) via target_gps_locate + GoPro intrinsics
                                                                    │
                    ┌───────────────────────────────┬──────────────┘
                    ▼                                ▼
        MavlinkTargetSink.send_best()        (optional) web: MJPEG + /detections + /targets
        CAMERA_TRACKING_GEO_STATUS ──▶ shared MavlinkLink ──▶ ArduPilot / Mission Planner
              ▲                                                        │
              └──────── GLOBAL_POSITION_INT (lat/lon/AGL/heading/AMSL) ┘
```

### Package layout

```
uav-target-locator/
  pyproject.toml            # deps: ultralytics, opencv-python, numpy, pymavlink, pyyaml,
                            #       fastapi, uvicorn, target-gps-locate (editable ../uav_gps_locate)
  config.example.yaml
  src/uav_target_locator/
    capture.py              # FrameSource: dual-source, latest-frame-only, auto-reconnect
    detector.py             # RT-DETR wrapper (.pt or .engine) -> list[Detection]
    confirm.py              # PORTED verbatim from dji-control (marker↔car containment)
    tracker.py              # PORTED verbatim (N consecutive frames, sticky confirm, pick_best)
    mavlink_link.py         # PORTED verbatim (shared bidirectional link, lock-serialised send)
    mavlink_sink.py         # PORTED verbatim (CAMERA_TRACKING_GEO_STATUS, rate-limited)
    intrinsics.py           # PORTED (fov->intrinsics; load calibration JSON)
    locate.py               # PORTED (Detection -> target_gps_locate glue)
    overlay.py              # PORTED (draw detections + targets)
    pipeline.py             # generalized _process loop (no DJI naming)
    telemetry.py            # Static + Mavlink telemetry providers over the shared link
    config.py               # load config.yaml + env/CLI overrides -> Settings
    web.py                  # optional bench view (MJPEG, /detections, /targets)
    app.py                  # wire config -> capture -> detector -> pipeline -> (web); entrypoint
    __main__.py
  calibrate/
    capture_chessboard.py   # snap N chessboard views from a live FrameSource
    calibrate.py            # cv2.calibrateCamera -> gopro_intrinsics.json (opencv model)
  tests/                    # ported core tests + capture/config tests
  docs/
    README.md hardware.md calibration.md mavlink.md deployment.md testing.md
```

### Components (interfaces)

**`capture.py` — `FrameSource`**
```python
class FrameSource:
    """Latest-frame-only reader with auto-reconnect. Source is either an int/`/dev/videoN`
    V4L2 device or a URL / GStreamer pipeline string."""
    def __init__(self, source: int | str, *, backend: str = "auto"): ...
    def start(self) -> "FrameSource": ...
    def stop(self) -> None: ...
    def read(self):        # latest BGR ndarray or None
        ...
    @property
    def connected(self) -> bool: ...
```
Backend selection: `int` or `/dev/video*` → `cv2.CAP_V4L2`; `rtsp://`/`udp://`/`http://` → `cv2.CAP_FFMPEG` (reusing the low-latency FFmpeg options); a string containing `!` (GStreamer pipeline) → `cv2.CAP_GSTREAMER`. Keeps the background-drain, keep-newest-frame design from dji-control's `StreamReader`.

**`detector.py` — `Detector`** (ported). `Detection(x1,y1,x2,y2,conf,cls_id,name)`; `detect(frame) -> list[Detection]`. Accepts `.pt` or `.engine`; RT-DETR loaded via the ultralytics class that matches the weights.

**Ported core** — `confirm.confirm_targets(...)`, `tracker.TargetTracker`/`pick_best`,
`mavlink_link.MavlinkLink`/`telemetry_from_gpi`, `mavlink_sink.MavlinkTargetSink`/`geo_status_kwargs`,
`intrinsics.intrinsics_from_fov`/`load_intrinsics_json`, `locate.locate`, `overlay.draw_detections`/`draw_targets`. Interfaces identical to the reviewed dji-control versions; only the package name changes.

**`config.py` — `Settings`** loaded from `config.yaml` with env/CLI overrides:
```yaml
source: 0                      # V4L2 device index, /dev/videoN, or a stream URL / GStreamer pipeline
model: /path/to/best.pt        # or best.engine on Orin
device: 0                      # CUDA index or "cpu"
conf: 0.25
imgsz: 1280                    # keep high: marker is a small object
intrinsics_json: gopro_intrinsics.json   # REQUIRED for GoPro (distortion)
hfov_deg: null                 # fallback pinhole only if no intrinsics_json (discouraged for GoPro)
camera_to_body_yaw_offset_deg: 0.0

telemetry: mavlink             # none | static | mavlink
mavlink_url: /dev/ttyTHS0,57600   # ArduPilot serial, or udpin:0.0.0.0:14550 via mavlink-router
telemetry_timeout_s: 3.0
static: {lat: 25.0, lon: 121.0, agl: 90.0, heading: 0.0}   # for bench

confirm: {min_containment: 0.80, min_marker_conf: 0.30, min_car_conf: 0.25}
track: {confirm_frames: 3, max_misses: 5}
target_mavlink: true
target_send_hz: 2.0

web: {enabled: true, host: 0.0.0.0, port: 8010, jpeg_quality: 80}
```

**`calibrate/`** — `capture_chessboard.py` opens a `FrameSource`, shows the live feed, snaps a frame
on keypress into `calib_images/`. `calibrate.py` runs `cv2.findChessboardCorners` +
`cv2.calibrateCamera` over those images (given `--rows --cols --square-mm`) and writes
`gopro_intrinsics.json` = `{camera_matrix, distortion_coeffs, distortion_model:"opencv"}`, plus the
reported RMS reprojection error.

## Data Flow (one confirmed target)

1. `FrameSource.read()` → newest GoPro frame.
2. `Detector.detect` → `car`(0.6) + `marker`(0.5) boxes.
3. `confirm_targets` → containment 0.95 ≥ 0.80 → candidate.
4. `TargetTracker.update` → 3 consecutive frames → confirmed (stays locked through brief gaps).
5. `locate(car_box, telem, gopro_intrinsics)` → target GPS (GoPro distortion undistorted).
6. `pick_best` → the target; `MavlinkTargetSink.send_best` emits `CAMERA_TRACKING_GEO_STATUS` to MP.
7. Optional web view shows the locked TARGET and lists `/targets`.

## Error Handling & Edge Cases

Inherited from the reviewed core: no-fix/stale telemetry → target still tracked, `gps:null`, MAVLink
IDLE; marker-with-no-car dropped; car-with-no-marker not a target; brief detection gaps keep the lock
(≤ `max_misses`); AGL out of 60–120 m flagged in `quality_flags`; MAVLink send errors caught. New:
`FrameSource` returns None until connected and auto-reconnects (no crash on GoPro unplug); missing/invalid
`intrinsics_json` is a startup error (GoPro must be calibrated) unless `hfov_deg` fallback is explicitly set.

## Testing

- **Ported core tests** (confirm, tracker, mavlink_link, mavlink_sink, pipeline `_process`) run on the
  dev box exactly as in dji-control — the porting must keep them green.
- **`capture.py`**: a file-backed source (a short video) exercises latest-frame + reconnect logic
  without hardware; backend-selection unit-tested by source-string type.
- **`config.py`**: YAML load + env/CLI override precedence; required-field validation.
- **`calibrate.py`**: run against a bundled set of chessboard images (or synthetically rendered) →
  asserts a plausible camera matrix and sub-pixel RMS.
- **Ground-truth accuracy** (manual, `testing.md`): GoPro at known height/nadir over a target at a
  surveyed GPS → estimated vs truth ≤ 50 m.
- **MAVLink loopback** (manual/optional): a pymavlink helper feeds `GLOBAL_POSITION_INT` and listens
  for `CAMERA_TRACKING_GEO_STATUS`, verifying the full chain on the bench.

## Documentation (the detailed docs requested)

- **README.md** — what it is, quickstart (dev box + Orin), config overview.
- **hardware.md** — both GoPro-USB paths: (a) HDMI→USB capture card (UVC, `/dev/videoN`, clean-HDMI /
  no-overlay setting, recommended); (b) GoPro Webcam mode (USB-C, UDP stream, ffmpeg/v4l2loopback bridge,
  latency caveats). Orin wiring, power, and the FC↔Orin serial/UDP link.
- **calibration.md** — full GoPro calibration procedure: board size, ~20 views/angles, Linear-vs-Wide
  mode note (must match flight config + resolution), running `capture_chessboard.py` → `calibrate.py`,
  acceptable RMS, sanity-checking the JSON.
- **mavlink.md** — ArduPilot ↔ Orin ↔ Mission Planner routing (serial vs mavlink-router UDP fan-out),
  the `CAMERA_TRACKING_GEO_STATUS` field mapping (lat/lon degE7, hdg **radians**, alt = drone AMSL − AGL,
  ACTIVE/IDLE), and how to see it arrive in Mission Planner.
- **deployment.md** — building the TensorRT `.engine` on the Orin (imgsz 1280, FP16), the systemd unit
  for autostart, log locations, and the "don't run heavy IO during a GPU job" caveat from uav-yolo-detection.
- **testing.md** — bench bring-up order, the MAVLink loopback helper, and the ground-truth accuracy method.

## Rollout

1. Scaffold project (`pyproject.toml`, package skeleton, `config.example.yaml`) + editable `target_gps_locate`.
2. Port the drone-agnostic core + its tests verbatim; keep them green.
3. `capture.py` dual-source + tests; `config.py` YAML + tests.
4. `detector.py` (.pt/.engine); `pipeline.py` + `app.py` wiring; optional `web.py`.
5. `calibrate/` tooling + tests.
6. Write the six docs.
7. Bench verify (file source + static telemetry, then MAVLink loopback); Orin engine + ground-truth at venue.
```

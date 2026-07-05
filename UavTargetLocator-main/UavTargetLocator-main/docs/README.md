# uav-target-locator

**uav-target-locator** is the onboard target-geolocation runtime for the 2026 總統盃無人機競賽
rig: a non-DJI drone carrying a **GoPro + NVIDIA Jetson Orin + ArduPilot flight controller**
(ground station: **Mission Planner**). It captures GoPro video over USB, runs an RT-DETR
`car`/`marker` detector, **confirms a red-X marker sitting on a car**, **geolocates the car**
via the vendored [`geolocate`](../src/uav_target_locator/geolocate/) algorithm, and **reports the single best
confirmed target back to Mission Planner over MAVLink `CAMERA_TRACKING_GEO_STATUS`**. Scoring
rewards recognition + geolocation accuracy (≤ 50 m → full credit — see
[`mavlink.md`](mavlink.md) for the geolocation assumptions behind that number).

This is the deployable, drone-agnostic core (ported and generalized from the DJI reference
project, `dji-control`, for GoPro/USB input, a Jetson Orin, and an ArduPilot MAVLink link).

## Pipeline

```
GoPro (USB) → capture → detect (RT-DETR) → confirm (marker-on-car) → track (sticky, N frames)
            → locate (geolocate + GoPro intrinsics) → MAVLink CAMERA_TRACKING_GEO_STATUS
```

Concretely: `capture.FrameSource` pulls the latest GoPro frame → `detector.Detector` runs
RT-DETR → `confirm.confirm_targets` keeps marker boxes sufficiently contained in a car box →
`tracker.TargetTracker` requires several consecutive confirmed frames before locking a target
(and stays locked through brief misses) → `locate.locate` turns the locked car's bounding box
plus drone telemetry and GoPro intrinsics into a GPS estimate via the vendored `geolocate` →
`mavlink_sink.MavlinkTargetSink` sends the best target as `CAMERA_TRACKING_GEO_STATUS` to
Mission Planner, rate-limited. An optional local FastAPI web view (MJPEG + `/detections` +
`/targets`) is available for bench monitoring — it is not a comms channel.

## Quickstart — dev box (no drone, no hardware)

Run against a video file or an RTSP source with fixed telemetry, to exercise the whole
pipeline without a Jetson or a flight controller:

```bash
cp config.example.yaml config.yaml
# edit config.yaml:
#   source: /path/to/test_clip.mp4      # or an rtsp:// URL
#   telemetry: static
#   static: {lat: 25.033964, lon: 121.564468, agl: 90.0, heading: 0.0}

PYTHONPATH=src /mnt/8tb_hdd2/johnson/uav-yolo-detection/.venv/bin/python -m uav_target_locator config.yaml
```

Then open `http://localhost:8010/` for the annotated live view, or poll
`http://localhost:8010/detections` and `http://localhost:8010/targets`.

Run the test suite the same way:

```bash
PYTHONPATH=src /mnt/8tb_hdd2/johnson/uav-yolo-detection/.venv/bin/python -m pytest tests/ -q
```

(87 tests as of this writing — ported core tests, plus capture/config/calibrate tests.)

## Quickstart — Jetson Orin (flight configuration)

On the Orin, `uav_target_locator` is installed as a package (`pip install -e .` from a venv),
so it can be launched either as a module or via the `uav-target-locator` console script:

```bash
python -m uav_target_locator /etc/uav-target-locator/config.yaml
# or, after `pip install -e .`:
uav-target-locator /etc/uav-target-locator/config.yaml
```

For the flight config: `source` points at the GoPro capture path (see
[`hardware.md`](hardware.md)), `model` points at a TensorRT `.engine` built on the Orin (see
[`deployment.md`](deployment.md)), `intrinsics_json` points at the GoPro calibration (see
[`calibration.md`](calibration.md)), and `telemetry: mavlink` with `mavlink_url` pointing at
the FC link (see [`mavlink.md`](mavlink.md)). For running it as a boot-time service, see
[`deployment.md`](deployment.md). For bring-up order and a no-fly MAVLink loopback check, see
[`testing.md`](testing.md).

## Other docs

| Doc | Covers |
|---|---|
| [`hardware.md`](hardware.md) | Both GoPro-over-USB paths (capture card vs. Webcam mode), Orin power/thermals, FC↔Orin link |
| [`calibration.md`](calibration.md) | Why + how to calibrate the GoPro (mandatory), Linear vs Wide/SuperView caveat |
| [`mavlink.md`](mavlink.md) | Orin↔FC↔Mission Planner routing, `CAMERA_TRACKING_GEO_STATUS` field mapping, geolocation assumptions |
| [`deployment.md`](deployment.md) | Building the TensorRT engine on the Orin, systemd unit, logs |
| [`testing.md`](testing.md) | Bench bring-up order: unit tests → file/RTSP smoke test → MAVLink loopback → ground-truth accuracy |
| [`gimbal.md`](gimbal.md) | Optional Tarot gimbal control: wiring, ArduPilot params, hold nadir, operator target-lock |

## Dependencies

- **`geolocate`** (`src/uav_target_locator/geolocate/`) — the core bbox→GPS geolocation
  algorithm (undistortion, camera geometry, ENU→GPS, error-radius estimation). It is
  **vendored** into this project; upstream reference is the sibling project
  `../drone-GPS-locate` (package `target_gps_locate`) — keep the vendored files
  line-comparable to upstream and sync algorithm fixes by diffing against that repo, rather
  than modifying the geolocation math ad hoc.
- **The RT-DETR detector weights** (`best.pt` / `best.engine`) come from the sibling project
  `../uav-yolo-detection`, which owns training and export. `config.example.yaml` points
  `model:` at `../uav-yolo-detection/runs/detect/rtdetr_v5/weights/best.pt` for the dev box;
  on the Orin, swap to a locally-built `.engine` (see [`deployment.md`](deployment.md)).

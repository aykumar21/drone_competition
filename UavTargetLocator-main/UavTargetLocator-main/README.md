# UAV Target Locator (`uav-target-locator`)

**2026 Presidential Cup Drone Competition – Onboard Target Geolocation System**

A real-time target detection and geolocation system designed for **non-DJI drones equipped with a GoPro camera, NVIDIA Jetson Orin, and ArduPilot flight controller**, with **Mission Planner** as the ground control station.

The system detects a **red X marker placed on a vehicle**, verifies the `marker-on-car` relationship, estimates the vehicle's GPS coordinates, and reports the single best target to Mission Planner via MAVLink `CAMERA_TRACKING_GEO_STATUS`.

**Competition scoring:** Full marks are awarded when the target is correctly recognized and the geolocation error is **≤ 50 m**.

## Pipeline

```text
GoPro (USB) → capture → detect (RT-DETR) → confirm (marker-on-car) → track (continuous N frames)
             → locate (geolocation + commanded gimbal angles + GoPro camera intrinsics)
             → MAVLink CAMERA_TRACKING_GEO_STATUS
```

- `capture.FrameSource` — Always retrieves the latest frame (discards outdated frames to prevent latency accumulation).
- `detector.Detector` — Uses RT-DETR to detect two classes: `car` and `marker`.
- `confirm.confirm_targets` — Verifies that the marker bounding box is sufficiently contained within the car bounding box.
- `tracker.TargetTracker` — Locks onto a target only after confirmation across multiple consecutive frames. Maintains the lock even if the target is temporarily lost.
- `locate.locate` — Estimates the target vehicle's GPS coordinates using the vehicle bounding box, drone telemetry, camera intrinsics, and commanded gimbal angles. The algorithm is vendored in `geolocate/`, with `../drone-GPS-locate` as the upstream reference.
- `mavlink_sink.MavlinkTargetSink` — Reports only the single best target at a controlled transmission rate. When no target is available, it reports `IDLE` instead of stopping transmission.

## Quick Start — Development Machine (Without Hardware)

Run the complete pipeline using a video file and static telemetry. No Jetson, camera, or flight controller is required.

```bash
cp config.example.yaml config.yaml

# Edit config.yaml:
#   source: /path/to/test_clip.mp4      # or rtsp:// stream
#   telemetry: static

PYTHONPATH=src python -m uav_target_locator config.yaml
```

Open `http://localhost:8010/` to view the real-time annotated video, or poll the `/detections` and `/targets` endpoints.

Run tests (completely offline; no camera, flight controller, or network required):

```bash
python -m pytest tests/ -q
```

## Deployment — Jetson Orin (Flight Configuration)

```bash
pip install -e .
uav-target-locator /etc/uav-target-locator/config.yaml
```

Key flight configuration requirements:

- `model:` — Must point to a TensorRT `.engine` file **compiled directly on the Jetson Orin**. TensorRT engines are hardware- and software-version-dependent and cannot be copied from another machine.
- `intrinsics_json:` — Must point to the GoPro camera calibration file. GoPro cameras introduce significant barrel distortion, so **camera calibration is mandatory**. Use `calibrate/` to generate the calibration file.
- `telemetry: mavlink` + `mavlink_url:` — Configure the flight controller connection using either a direct serial connection or MAVLink-router UDP forwarding.

See [`docs/deployment.md`](docs/deployment.md) for the systemd automatic startup configuration and TensorRT engine compilation procedure.

## Web Monitoring Interface (For Bench Debugging, Not a Communication Channel)

| Endpoint | Purpose |
|---|---|
| `GET /` | Real-time annotated video stream (MJPEG) |
| `GET /detections` | All raw detection bounding boxes, including GPS estimates |
| `GET /targets` | Targets that have passed confirmation and tracking (`marker-on-car`) |
| `POST /gimbal/nadir` | Releases the ROI lock and returns the gimbal to its scanning angle (default: nadir) |
| `POST /gimbal/lock/{track_id}` | Locks the gimbal onto a specified target (ROI) |

The official output channel is MAVLink.

**Important:** Geolocation is invalid while the gimbal is locked onto an ROI target. During this period, the system reports `IDLE` instead of transmitting potentially incorrect coordinates.

## Documentation

| Document | Description |
|---|---|
| [`docs/README.md`](docs/README.md) | Complete project overview and quick-start guide |
| [`docs/hardware.md`](docs/hardware.md) | Two GoPro USB capture methods, Jetson Orin power and thermal management, and flight controller ↔ Orin connectivity |
| [`docs/calibration.md`](docs/calibration.md) | GoPro camera calibration (mandatory), and considerations for Linear vs. Wide/SuperView modes |
| [`docs/mavlink.md`](docs/mavlink.md) | MAVLink routing, `CAMERA_TRACKING_GEO_STATUS` field mapping, and geolocation assumptions |
| [`docs/deployment.md`](docs/deployment.md) | TensorRT engine compilation on Orin, systemd service configuration, and logging |
| [`docs/testing.md`](docs/testing.md) | Bench validation sequence: unit tests → video smoke tests → MAVLink loopback → real-world accuracy validation |
| [`docs/gimbal.md`](docs/gimbal.md) | Tarot T-3D VI gimbal: wiring, ArduPilot parameters, nadir stabilization, and target tracking |

## Related Companion Projects (Not Included in This Repository)

- **`drone-GPS-locate`** (local path: `../drone-GPS-locate`) — The upstream reference implementation for the bounding-box-to-GPS geolocation algorithm. The algorithm has already been vendored into this project under `src/uav_target_locator/geolocate/` and is no longer installed as a separate package. Any algorithm improvements should first be developed in that repository and then synchronized into this project through a diff.
- **`uav-yolo-detection`** (local path: `../uav-yolo-detection`) — Responsible for RT-DETR model training and export. Provides model weights (`best.pt` for development machines; the `.engine` file must be compiled separately on the Jetson Orin).

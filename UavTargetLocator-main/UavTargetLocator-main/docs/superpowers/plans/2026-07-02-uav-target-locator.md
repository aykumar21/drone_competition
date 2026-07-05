# uav-target-locator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A self-contained onboard runtime (GoPro + Jetson Orin + ArduPilot/Mission Planner) that captures GoPro video, detects and confirms a marker-on-car target, geolocates the car via `target_gps_locate`, and reports the best target to Mission Planner over MAVLink `CAMERA_TRACKING_GEO_STATUS`.

**Architecture:** Port the reviewed drone-agnostic core from `dji-control` verbatim (its src modules use only relative imports, so porting is a file copy), add a source-agnostic GoPro capture layer, a YAML config, a generalized pipeline/app, and GoPro calibration tooling. Reuse `target_gps_locate` unchanged.

**Tech Stack:** Python 3.10+, OpenCV, ultralytics RT-DETR (`.pt`/`.engine`), pymavlink (`common` v20), PyYAML, FastAPI/uvicorn (optional bench view), `target_gps_locate`.

## Global Constraints

- Project root: `/mnt/8tb_hdd2/johnson/uav-target-locator`. Package: `uav_target_locator` under `src/`.
- Python interpreter for ALL commands (reuse the shared venv; it already has ultralytics/opencv/pymavlink/pyyaml/fastapi/target_gps_locate): `P=/mnt/8tb_hdd2/johnson/uav-yolo-detection/.venv/bin/python`
- Run tests from the project root: `PYTHONPATH=src $P -m pytest <path> -q`
- Source of truth for ported modules: `/mnt/8tb_hdd2/johnson/dji-control/src/dji_control/<name>.py`. These use ONLY relative imports + `target_gps_locate`, so they copy verbatim with NO edits. Their tests use `dji_control.*` absolute imports and must be namespace-renamed with `sed 's/dji_control/uav_target_locator/g'`.
- Do NOT modify `target_gps_locate` or `dji-control`.
- Ported modules must keep their ported tests green (identical behavior).
- `Detection` fields (in `detector.py`): `x1, y1, x2, y2, conf, cls_id, name`; class names `"car"`, `"marker"`.
- `Settings` attribute names (Task 6) MUST match what the ported `telemetry.build_telemetry` and `app.build` read: `telemetry_source, mavlink_url, telemetry_timeout_s, static_lat, static_lon, static_agl, static_heading, model_path, device, device_arg, conf, imgsz, intrinsics_json, hfov_deg, min_containment, min_marker_conf, min_car_conf, confirm_frames, track_max_misses, target_mavlink, target_send_hz, source, jpeg_quality, web_enabled, web_host, web_port`.
- MAVLink field units (verified): lat/lon degE7, `hdg` RADIANS, alt metres; enum IDLE=0, ACTIVE=1.

---

### Task 1: Project scaffold

**Files:**
- Create: `pyproject.toml`, `src/uav_target_locator/__init__.py`, `tests/test_smoke.py`

**Interfaces:**
- Produces: an importable `uav_target_locator` package and a working pytest setup.

- [ ] **Step 1: Write the failing test**

Create `tests/test_smoke.py`:
```python
def test_package_imports():
    import uav_target_locator
    assert uav_target_locator.__name__ == "uav_target_locator"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /mnt/8tb_hdd2/johnson/uav-target-locator && PYTHONPATH=src $P -m pytest tests/test_smoke.py -q`
Expected: FAIL (`ModuleNotFoundError: No module named 'uav_target_locator'`).

- [ ] **Step 3: Write minimal implementation**

Create `src/uav_target_locator/__init__.py`:
```python
"""Onboard target geolocation for GoPro + Jetson Orin + ArduPilot."""
__version__ = "0.1.0"
```

Create `pyproject.toml`:
```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "uav-target-locator"
version = "0.1.0"
description = "Onboard target geolocation: GoPro + Jetson Orin + ArduPilot; confirm marker-on-car and report GPS to Mission Planner over MAVLink."
readme = "docs/README.md"
requires-python = ">=3.10"
dependencies = [
  "ultralytics>=8.3.0",
  "opencv-python>=4.9.0",
  "numpy>=1.26",
  "pymavlink>=2.4",
  "pyyaml>=6.0",
  "fastapi>=0.110",
  "uvicorn[standard]>=0.29",
  "target-gps-locate",
]

[project.scripts]
uav-target-locator = "uav_target_locator.app:main"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src", "."]   # "." so the top-level calibrate/ package imports in tests
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /mnt/8tb_hdd2/johnson/uav-target-locator && PYTHONPATH=src $P -m pytest tests/test_smoke.py -q`
Expected: PASS (1 passed).

- [ ] **Step 5: Commit**

```bash
cd /mnt/8tb_hdd2/johnson/uav-target-locator
git add pyproject.toml src/uav_target_locator/__init__.py tests/test_smoke.py
git commit -m "feat: scaffold uav-target-locator package"
```

---

### Task 2: Port detection + confirm + tracker

**Files:**
- Create (copy): `src/uav_target_locator/detector.py`, `confirm.py`, `tracker.py`
- Create (port): `tests/test_confirm.py`, `tests/test_tracker.py`

**Interfaces:**
- Produces: `Detection(x1,y1,x2,y2,conf,cls_id,name)` and `Detector` (`detector.py`); `containment`, `ConfirmedTarget`, `confirm_targets(...)` (`confirm.py`); `Track`, `TargetTracker`, `pick_best` (`tracker.py`) — identical signatures to the dji-control originals.

- [ ] **Step 1: Copy the source modules verbatim (relative imports need no change)**

```bash
cd /mnt/8tb_hdd2/johnson/uav-target-locator
D=/mnt/8tb_hdd2/johnson/dji-control/src/dji_control
cp "$D/detector.py" "$D/confirm.py" "$D/tracker.py" src/uav_target_locator/
```

- [ ] **Step 2: Port the tests (namespace rename)**

```bash
cd /mnt/8tb_hdd2/johnson/uav-target-locator
T=/mnt/8tb_hdd2/johnson/dji-control/tests
sed 's/dji_control/uav_target_locator/g' "$T/test_confirm.py" > tests/test_confirm.py
sed 's/dji_control/uav_target_locator/g' "$T/test_tracker.py" > tests/test_tracker.py
```

- [ ] **Step 3: Run the ported tests**

Run: `cd /mnt/8tb_hdd2/johnson/uav-target-locator && PYTHONPATH=src $P -m pytest tests/test_confirm.py tests/test_tracker.py -q`
Expected: PASS (8 confirm + 7 tracker = 15 passed). If any fail, STOP — the port is not faithful.

- [ ] **Step 4: Commit**

```bash
cd /mnt/8tb_hdd2/johnson/uav-target-locator
git add src/uav_target_locator/detector.py src/uav_target_locator/confirm.py src/uav_target_locator/tracker.py tests/test_confirm.py tests/test_tracker.py
git commit -m "feat: port detector, confirm, tracker from dji-control"
```

---

### Task 3: Port intrinsics + locate + overlay

**Files:**
- Create (copy): `src/uav_target_locator/intrinsics.py`, `locate.py`, `overlay.py`
- Create (port): `tests/test_overlay.py`

**Interfaces:**
- Consumes: `Detection`, `Track` (Task 2).
- Produces: `intrinsics_from_fov(width,height,hfov_deg)`, `load_intrinsics_json(path)` (`intrinsics.py`); `locate(det,width,height,telemetry,intrinsics)->LocationEstimate|None` (`locate.py`); `draw_detections`, `draw_targets`, `draw_status` (`overlay.py`).

- [ ] **Step 1: Copy the source modules verbatim**

```bash
cd /mnt/8tb_hdd2/johnson/uav-target-locator
D=/mnt/8tb_hdd2/johnson/dji-control/src/dji_control
cp "$D/intrinsics.py" "$D/locate.py" "$D/overlay.py" src/uav_target_locator/
```

- [ ] **Step 2: Port the overlay test**

```bash
cd /mnt/8tb_hdd2/johnson/uav-target-locator
sed 's/dji_control/uav_target_locator/g' /mnt/8tb_hdd2/johnson/dji-control/tests/test_overlay.py > tests/test_overlay.py
```

- [ ] **Step 3: Run the ported test (intrinsics/locate are exercised further in Task 4 and Task 7)**

Run: `cd /mnt/8tb_hdd2/johnson/uav-target-locator && PYTHONPATH=src $P -m pytest tests/test_overlay.py -q`
Expected: PASS (1 passed).

- [ ] **Step 4: Commit**

```bash
cd /mnt/8tb_hdd2/johnson/uav-target-locator
git add src/uav_target_locator/intrinsics.py src/uav_target_locator/locate.py src/uav_target_locator/overlay.py tests/test_overlay.py
git commit -m "feat: port intrinsics, locate, overlay from dji-control"
```

---

### Task 4: Port the MAVLink stack (link + telemetry + sink)

**Files:**
- Create (copy): `src/uav_target_locator/mavlink_link.py`, `telemetry.py`, `mavlink_sink.py`
- Create (port): `tests/test_gps.py`, `tests/test_mavlink_link.py`, `tests/test_mavlink_sink.py`

**Interfaces:**
- Consumes: `Detection` (Task 2), `intrinsics_from_fov`/`locate` (Task 3).
- Produces: `telemetry_from_gpi`, `MavlinkLink` (`mavlink_link.py`); `StaticTelemetryProvider`, `MavlinkTelemetryProvider`, `TelemetryProvider`, `build_telemetry(settings)->(provider,link)` (`telemetry.py`); `geo_status_kwargs`, `MavlinkTargetSink` (`mavlink_sink.py`).

- [ ] **Step 1: Copy the source modules verbatim**

```bash
cd /mnt/8tb_hdd2/johnson/uav-target-locator
D=/mnt/8tb_hdd2/johnson/dji-control/src/dji_control
cp "$D/mavlink_link.py" "$D/telemetry.py" "$D/mavlink_sink.py" src/uav_target_locator/
```

- [ ] **Step 2: Port the tests**

```bash
cd /mnt/8tb_hdd2/johnson/uav-target-locator
T=/mnt/8tb_hdd2/johnson/dji-control/tests
sed 's/dji_control/uav_target_locator/g' "$T/test_gps.py"          > tests/test_gps.py
sed 's/dji_control/uav_target_locator/g' "$T/test_mavlink_link.py" > tests/test_mavlink_link.py
sed 's/dji_control/uav_target_locator/g' "$T/test_mavlink_sink.py" > tests/test_mavlink_sink.py
```

- [ ] **Step 3: Run the ported tests**

Run: `cd /mnt/8tb_hdd2/johnson/uav-target-locator && PYTHONPATH=src $P -m pytest tests/test_gps.py tests/test_mavlink_link.py tests/test_mavlink_sink.py -q`
Expected: PASS (test_gps 4 + mavlink_link 5 + mavlink_sink 4 = 13 passed).

- [ ] **Step 4: Run the WHOLE suite so far**

Run: `cd /mnt/8tb_hdd2/johnson/uav-target-locator && PYTHONPATH=src $P -m pytest tests/ -q`
Expected: PASS (smoke 1 + confirm 8 + tracker 7 + overlay 1 + gps 4 + link 5 + sink 4 = 30 passed).

- [ ] **Step 5: Commit**

```bash
cd /mnt/8tb_hdd2/johnson/uav-target-locator
git add src/uav_target_locator/mavlink_link.py src/uav_target_locator/telemetry.py src/uav_target_locator/mavlink_sink.py tests/test_gps.py tests/test_mavlink_link.py tests/test_mavlink_sink.py
git commit -m "feat: port MAVLink link, telemetry, and target sink from dji-control"
```

---

### Task 5: Source-agnostic capture (`capture.py`)

**Files:**
- Create: `src/uav_target_locator/capture.py`
- Test: `tests/test_capture.py`

**Interfaces:**
- Produces: `FrameSource(source, reconnect_max=5.0)` with `start()`, `stop()`, `read()->ndarray|None`, `connected` property; and `_select_backend(source)->(opencv_source, backend_flag)`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_capture.py`:
```python
import cv2

from uav_target_locator.capture import FrameSource, _select_backend


def test_backend_int_device_is_v4l2():
    assert _select_backend(0) == (0, cv2.CAP_V4L2)


def test_backend_digit_string_is_v4l2_device():
    assert _select_backend("1") == (1, cv2.CAP_V4L2)


def test_backend_dev_video_path_is_v4l2():
    assert _select_backend("/dev/video2") == ("/dev/video2", cv2.CAP_V4L2)


def test_backend_rtsp_url_is_ffmpeg():
    assert _select_backend("rtsp://127.0.0.1:8554/live") == ("rtsp://127.0.0.1:8554/live", cv2.CAP_FFMPEG)


def test_backend_udp_url_is_ffmpeg():
    assert _select_backend("udp://172.29.100.51:8554") == ("udp://172.29.100.51:8554", cv2.CAP_FFMPEG)


def test_backend_gstreamer_pipeline_is_gstreamer():
    pipe = "v4l2src device=/dev/video0 ! videoconvert ! appsink"
    assert _select_backend(pipe) == (pipe, cv2.CAP_GSTREAMER)


def test_read_returns_none_before_connect():
    fs = FrameSource("rtsp://127.0.0.1:9/none")   # nothing there
    assert fs.read() is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /mnt/8tb_hdd2/johnson/uav-target-locator && PYTHONPATH=src $P -m pytest tests/test_capture.py -q`
Expected: FAIL (`ModuleNotFoundError: No module named 'uav_target_locator.capture'`).

- [ ] **Step 3: Write minimal implementation**

Create `src/uav_target_locator/capture.py`:
```python
"""Latest-frame-only capture with auto-reconnect. Source-agnostic:

- an int / "N" / "/dev/videoN" V4L2 device (HDMI->USB capture card), or
- a stream URL (rtsp://, udp://, http://) / file path via FFmpeg, or
- a GStreamer pipeline string (contains "!").

A background thread continuously drains the capture and keeps ONLY the newest
frame, so the pipeline always processes the freshest image and never accumulates
latency. read() returns None until a frame is available; the reader auto-reconnects
with exponential backoff and never raises into the consumer.
"""

from __future__ import annotations

import os
import threading
import time

import cv2

# FFmpeg: TCP transport + small buffers -> lower latency for RTSP/UDP.
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;500000",
)


def _select_backend(source):
    """Map a source to (opencv_source, cv2 backend flag)."""
    if isinstance(source, int):
        return source, cv2.CAP_V4L2
    s = str(source)
    if s.isdigit():
        return int(s), cv2.CAP_V4L2
    if s.startswith("/dev/video"):
        return s, cv2.CAP_V4L2
    if "!" in s:                       # GStreamer pipeline
        return s, cv2.CAP_GSTREAMER
    return s, cv2.CAP_FFMPEG           # rtsp:// udp:// http:// or a file path


class FrameSource:
    def __init__(self, source, reconnect_max: float = 5.0):
        self._source = source
        self._reconnect_max = reconnect_max
        self._lock = threading.Lock()
        self._frame = None
        self._connected = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._announced_waiting = False

    def start(self) -> "FrameSource":
        self._thread = threading.Thread(target=self._run, name="frame-source", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def read(self):
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    @property
    def connected(self) -> bool:
        return self._connected

    def _open(self):
        src, backend = _select_backend(self._source)
        cap = cv2.VideoCapture(src, backend)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    def _log(self, msg: str) -> None:
        print(f"[capture] {msg}", flush=True)

    def _run(self) -> None:
        backoff = 0.5
        while not self._stop.is_set():
            cap = self._open()
            if not cap.isOpened():
                self._connected = False
                if not self._announced_waiting:
                    self._log(f"waiting for source {self._source} ...")
                    self._announced_waiting = True
                time.sleep(backoff)
                backoff = min(self._reconnect_max, backoff * 2)
                continue

            backoff = 0.5
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if not self._connected:
                    self._log("source connected")
                    self._announced_waiting = False
                self._connected = True
                with self._lock:
                    self._frame = frame
            cap.release()
            if self._connected:
                self._log("source lost, reconnecting ...")
            self._connected = False
            time.sleep(0.2)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /mnt/8tb_hdd2/johnson/uav-target-locator && PYTHONPATH=src $P -m pytest tests/test_capture.py -q`
Expected: PASS (7 passed).

- [ ] **Step 5: Commit**

```bash
cd /mnt/8tb_hdd2/johnson/uav-target-locator
git add src/uav_target_locator/capture.py tests/test_capture.py
git commit -m "feat: add source-agnostic FrameSource (V4L2 device / stream URL / GStreamer)"
```

---

### Task 6: YAML config (`config.py` + `config.example.yaml`)

**Files:**
- Create: `src/uav_target_locator/config.py`, `config.example.yaml`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `Settings` (frozen dataclass with the attribute names listed in Global Constraints) and `load_settings(path="config.yaml")->Settings`. `Settings.device_arg` returns `"cpu"` or `int(device)`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_config.py`:
```python
import os
import textwrap

from uav_target_locator.config import load_settings

YAML = textwrap.dedent("""
    source: /dev/video0
    model: /models/best.pt
    device: "0"
    conf: 0.3
    imgsz: 1280
    intrinsics_json: gopro.json
    hfov_deg: null
    camera_to_body_yaw_offset_deg: 0.0
    telemetry: mavlink
    mavlink_url: /dev/ttyTHS0,57600
    telemetry_timeout_s: 3.0
    static: {lat: 25.0, lon: 121.0, agl: 90.0, heading: 0.0}
    confirm: {min_containment: 0.8, min_marker_conf: 0.3, min_car_conf: 0.25}
    track: {confirm_frames: 3, max_misses: 5}
    target_mavlink: true
    target_send_hz: 2.0
    web: {enabled: true, host: 0.0.0.0, port: 8010, jpeg_quality: 80}
""")


def _write(tmp_path, text):
    p = tmp_path / "config.yaml"
    p.write_text(text)
    return str(p)


def test_loads_yaml_values(tmp_path):
    s = load_settings(_write(tmp_path, YAML))
    assert s.source == "/dev/video0"
    assert s.model_path == "/models/best.pt"
    assert s.imgsz == 1280
    assert s.intrinsics_json == "gopro.json"
    assert s.hfov_deg is None
    assert s.telemetry_source == "mavlink"
    assert s.mavlink_url == "/dev/ttyTHS0,57600"
    assert s.static_lat == 25.0 and s.static_agl == 90.0
    assert s.min_containment == 0.8 and s.min_car_conf == 0.25
    assert s.confirm_frames == 3 and s.track_max_misses == 5
    assert s.target_mavlink is True and s.target_send_hz == 2.0
    assert s.web_enabled is True and s.web_port == 8010
    assert s.device_arg == 0


def test_env_overrides_win(tmp_path):
    cfg = _write(tmp_path, YAML)
    os.environ["UAV_SOURCE"] = "2"
    os.environ["UAV_MAVLINK_URL"] = "udpin:0.0.0.0:14550"
    try:
        s = load_settings(cfg)
        assert s.source == "2"
        assert s.mavlink_url == "udpin:0.0.0.0:14550"
    finally:
        del os.environ["UAV_SOURCE"]
        del os.environ["UAV_MAVLINK_URL"]


def test_missing_file_uses_defaults(tmp_path):
    s = load_settings(str(tmp_path / "nope.yaml"))
    assert s.telemetry_source == "none"
    assert s.imgsz == 1280
    assert s.device_arg == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /mnt/8tb_hdd2/johnson/uav-target-locator && PYTHONPATH=src $P -m pytest tests/test_config.py -q`
Expected: FAIL (`ModuleNotFoundError: No module named 'uav_target_locator.config'`).

- [ ] **Step 3: Write minimal implementation**

Create `src/uav_target_locator/config.py`:
```python
"""Load config.yaml into a Settings object, with a curated set of environment-variable
overrides so a deployed Orin service can be tweaked without editing files. Attribute
names match what the ported telemetry/pipeline/app expect."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Settings:
    source: object
    model_path: str
    device: str
    conf: float
    imgsz: int
    intrinsics_json: str
    hfov_deg: float | None
    camera_to_body_yaw_offset_deg: float
    telemetry_source: str
    mavlink_url: str
    telemetry_timeout_s: float
    static_lat: float
    static_lon: float
    static_agl: float
    static_heading: float
    min_containment: float
    min_marker_conf: float
    min_car_conf: float
    confirm_frames: int
    track_max_misses: int
    target_mavlink: bool
    target_send_hz: float
    jpeg_quality: int
    web_enabled: bool
    web_host: str
    web_port: int

    @property
    def device_arg(self):
        return self.device if self.device == "cpu" else int(self.device)


def _get(data: dict, path, default):
    cur = data
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur if cur is not None else default


def load_settings(path: str = "config.yaml") -> Settings:
    data: dict = {}
    p = Path(path)
    if p.exists():
        data = yaml.safe_load(p.read_text()) or {}

    source = _get(data, ["source"], 0)
    model = _get(data, ["model"], "")
    mavlink_url = _get(data, ["mavlink_url"], "udpin:0.0.0.0:14550")
    intrinsics_json = _get(data, ["intrinsics_json"], "")
    device = str(_get(data, ["device"], "0"))
    telemetry = _get(data, ["telemetry"], "none")

    # Curated environment overrides (deployment knobs).
    source = os.environ.get("UAV_SOURCE", source)
    model = os.environ.get("UAV_MODEL", model)
    mavlink_url = os.environ.get("UAV_MAVLINK_URL", mavlink_url)
    intrinsics_json = os.environ.get("UAV_INTRINSICS", intrinsics_json)
    device = os.environ.get("UAV_DEVICE", device)
    telemetry = os.environ.get("UAV_TELEMETRY", telemetry)

    hfov = _get(data, ["hfov_deg"], None)
    return Settings(
        source=source,
        model_path=model,
        device=device,
        conf=float(_get(data, ["conf"], 0.25)),
        imgsz=int(_get(data, ["imgsz"], 1280)),
        intrinsics_json=intrinsics_json,
        hfov_deg=None if hfov is None else float(hfov),
        camera_to_body_yaw_offset_deg=float(_get(data, ["camera_to_body_yaw_offset_deg"], 0.0)),
        telemetry_source=telemetry,
        mavlink_url=mavlink_url,
        telemetry_timeout_s=float(_get(data, ["telemetry_timeout_s"], 3.0)),
        static_lat=float(_get(data, ["static", "lat"], 25.033964)),
        static_lon=float(_get(data, ["static", "lon"], 121.564468)),
        static_agl=float(_get(data, ["static", "agl"], 90.0)),
        static_heading=float(_get(data, ["static", "heading"], 0.0)),
        min_containment=float(_get(data, ["confirm", "min_containment"], 0.80)),
        min_marker_conf=float(_get(data, ["confirm", "min_marker_conf"], 0.30)),
        min_car_conf=float(_get(data, ["confirm", "min_car_conf"], 0.25)),
        confirm_frames=int(_get(data, ["track", "confirm_frames"], 3)),
        track_max_misses=int(_get(data, ["track", "max_misses"], 5)),
        target_mavlink=bool(_get(data, ["target_mavlink"], True)),
        target_send_hz=float(_get(data, ["target_send_hz"], 2.0)),
        jpeg_quality=int(_get(data, ["web", "jpeg_quality"], 80)),
        web_enabled=bool(_get(data, ["web", "enabled"], True)),
        web_host=str(_get(data, ["web", "host"], "0.0.0.0")),
        web_port=int(_get(data, ["web", "port"], 8010)),
    )
```

Create `config.example.yaml`:
```yaml
# uav-target-locator configuration. Copy to config.yaml and edit for your rig.

# Video source: V4L2 device (int index or /dev/videoN, e.g. an HDMI->USB capture card),
# a stream URL (rtsp://, udp:// from GoPro Webcam mode), or a GStreamer pipeline (contains "!").
source: 0

model: /mnt/8tb_hdd2/johnson/uav-yolo-detection/runs/detect/rtdetr_v5/weights/best.pt   # .pt (dev) or .engine (Orin)
device: "0"            # CUDA index, or "cpu"
conf: 0.25
imgsz: 1280            # keep high: the marker is a small object

# GoPro calibration is REQUIRED (large barrel distortion). Produce with calibrate/.
intrinsics_json: gopro_intrinsics.json
hfov_deg: null         # coarse pinhole fallback ONLY if intrinsics_json is empty (discouraged for GoPro)
camera_to_body_yaw_offset_deg: 0.0   # GoPro yaw mounting offset vs the airframe nose

telemetry: mavlink     # none | static | mavlink
mavlink_url: /dev/ttyTHS0,57600   # ArduPilot serial on the Orin, or udpin:0.0.0.0:14550 via mavlink-router
telemetry_timeout_s: 3.0
static: {lat: 25.033964, lon: 121.564468, agl: 90.0, heading: 0.0}   # bench-only

confirm: {min_containment: 0.80, min_marker_conf: 0.30, min_car_conf: 0.25}
track: {confirm_frames: 3, max_misses: 5}

target_mavlink: true
target_send_hz: 2.0

web: {enabled: true, host: 0.0.0.0, port: 8010, jpeg_quality: 80}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /mnt/8tb_hdd2/johnson/uav-target-locator && PYTHONPATH=src $P -m pytest tests/test_config.py -q`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
cd /mnt/8tb_hdd2/johnson/uav-target-locator
git add src/uav_target_locator/config.py config.example.yaml tests/test_config.py
git commit -m "feat: add YAML config with env overrides"
```

---

### Task 7: Pipeline (port + adapt stream→capture)

**Files:**
- Create (adapt from copy): `src/uav_target_locator/pipeline.py`
- Create (port): `tests/test_pipeline_targets.py`

**Interfaces:**
- Consumes: `confirm_targets`, `TargetTracker`/`pick_best`, `locate`, `draw_detections`/`draw_status`/`draw_targets`, `intrinsics_from_fov`/`load_intrinsics_json`, `TelemetryProvider`, `MavlinkTargetSink.send_best`, and `FrameSource` (Task 5).
- Produces: `Pipeline(reader, detector, jpeg_quality=80, telemetry=None, hfov_deg=82.1, intrinsics_json="", tracker=None, sink=None, amsl_fn=None, min_containment=0.80, min_marker_conf=0.30, min_car_conf=0.25)` with `start`, `stop`, `latest_jpeg`, `latest_detections`, `latest_targets`, `_process(frame)`.

- [ ] **Step 1: Copy the pipeline and retarget the capture import**

```bash
cd /mnt/8tb_hdd2/johnson/uav-target-locator
cp /mnt/8tb_hdd2/johnson/dji-control/src/dji_control/pipeline.py src/uav_target_locator/pipeline.py
# StreamReader -> FrameSource (the reader is only used via .read(); FrameSource matches):
sed -i 's/from \.stream import StreamReader/from .capture import FrameSource/' src/uav_target_locator/pipeline.py
sed -i 's/reader: StreamReader/reader: FrameSource/' src/uav_target_locator/pipeline.py
```

- [ ] **Step 2: Verify no stale references remain**

Run: `cd /mnt/8tb_hdd2/johnson/uav-target-locator && grep -n "StreamReader\|dji_control\|\.stream" src/uav_target_locator/pipeline.py`
Expected: NO output (all references retargeted).

- [ ] **Step 3: Port the pipeline test**

```bash
cd /mnt/8tb_hdd2/johnson/uav-target-locator
sed 's/dji_control/uav_target_locator/g' /mnt/8tb_hdd2/johnson/dji-control/tests/test_pipeline_targets.py > tests/test_pipeline_targets.py
```

- [ ] **Step 4: Run the ported test**

Run: `cd /mnt/8tb_hdd2/johnson/uav-target-locator && PYTHONPATH=src $P -m pytest tests/test_pipeline_targets.py -q`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
cd /mnt/8tb_hdd2/johnson/uav-target-locator
git add src/uav_target_locator/pipeline.py tests/test_pipeline_targets.py
git commit -m "feat: port pipeline (stream->capture) confirming+geolocating targets"
```

---

### Task 8: Web view (port) + app wiring (`app.py`)

**Files:**
- Create (copy): `src/uav_target_locator/web.py`
- Create: `src/uav_target_locator/app.py`, `src/uav_target_locator/__main__.py`
- Create (port): `tests/test_web_targets.py`
- Test: `tests/test_app_import.py`

**Interfaces:**
- Consumes: everything above.
- Produces: `create_app(pipeline)` (web.py); `build(config_path="config.yaml")->(Settings, Pipeline)` and `main(config_path="config.yaml")` (app.py).

- [ ] **Step 1: Copy the web module verbatim and port its test**

```bash
cd /mnt/8tb_hdd2/johnson/uav-target-locator
cp /mnt/8tb_hdd2/johnson/dji-control/src/dji_control/web.py src/uav_target_locator/web.py
sed 's/dji_control/uav_target_locator/g' /mnt/8tb_hdd2/johnson/dji-control/tests/test_web_targets.py > tests/test_web_targets.py
```

- [ ] **Step 2: Write the app-import test (fails until app.py exists)**

Create `tests/test_app_import.py`:
```python
def test_app_module_imports():
    import uav_target_locator.app as app
    assert hasattr(app, "build")
    assert hasattr(app, "main")
```

- [ ] **Step 3: Run tests to verify current state**

Run: `cd /mnt/8tb_hdd2/johnson/uav-target-locator && PYTHONPATH=src $P -m pytest tests/test_web_targets.py tests/test_app_import.py -q`
Expected: `test_web_targets` PASS (1), `test_app_import` FAIL (`No module named 'uav_target_locator.app'`).

- [ ] **Step 4: Write `app.py` and `__main__.py`**

Create `src/uav_target_locator/app.py`:
```python
"""Entry point: config -> capture -> detector -> pipeline -> (optional web). Runs on the
Jetson Orin (or a dev box). Video from a GoPro (USB capture card or Webcam-mode stream),
telemetry + target report over MAVLink to Mission Planner."""

from __future__ import annotations

import time

import uvicorn

from .capture import FrameSource
from .config import load_settings
from .detector import Detector
from .mavlink_sink import MavlinkTargetSink
from .pipeline import Pipeline
from .telemetry import build_telemetry
from .tracker import TargetTracker
from .web import create_app


def build(config_path: str = "config.yaml"):
    s = load_settings(config_path)
    print(f"[locator] model={s.model_path}")
    print(f"[locator] source={s.source}  device={s.device}")
    print(f"[locator] telemetry={s.telemetry_source}  intrinsics={s.intrinsics_json or '(fov fallback)'}")

    detector = Detector(s.model_path, device=s.device_arg, conf=s.conf, imgsz=s.imgsz)
    reader = FrameSource(s.source).start()

    telemetry, link = build_telemetry(s)
    if telemetry is not None:
        telemetry.start()

    sink = None
    amsl_fn = None
    if link is not None and s.target_mavlink:
        sink = MavlinkTargetSink(link, send_hz=s.target_send_hz)
        amsl_fn = link.latest_amsl_m
        print(f"[locator] target report: MAVLink CAMERA_TRACKING_GEO_STATUS @ {s.target_send_hz} Hz")

    tracker = TargetTracker(n_frames=s.confirm_frames, max_misses=s.track_max_misses)

    pipeline = Pipeline(
        reader, detector,
        jpeg_quality=s.jpeg_quality,
        telemetry=telemetry,
        hfov_deg=s.hfov_deg if s.hfov_deg is not None else 82.1,
        intrinsics_json=s.intrinsics_json,
        tracker=tracker,
        sink=sink,
        amsl_fn=amsl_fn,
        min_containment=s.min_containment,
        min_marker_conf=s.min_marker_conf,
        min_car_conf=s.min_car_conf,
    ).start()
    return s, pipeline


def main(config_path: str = "config.yaml") -> None:
    s, pipeline = build(config_path)
    if s.web_enabled:
        app = create_app(pipeline)
        print(f"[locator] bench view at http://<orin-ip>:{s.web_port}")
        uvicorn.run(app, host=s.web_host, port=s.web_port, log_level="info")
    else:
        print("[locator] running headless (web disabled). Ctrl+C to stop.")
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            pipeline.stop()
```

Create `src/uav_target_locator/__main__.py`:
```python
import sys

from .app import main

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "config.yaml")
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd /mnt/8tb_hdd2/johnson/uav-target-locator && PYTHONPATH=src $P -m pytest tests/test_web_targets.py tests/test_app_import.py -q`
Expected: PASS (2 passed). (`import uav_target_locator.app` loads uvicorn/ultralytics but does not construct a model.)

- [ ] **Step 6: Full suite**

Run: `cd /mnt/8tb_hdd2/johnson/uav-target-locator && PYTHONPATH=src $P -m pytest tests/ -q`
Expected: PASS (30 from Task 4 + capture 7 + config 3 + pipeline 2 + web 1 + app 1 = 44 passed).

- [ ] **Step 7: Commit**

```bash
cd /mnt/8tb_hdd2/johnson/uav-target-locator
git add src/uav_target_locator/web.py src/uav_target_locator/app.py src/uav_target_locator/__main__.py tests/test_web_targets.py tests/test_app_import.py
git commit -m "feat: port web view and wire config-driven app entry point"
```

---

### Task 9: GoPro calibration tooling (`calibrate/`)

**Files:**
- Create: `calibrate/calibrate.py`, `calibrate/capture_chessboard.py`
- Test: `tests/test_calibrate.py`

**Interfaces:**
- Produces: `to_intrinsics_dict(camera_matrix, dist_coeffs)->dict` and `calibrate_from_images(image_paths, rows, cols, square_mm)->dict` (`calibrate.py`).

- [ ] **Step 1: Write the failing test**

Create `tests/test_calibrate.py`:
```python
import numpy as np
import pytest

from calibrate.calibrate import to_intrinsics_dict, calibrate_from_images


def test_to_intrinsics_dict_shape_and_model():
    K = np.array([[1200.0, 0.0, 960.0], [0.0, 1200.0, 540.0], [0.0, 0.0, 1.0]])
    dist = np.array([[-0.25, 0.10, 0.0, 0.0, -0.02]])
    d = to_intrinsics_dict(K, dist)
    assert d["distortion_model"] == "opencv"
    assert d["camera_matrix"] == [[1200.0, 0.0, 960.0], [0.0, 1200.0, 540.0], [0.0, 0.0, 1.0]]
    assert d["distortion_coeffs"] == [-0.25, 0.10, 0.0, 0.0, -0.02]


def test_calibrate_from_images_needs_detections(tmp_path):
    # A blank image has no chessboard corners -> calibrate must raise a clear error.
    import cv2
    blank = tmp_path / "blank.png"
    cv2.imwrite(str(blank), np.zeros((480, 640, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="no chessboard"):
        calibrate_from_images([str(blank)], rows=6, cols=9, square_mm=25.0)
```

Note: `calibrate/` needs to be importable as a package. Also create `calibrate/__init__.py` (empty) in Step 3.

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /mnt/8tb_hdd2/johnson/uav-target-locator && PYTHONPATH=src:. $P -m pytest tests/test_calibrate.py -q`
Expected: FAIL (`ModuleNotFoundError: No module named 'calibrate'`).

- [ ] **Step 3: Write the implementation**

Create `calibrate/__init__.py` (empty file).

Create `calibrate/calibrate.py`:
```python
"""GoPro intrinsics calibration. Runs cv2.calibrateCamera over chessboard images and
writes a target_gps_locate-format intrinsics JSON (camera_matrix + distortion_coeffs +
distortion_model="opencv"). GoPro barrel distortion is large, so this feeds the full
undistort model in target_gps_locate/locator.py.

Usage:
  python calibrate/calibrate.py --images calib_images/*.png --rows 6 --cols 9 \
      --square-mm 25 --out gopro_intrinsics.json
(rows/cols are the number of INNER corners of the chessboard.)
"""

from __future__ import annotations

import argparse
import glob
import json

import cv2
import numpy as np


def to_intrinsics_dict(camera_matrix, dist_coeffs) -> dict:
    return {
        "camera_matrix": np.asarray(camera_matrix).tolist(),
        "distortion_coeffs": np.asarray(dist_coeffs).ravel().tolist(),
        "distortion_model": "opencv",
    }


def calibrate_from_images(image_paths, rows: int, cols: int, square_mm: float) -> dict:
    """Return {camera_matrix, distortion_coeffs, distortion_model, rms, image_size, n_used}."""
    pattern = (cols, rows)  # cv2 uses (points_per_row, points_per_col) = (cols, rows) inner corners
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_mm)

    obj_points, img_points = [], []
    image_size = None
    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        image_size = (gray.shape[1], gray.shape[0])
        found, corners = cv2.findChessboardCorners(gray, pattern, None)
        if not found:
            continue
        corners = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
        )
        obj_points.append(objp)
        img_points.append(corners)

    if not obj_points:
        raise ValueError("no chessboard corners found in any image")

    rms, K, dist, _rvecs, _tvecs = cv2.calibrateCamera(
        obj_points, img_points, image_size, None, None
    )
    out = to_intrinsics_dict(K, dist)
    out["rms"] = float(rms)
    out["image_size"] = list(image_size)
    out["n_used"] = len(obj_points)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrate a GoPro from chessboard images.")
    ap.add_argument("--images", nargs="+", required=True, help="image paths or globs")
    ap.add_argument("--rows", type=int, required=True, help="inner corners per column")
    ap.add_argument("--cols", type=int, required=True, help="inner corners per row")
    ap.add_argument("--square-mm", type=float, required=True)
    ap.add_argument("--out", default="gopro_intrinsics.json")
    args = ap.parse_args()

    paths = []
    for pat in args.images:
        paths.extend(sorted(glob.glob(pat)))
    result = calibrate_from_images(paths, args.rows, args.cols, args.square_mm)
    with open(args.out, "w") as fh:
        json.dump({k: result[k] for k in ("camera_matrix", "distortion_coeffs", "distortion_model")}, fh, indent=2)
    print(f"wrote {args.out}: rms={result['rms']:.3f}px, used {result['n_used']} images, size={result['image_size']}")


if __name__ == "__main__":
    main()
```

Create `calibrate/capture_chessboard.py`:
```python
"""Snap chessboard frames from a live GoPro FrameSource for calibration. Shows the feed;
press SPACE to save a frame, q to quit. Saves to calib_images/frame_NNN.png.

Usage:
  python calibrate/capture_chessboard.py --source 0            # V4L2 capture card
  python calibrate/capture_chessboard.py --source rtsp://...   # GoPro Webcam-mode stream
"""

from __future__ import annotations

import argparse
import os
import time

import cv2

from uav_target_locator.capture import FrameSource


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="int device, /dev/videoN, or stream URL")
    ap.add_argument("--out", default="calib_images")
    args = ap.parse_args()
    source = int(args.source) if args.source.isdigit() else args.source

    os.makedirs(args.out, exist_ok=True)
    fs = FrameSource(source).start()
    print("SPACE=save frame, q=quit")
    n = 0
    try:
        while True:
            frame = fs.read()
            if frame is None:
                time.sleep(0.05)
                continue
            cv2.imshow("chessboard capture (SPACE=save, q=quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                path = os.path.join(args.out, f"frame_{n:03d}.png")
                cv2.imwrite(path, frame)
                print("saved", path)
                n += 1
            elif key == ord("q"):
                break
    finally:
        fs.stop()
        cv2.destroyAllWindows()
        print(f"captured {n} frames into {args.out}/")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /mnt/8tb_hdd2/johnson/uav-target-locator && PYTHONPATH=src:. $P -m pytest tests/test_calibrate.py -q`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
cd /mnt/8tb_hdd2/johnson/uav-target-locator
git add calibrate/ tests/test_calibrate.py
git commit -m "feat: add GoPro chessboard calibration tooling"
```

---

### Task 10: Documentation

**Files:**
- Create: `docs/README.md`, `docs/hardware.md`, `docs/calibration.md`, `docs/mavlink.md`, `docs/deployment.md`, `docs/testing.md`

**Interfaces:** none (documentation). No test; deliverable is the six files with the required content below.

- [ ] **Step 1: Write `docs/README.md`**

Must contain: one-paragraph overview (onboard target geolocation; GoPro + Orin + ArduPilot/Mission Planner; confirm marker-on-car → geolocate car → report over MAVLink `CAMERA_TRACKING_GEO_STATUS`); the pipeline diagram (capture → detect → confirm → track → locate → MAVLink); quickstart for the dev box (`PYTHONPATH=src $P -m uav_target_locator config.yaml` with `telemetry: static` + a file/RTSP `source`) and for the Orin; a pointer to each other doc; and the note that `target_gps_locate` is a dependency (installed editable from `../uav_gps_locate`) and the RT-DETR model comes from `../uav-yolo-detection`.

- [ ] **Step 2: Write `docs/hardware.md`**

Must document BOTH GoPro-over-USB paths:
- (A, recommended) **HDMI → USB capture card (UVC)**: GoPro HDMI-out → USB capture dongle → appears as `/dev/video0` on the Orin; set `source: 0` (or `/dev/video0`). GoPro must output **clean HDMI / no on-screen overlay** (set Output to "Live" / disable icons); pick a resolution that matches the calibration.
- (B) **GoPro Webcam mode**: GoPro USB-C to the Orin; on Linux the GoPro presents a USB-network interface and streams (typically a UDP/RTSP endpoint); bridge with ffmpeg or v4l2loopback and point `source:` at that URL. Note the higher/variable latency vs the capture card.
Plus: Orin power/thermals, and the FC↔Orin link (serial `/dev/ttyTHS*` or a UART-to-USB) that carries MAVLink.

- [ ] **Step 3: Write `docs/calibration.md`**

Must document: why GoPro calibration is mandatory (large barrel distortion; edge targets otherwise mis-projected); a printed chessboard (state inner-corner rows×cols and square size in mm); shoot ~20 views across the frame and angles at the SAME GoPro mode + resolution you will fly; run `python calibrate/capture_chessboard.py --source ...` then `python calibrate/calibrate.py --images 'calib_images/*.png' --rows R --cols C --square-mm S --out gopro_intrinsics.json`; acceptable RMS (< ~1 px); the GoPro **Linear vs Wide/SuperView** caveat (Linear removes most distortion in-camera → a coarse pinhole may suffice; Wide/SuperView MUST be calibrated); point `intrinsics_json:` at the output.

- [ ] **Step 4: Write `docs/mavlink.md`**

Must document: routing options — Orin reads telemetry from the FC directly (serial: `mavlink_url: /dev/ttyTHS0,57600`) or via `mavlink-router`/`udpin:0.0.0.0:14550` fanned out so Mission Planner and the Orin both see the stream; the shared bidirectional link means `CAMERA_TRACKING_GEO_STATUS` is sent back on the same link (with `udpin`, pymavlink auto-targets the GCS address); the field mapping (lat/lon degE7, **hdg in radians**, alt = drone AMSL − AGL, `h_acc` = error radius, dist = ground distance, tracking_status ACTIVE=1/IDLE=0); how to confirm receipt in Mission Planner (MAVLink Inspector / message monitor). Also state the geolocation assumptions (near-nadir camera, flat ground, AGL 60–120 m; `quality_flags` marks out-of-band).

- [ ] **Step 5: Write `docs/deployment.md`**

Must document: building the TensorRT engine ON the Orin (`yolo export model=best.pt format=engine half=True imgsz=1280 nms=True`; engines are arch/TensorRT-version specific — build on the Orin, don't copy from the dev box), then `model: best.engine`; a systemd unit that runs `python -m uav_target_locator /etc/uav-target-locator/config.yaml` on boot (WorkingDirectory, Restart=always, After=network); log location; and the "don't run heavy CPU/IO during a live GPU job" caveat (from uav-yolo-detection).

- [ ] **Step 6: Write `docs/testing.md`**

Must document the bench bring-up order: (1) unit tests `PYTHONPATH=src $P -m pytest tests/ -q`; (2) file/RTSP source + `telemetry: static` → open the web view and `curl /detections`, `/targets`; (3) a MAVLink loopback check — a small pymavlink helper that sends `GLOBAL_POSITION_INT` to `udpin:0.0.0.0:14550` and listens for `CAMERA_TRACKING_GEO_STATUS`, run with `telemetry: mavlink`, to watch the confirm→geolocate→emit chain without flying (note: needs footage that actually contains a red-X marker, else `/targets` stays empty); (4) ground-truth accuracy — GoPro at a known height/nadir over a target at a surveyed GPS, compare estimated vs truth against the ≤50 m criterion.

- [ ] **Step 7: Commit**

```bash
cd /mnt/8tb_hdd2/johnson/uav-target-locator
git add docs/README.md docs/hardware.md docs/calibration.md docs/mavlink.md docs/deployment.md docs/testing.md
git commit -m "docs: hardware, calibration, MAVLink, deployment, and testing guides"
```

---

## Notes for the implementer

- **Task order:** 1 → 2 → 3 → 4 establishes the ported core (each depends on the previous for imports/tests). 5 and 6 are independent leaves. 7 depends on 5. 8 depends on 6+7. 9 depends on 5. 10 is independent. Follow numeric order.
- **Ports must stay faithful:** the copied src files are NOT to be edited (except pipeline.py's two `sed` retargets in Task 7). If a ported test fails, the copy or the sed was wrong — fix that, do not modify logic.
- **rtdetr_v5 model:** `config.example.yaml` points at `runs/detect/rtdetr_v5/weights/best.pt`; on the Orin swap to the locally-built `.engine`.
</content>

# Vendored Gimbal-Aware Geolocation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Vendor the 3D-ray geolocation algorithm from `../drone-GPS-locate` into `uav_target_locator.geolocate`, drop the external `target-gps-locate` dependency, and feed the gimbal's commanded orientation into geolocation so a configured scan pitch ≠ -90° is actually used by the geometry.

**Architecture:** New vendored subpackage `src/uav_target_locator/geolocate/` (models + estimator, line-comparable to upstream). Six modules switch to internal imports. `GimbalController` gains `commanded_orientation()`; `Pipeline` gains a `gimbal_fn` callback (mirroring the existing `locked_fn` seam) and passes the orientation into `locate()`. Config key `gimbal.scan_pitch_deg` replaces `nadir_pitch_deg` (legacy alias kept).

**Tech Stack:** Pure-Python math (vendored), pytest, existing FastAPI/pymavlink stack untouched.

**Spec:** `docs/superpowers/specs/2026-07-02-vendored-gimbal-geolocation-design.md`

## Global Constraints

- Repo root: `/mnt/8tb_hdd2/johnson/uav-target-locator`. All commands run from there.
- Interpreter: `PY=/mnt/8tb_hdd2/johnson/uav-yolo-detection/.venv/bin/python` (no local venv).
- Test command: `$PY -m pytest tests/ -q` — must stay fully offline (no camera/FC/network).
- Vendored source: `/mnt/8tb_hdd2/johnson/drone-GPS-locate/src/target_gps_locate/`. Keep vendored files line-comparable to upstream; the ONLY allowed deviations are the ones listed in Task 1 (frame-size check removal).
- Conventional commits (`feat:`, `fix:`, `docs:`, optional scope). Work on branch `feat/vendored-geolocation`.
- Behaviour invariants: ROI-locked frames still emit IDLE; `gimbal_fn=None` / gimbal disabled must be bit-identical to today's nadir behaviour; `POST /gimbal/nadir` URL unchanged.

---

### Task 1: Vendor the `geolocate` subpackage with ported tests

**Files:**
- Create: `src/uav_target_locator/geolocate/__init__.py`
- Create: `src/uav_target_locator/geolocate/models.py` (copied from upstream, then edited)
- Create: `src/uav_target_locator/geolocate/locator.py` (copied from upstream, then edited)
- Test: `tests/test_geolocate.py`

**Interfaces:**
- Consumes: nothing (self-contained pure math).
- Produces: `uav_target_locator.geolocate` exporting `BoundingBox`, `CameraIntrinsics`, `DroneTelemetry`, `FrameSize`, `GimbalOrientation`, `LocatorConfig`, `LocationEstimate`, `estimate_target_location(bbox, frame, telemetry, intrinsics, gimbal=None, config=None) -> LocationEstimate`. `GimbalOrientation(pitch_deg=-90.0, yaw_deg=0.0, roll_deg=0.0)` frozen dataclass; `LocationEstimate` has `valid`, `target_lat_deg`, `target_lon_deg`, `x_right_m`, `y_forward_m`, `east_m`, `north_m`, `distance_m`, `bearing_deg`, `relative_direction`, `error_radius_m`, `quality_flags`, `to_dict()`.

- [ ] **Step 1: Create the branch**

```bash
git checkout -b feat/vendored-geolocation
```

- [ ] **Step 2: Write the failing test file**

Create `tests/test_geolocate.py`. This ports the upstream suite (`../drone-GPS-locate/tests/test_locator.py`) with three deliberate changes: imports point at the vendored package; the CLI and event tests are dropped (those modules are not vendored); `test_unexpected_frame_size_is_invalid` is replaced by `test_non_fullhd_frame_is_valid` (the runtime accepts any resolution).

```python
from __future__ import annotations

from math import isclose

from uav_target_locator.geolocate import (
    BoundingBox,
    CameraIntrinsics,
    DroneTelemetry,
    FrameSize,
    GimbalOrientation,
    LocatorConfig,
    estimate_target_location,
)
from uav_target_locator.geolocate.locator import body_to_enu


def intrinsics() -> CameraIntrinsics:
    return CameraIntrinsics(
        fx=1000.0,
        fy=1000.0,
        cx=960.0,
        cy=540.0,
        distortion_coeffs=(),
        distortion_model="none",
    )


def telemetry(altitude: float = 100.0, heading: float = 0.0) -> DroneTelemetry:
    return DroneTelemetry(
        lat_deg=25.0,
        lon_deg=121.0,
        agl_altitude_m=altitude,
        heading_deg=heading,
    )


def gimbal(pitch: float = -90.0, yaw: float = 0.0, roll: float = 0.0) -> GimbalOrientation:
    return GimbalOrientation(pitch_deg=pitch, yaw_deg=yaw, roll_deg=roll)


def test_center_bbox_returns_drone_position() -> None:
    estimate = estimate_target_location(
        bbox=BoundingBox(900, 480, 1020, 540),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(),
        intrinsics=intrinsics(),
    )

    assert estimate.valid
    assert estimate.relative_direction == "center"
    assert isclose(estimate.x_right_m or 0.0, 0.0, abs_tol=1e-9)
    assert isclose(estimate.y_forward_m or 0.0, 0.0, abs_tol=1e-9)
    assert isclose(estimate.target_lat_deg or 0.0, 25.0, abs_tol=1e-9)
    assert isclose(estimate.target_lon_deg or 0.0, 121.0, abs_tol=1e-9)


def test_image_top_maps_to_drone_front() -> None:
    estimate = estimate_target_location(
        bbox=BoundingBox(900, 380, 1020, 440),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(),
        intrinsics=intrinsics(),
    )

    assert estimate.valid
    assert estimate.relative_direction == "front"
    assert isclose(estimate.y_forward_m or 0.0, 10.0, abs_tol=1e-9)
    assert (estimate.target_lat_deg or 0.0) > 25.0


def test_image_right_maps_to_drone_right() -> None:
    estimate = estimate_target_location(
        bbox=BoundingBox(1000, 480, 1120, 540),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(),
        intrinsics=intrinsics(),
    )

    assert estimate.valid
    assert estimate.relative_direction == "right"
    assert isclose(estimate.x_right_m or 0.0, 10.0, abs_tol=1e-9)
    assert (estimate.target_lon_deg or 0.0) > 121.0


def test_altitude_scales_ground_offset() -> None:
    estimate_60m = estimate_target_location(
        bbox=BoundingBox(900, 380, 1020, 440),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(altitude=60.0),
        intrinsics=intrinsics(),
    )
    estimate_120m = estimate_target_location(
        bbox=BoundingBox(900, 380, 1020, 440),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(altitude=120.0),
        intrinsics=intrinsics(),
    )

    assert estimate_60m.valid
    assert estimate_120m.valid
    assert isclose((estimate_120m.y_forward_m or 0.0), 2.0 * (estimate_60m.y_forward_m or 0.0))


def test_heading_rotates_forward_offset_to_east() -> None:
    estimate = estimate_target_location(
        bbox=BoundingBox(900, 380, 1020, 440),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(heading=90.0),
        intrinsics=intrinsics(),
    )

    assert estimate.valid
    assert isclose(estimate.east_m or 0.0, 10.0, abs_tol=1e-9)
    assert isclose(estimate.north_m or 0.0, 0.0, abs_tol=1e-9)
    assert (estimate.target_lon_deg or 0.0) > 121.0


def test_camera_to_body_yaw_offset_rotates_image_top_to_right() -> None:
    estimate = estimate_target_location(
        bbox=BoundingBox(900, 380, 1020, 440),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(),
        intrinsics=intrinsics(),
        config=LocatorConfig(camera_to_body_yaw_offset_deg=90.0),
    )

    assert estimate.valid
    assert estimate.relative_direction == "right"
    assert isclose(estimate.x_right_m or 0.0, 10.0, abs_tol=1e-9)
    assert isclose(estimate.y_forward_m or 0.0, 0.0, abs_tol=1e-9)


def test_gimbal_yaw_rotates_image_top_to_right() -> None:
    estimate = estimate_target_location(
        bbox=BoundingBox(900, 380, 1020, 440),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(),
        intrinsics=intrinsics(),
        gimbal=gimbal(pitch=-90.0, yaw=90.0),
    )

    assert estimate.valid
    assert estimate.relative_direction == "right"
    assert isclose(estimate.x_right_m or 0.0, 10.0, abs_tol=1e-9)
    assert isclose(estimate.y_forward_m or 0.0, 0.0, abs_tol=1e-9)


def test_gimbal_pitch_projects_center_forward() -> None:
    estimate = estimate_target_location(
        bbox=BoundingBox(900, 480, 1020, 540),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(),
        intrinsics=intrinsics(),
        gimbal=gimbal(pitch=-45.0, yaw=0.0),
    )

    assert estimate.valid
    assert estimate.relative_direction == "front"
    assert isclose(estimate.x_right_m or 0.0, 0.0, abs_tol=1e-9)
    assert isclose(estimate.y_forward_m or 0.0, 100.0, abs_tol=1e-9)


def test_gimbal_horizontal_center_ray_is_invalid() -> None:
    estimate = estimate_target_location(
        bbox=BoundingBox(900, 480, 1020, 540),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(),
        intrinsics=intrinsics(),
        gimbal=gimbal(pitch=0.0, yaw=0.0),
    )

    assert not estimate.valid
    assert "ray_parallel_to_ground" in estimate.quality_flags
    assert estimate.target_lat_deg is None


def test_gimbal_upward_center_ray_is_invalid() -> None:
    estimate = estimate_target_location(
        bbox=BoundingBox(900, 480, 1020, 540),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(),
        intrinsics=intrinsics(),
        gimbal=gimbal(pitch=10.0, yaw=0.0),
    )

    assert not estimate.valid
    assert "ray_points_above_horizon" in estimate.quality_flags
    assert estimate.target_lat_deg is None


def test_non_fullhd_frame_is_valid() -> None:
    # Deliberate deviation from upstream: the runtime feeds bbox and frame from the same
    # image, and dev mode plays arbitrary-resolution videos, so any frame size is accepted.
    estimate = estimate_target_location(
        bbox=BoundingBox(600, 320, 680, 360),
        frame=FrameSize(1280, 720),
        telemetry=telemetry(),
        intrinsics=CameraIntrinsics(
            fx=1000.0, fy=1000.0, cx=640.0, cy=360.0,
            distortion_coeffs=(), distortion_model="none",
        ),
    )

    assert estimate.valid
    assert "unexpected_frame_size" not in estimate.quality_flags


def test_bbox_outside_frame_is_invalid() -> None:
    estimate = estimate_target_location(
        bbox=BoundingBox(1900, 480, 2020, 540),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(),
        intrinsics=intrinsics(),
    )

    assert not estimate.valid
    assert "bbox_outside_frame" in estimate.quality_flags
    assert estimate.target_lat_deg is None


def test_invalid_altitude_returns_invalid_estimate() -> None:
    estimate = estimate_target_location(
        bbox=BoundingBox(900, 480, 1020, 540),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(altitude=0.0),
        intrinsics=intrinsics(),
    )

    assert not estimate.valid
    assert "invalid_agl_altitude" in estimate.quality_flags
    assert estimate.target_lat_deg is None


def test_edge_target_adds_quality_flag() -> None:
    estimate = estimate_target_location(
        bbox=BoundingBox(0, 100, 100, 200),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(),
        intrinsics=intrinsics(),
    )

    assert estimate.valid
    assert "edge_target" in estimate.quality_flags


def test_oblique_pitch_increases_error_radius() -> None:
    nadir = estimate_target_location(
        bbox=BoundingBox(900, 480, 1020, 540),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(),
        intrinsics=intrinsics(),
        gimbal=gimbal(pitch=-90.0),
    )
    oblique = estimate_target_location(
        bbox=BoundingBox(900, 480, 1020, 540),
        frame=FrameSize(1920, 1080),
        telemetry=telemetry(),
        intrinsics=intrinsics(),
        gimbal=gimbal(pitch=-10.0),
    )

    assert nadir.valid
    assert oblique.valid
    assert (oblique.distance_m or 0.0) > (nadir.distance_m or 0.0)
    assert (oblique.error_radius_m or 0.0) > 10.0 * (nadir.error_radius_m or 0.0)


def test_body_to_enu_heading_zero_and_east() -> None:
    assert body_to_enu(x_right_m=5.0, y_forward_m=10.0, heading_deg=0.0) == (5.0, 10.0)
    east, north = body_to_enu(x_right_m=0.0, y_forward_m=10.0, heading_deg=90.0)
    assert isclose(east, 10.0, abs_tol=1e-9)
    assert isclose(north, 0.0, abs_tol=1e-9)
```

- [ ] **Step 3: Run the test to verify it fails**

```bash
PY=/mnt/8tb_hdd2/johnson/uav-yolo-detection/.venv/bin/python
$PY -m pytest tests/test_geolocate.py -q
```
Expected: collection error — `ModuleNotFoundError: No module named 'uav_target_locator.geolocate'`.

- [ ] **Step 4: Copy the upstream files**

```bash
mkdir -p src/uav_target_locator/geolocate
cp /mnt/8tb_hdd2/johnson/drone-GPS-locate/src/target_gps_locate/models.py  src/uav_target_locator/geolocate/models.py
cp /mnt/8tb_hdd2/johnson/drone-GPS-locate/src/target_gps_locate/locator.py src/uav_target_locator/geolocate/locator.py
```

- [ ] **Step 5: Apply the two deliberate deviations**

In `src/uav_target_locator/geolocate/models.py`, inside `LocatorConfig`, delete exactly these two lines:

```python
    expected_frame_width: int = 1920
    expected_frame_height: int = 1080
```

In `src/uav_target_locator/geolocate/locator.py`, delete exactly this block (it sits between the validation-flag collection and the fatal-flag check in `estimate_target_location`):

```python
    if frame.width != cfg.expected_frame_width or frame.height != cfg.expected_frame_height:
        flags.append("unexpected_frame_size")

```

and in `_has_fatal_flags`, change:

```python
    fatal_flags = {
        "bbox_outside_frame",
        "unexpected_frame_size",
    }
```

to:

```python
    fatal_flags = {
        "bbox_outside_frame",
    }
```

- [ ] **Step 6: Write the package `__init__.py`**

Create `src/uav_target_locator/geolocate/__init__.py`:

```python
"""Vendored bbox->GPS geolocation. Upstream: ../drone-GPS-locate (package target_gps_locate).

Kept line-comparable to upstream so future algorithm fixes can be diffed across, with one
deliberate deviation: the `unexpected_frame_size` fatal check is removed — the runtime's
bbox and frame always come from the same image, and dev mode plays arbitrary-resolution
videos. cli.py/event.py/calibration.py are not vendored (unused by this runtime)."""

from .locator import estimate_target_location
from .models import (
    BoundingBox,
    CameraIntrinsics,
    DroneTelemetry,
    FrameSize,
    GimbalOrientation,
    LocatorConfig,
    LocationEstimate,
)

__all__ = [
    "BoundingBox",
    "CameraIntrinsics",
    "DroneTelemetry",
    "FrameSize",
    "GimbalOrientation",
    "LocatorConfig",
    "LocationEstimate",
    "estimate_target_location",
]
```

- [ ] **Step 7: Run the new tests**

```bash
$PY -m pytest tests/test_geolocate.py -q
```
Expected: `16 passed`.

- [ ] **Step 8: Run the full suite (nothing else should be affected yet)**

```bash
$PY -m pytest tests/ -q
```
Expected: all pass (63 existing + 16 new).

- [ ] **Step 9: Commit**

```bash
git add src/uav_target_locator/geolocate tests/test_geolocate.py
git commit -m "feat(geolocate): vendor gimbal-aware estimator from drone-GPS-locate"
```

---

### Task 2: Switch internal imports and drop the external dependency

**Files:**
- Modify: `src/uav_target_locator/locate.py:8`
- Modify: `src/uav_target_locator/intrinsics.py:14`
- Modify: `src/uav_target_locator/telemetry.py:13`
- Modify: `src/uav_target_locator/mavlink_sink.py:13`
- Modify: `src/uav_target_locator/mavlink_link.py:14`
- Modify: `src/uav_target_locator/overlay.py:14`
- Modify: `tests/test_mavlink_sink.py:3`
- Modify: `pyproject.toml` (dependencies list)

**Interfaces:**
- Consumes: `uav_target_locator.geolocate` (Task 1).
- Produces: no external `target_gps_locate` imports anywhere in `src/` or `tests/`; `pyproject.toml` without `target-gps-locate`.

- [ ] **Step 1: Switch the six src imports**

Each file keeps its imported names identical; only the module path changes.

`src/uav_target_locator/locate.py`: `from target_gps_locate import (` → `from .geolocate import (`

`src/uav_target_locator/intrinsics.py`: `from target_gps_locate import CameraIntrinsics` → `from .geolocate import CameraIntrinsics`

`src/uav_target_locator/telemetry.py`: `from target_gps_locate import DroneTelemetry` → `from .geolocate import DroneTelemetry`

`src/uav_target_locator/mavlink_sink.py`: `from target_gps_locate import DroneTelemetry, LocationEstimate` → `from .geolocate import DroneTelemetry, LocationEstimate`

`src/uav_target_locator/mavlink_link.py`: `from target_gps_locate import DroneTelemetry` → `from .geolocate import DroneTelemetry`

`src/uav_target_locator/overlay.py`: `from target_gps_locate import LocationEstimate` → `from .geolocate import LocationEstimate`

- [ ] **Step 2: Switch the test import**

`tests/test_mavlink_sink.py`: `from target_gps_locate import DroneTelemetry, LocationEstimate` → `from uav_target_locator.geolocate import DroneTelemetry, LocationEstimate`

- [ ] **Step 3: Remove the dependency from `pyproject.toml`**

Delete this line from the `dependencies = [` list:

```toml
  "target-gps-locate",
```

- [ ] **Step 4: Verify no stray imports remain**

```bash
grep -rn "target_gps_locate\|target-gps-locate" src/ tests/ pyproject.toml
```
Expected: only the docstring mention in `src/uav_target_locator/geolocate/__init__.py` (upstream attribution).

- [ ] **Step 5: Run the full suite**

```bash
$PY -m pytest tests/ -q
```
Expected: all pass. Note `LocationEstimate` now carries `east_m`/`north_m` — additive, no existing assertion checks exact dict keys.

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "feat: use vendored geolocate, drop target-gps-locate dependency"
```

---

### Task 3: `locate()` gimbal passthrough

**Files:**
- Modify: `src/uav_target_locator/locate.py`
- Test: `tests/test_locate_gimbal.py` (new)

**Interfaces:**
- Consumes: `GimbalOrientation` from `uav_target_locator.geolocate`.
- Produces: `locate(det, width, height, telemetry, intrinsics, camera_to_body_yaw_offset_deg=0.0, gimbal=None) -> LocationEstimate | None` — `gimbal=None` means nadir (estimator default), preserving current behaviour.

- [ ] **Step 1: Write the failing test**

Create `tests/test_locate_gimbal.py`:

```python
from math import isclose

from uav_target_locator.detector import Detection
from uav_target_locator.geolocate import GimbalOrientation
from uav_target_locator.intrinsics import intrinsics_from_fov
from uav_target_locator.locate import locate
from uav_target_locator.telemetry import StaticTelemetryProvider


def _setup():
    intr = intrinsics_from_fov(1920, 1080, 82.1)
    tel = StaticTelemetryProvider(25.0, 121.0, 100.0, 0.0).get()
    det = Detection(940, 520, 980, 540, 0.9, 0, "car")   # bottom-centre = principal point
    return det, tel, intr


def test_default_gimbal_is_nadir():
    det, tel, intr = _setup()
    est = locate(det, 1920, 1080, tel, intr)
    assert est is not None and est.valid
    assert isclose(est.x_right_m or 0.0, 0.0, abs_tol=1e-9)
    assert isclose(est.y_forward_m or 0.0, 0.0, abs_tol=1e-9)


def test_oblique_pitch_projects_forward():
    det, tel, intr = _setup()
    est = locate(det, 1920, 1080, tel, intr,
                 gimbal=GimbalOrientation(pitch_deg=-45.0))
    assert est is not None and est.valid
    # AGL 100 m, 45 deg oblique, centred bbox -> exactly 100 m forward
    assert isclose(est.y_forward_m or 0.0, 100.0, abs_tol=0.1)
    assert isclose(est.x_right_m or 0.0, 0.0, abs_tol=1e-9)
```

- [ ] **Step 2: Run it to verify it fails**

```bash
$PY -m pytest tests/test_locate_gimbal.py -q
```
Expected: `test_oblique_pitch_projects_forward` FAILS with `TypeError: locate() got an unexpected keyword argument 'gimbal'`.

- [ ] **Step 3: Implement**

Replace `src/uav_target_locator/locate.py` content with:

```python
"""Glue between a Detection and the vendored geolocate estimator.

Single responsibility: given one detection + frame size + telemetry + intrinsics
(+ the commanded gimbal orientation), return a LocationEstimate (or None when GPS
can't be computed)."""

from __future__ import annotations

from .geolocate import (
    BoundingBox,
    CameraIntrinsics,
    DroneTelemetry,
    FrameSize,
    GimbalOrientation,
    LocationEstimate,
    LocatorConfig,
    estimate_target_location,
)

from .detector import Detection


def locate(
    det: Detection,
    width: int,
    height: int,
    telemetry: DroneTelemetry | None,
    intrinsics: CameraIntrinsics | None,
    camera_to_body_yaw_offset_deg: float = 0.0,
    gimbal: GimbalOrientation | None = None,
) -> LocationEstimate | None:
    if telemetry is None or intrinsics is None:
        return None
    bbox = BoundingBox(
        x1=det.x1, y1=det.y1, x2=det.x2, y2=det.y2,
        confidence=det.conf, class_name=det.name,
    )
    return estimate_target_location(
        bbox=bbox,
        frame=FrameSize(width=width, height=height),
        telemetry=telemetry,
        intrinsics=intrinsics,
        gimbal=gimbal,
        config=LocatorConfig(camera_to_body_yaw_offset_deg=camera_to_body_yaw_offset_deg),
    )
```

- [ ] **Step 4: Run the full suite**

```bash
$PY -m pytest tests/ -q
```
Expected: all pass (including `tests/test_locate_yaw_offset.py`, which uses the positional-args call unchanged).

- [ ] **Step 5: Commit**

```bash
git add src/uav_target_locator/locate.py tests/test_locate_gimbal.py
git commit -m "feat(locate): pass gimbal orientation through to the estimator"
```

---

### Task 4: `GimbalController` — `scan_pitch_deg`, `point_scan()`, `commanded_orientation()`

**Files:**
- Modify: `src/uav_target_locator/gimbal.py`
- Modify: `src/uav_target_locator/app.py:55-62` (call site must keep the suite green)
- Modify: `src/uav_target_locator/web.py:52-58` (docstring only)
- Test: `tests/test_gimbal.py`

**Interfaces:**
- Consumes: `GimbalOrientation` from `uav_target_locator.geolocate`.
- Produces: `GimbalController(link, *, protocol="manager", scan_pitch_deg=-90.0)`; `point_scan()` (replaces `point_nadir()`); `commanded_orientation() -> GimbalOrientation`; `is_locked()` unchanged; `release()` unchanged externally.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_gimbal.py`:

```python
def test_commanded_orientation_reports_scan_pitch():
    gc = GimbalController(_linked(), scan_pitch_deg=-60.0)
    o = gc.commanded_orientation()
    assert o.pitch_deg == -60.0
    assert o.yaw_deg == 0.0
    assert o.roll_deg == 0.0


def test_commanded_orientation_default_is_nadir():
    o = GimbalController(_linked()).commanded_orientation()
    assert o.pitch_deg == -90.0
```

- [ ] **Step 2: Run them to verify they fail**

```bash
$PY -m pytest tests/test_gimbal.py -q
```
Expected: the two new tests FAIL (`TypeError: ... unexpected keyword argument 'scan_pitch_deg'`); existing ones pass.

- [ ] **Step 3: Implement the rename + accessor in `gimbal.py`**

In `src/uav_target_locator/gimbal.py`:

1. Add the import after `from .mavlink_link import MavlinkLink`:

```python
from .geolocate import GimbalOrientation
```

2. Constructor — change:

```python
    def __init__(self, link: MavlinkLink, *, protocol: str = "manager",
                 nadir_pitch_deg: float = -90.0):
```

to:

```python
    def __init__(self, link: MavlinkLink, *, protocol: str = "manager",
                 scan_pitch_deg: float = -90.0):
```

and `self._nadir_pitch_deg = nadir_pitch_deg` to `self._scan_pitch_deg = scan_pitch_deg`.

3. Rename the method and use the new attribute:

```python
    def point_scan(self) -> None:
        """Command the configured scan orientation (default -90 = nadir)."""
        k = pitchyaw_kwargs(self._scan_pitch_deg) if self._protocol == "manager" \
            else mount_control_kwargs(self._scan_pitch_deg)
        self._send_long(k["command"], k["params"])
        self._locked = False
```

4. In `release()`, change `self.point_nadir()` to `self.point_scan()`.

5. Add the accessor after `is_locked()`:

```python
    def commanded_orientation(self) -> GimbalOrientation:
        """Last commanded scan orientation (open loop: trusted, not measured). Only
        meaningful while not ROI-locked; the pipeline gates output on is_locked()."""
        return GimbalOrientation(pitch_deg=self._scan_pitch_deg, yaw_deg=0.0, roll_deg=0.0)
```

6. Update the module docstring's "point straight down (nadir, ...)" sentence to "point at the configured scan pitch (default nadir, the geolocation-valid orientation)".

- [ ] **Step 4: Update the two call sites**

`src/uav_target_locator/app.py` — change:

```python
        gimbal = GimbalController(
            link, protocol=s.gimbal_protocol, nadir_pitch_deg=s.gimbal_nadir_pitch_deg,
        )
        gimbal.point_nadir()
        print(f"[locator] gimbal enabled (protocol={s.gimbal_protocol}) -> commanded nadir")
```

to (the Settings field is renamed in Task 5; keep the old field name for now):

```python
        gimbal = GimbalController(
            link, protocol=s.gimbal_protocol, scan_pitch_deg=s.gimbal_nadir_pitch_deg,
        )
        gimbal.point_scan()
        print(f"[locator] gimbal enabled (protocol={s.gimbal_protocol}) -> commanded scan pitch")
```

`src/uav_target_locator/web.py` — the `/gimbal/nadir` endpoint calls `gimbal.release()` (which now ends at `point_scan()`); the URL and response stay unchanged. Update only the docstring:

```python
        """Release any ROI lock and return the gimbal to the scan orientation
        (default nadir). Operator control."""
```

- [ ] **Step 5: Update the renamed usages in `tests/test_gimbal.py`**

- `GimbalController(link, protocol="manager", nadir_pitch_deg=-90.0).point_nadir()` → `GimbalController(link, protocol="manager", scan_pitch_deg=-90.0).point_scan()`
- `GimbalController(link, protocol="mount").point_nadir()` → `GimbalController(link, protocol="mount").point_scan()`
- In `test_lock_state_tracks_locked_and_nadir`: `gc.point_nadir()` → `gc.point_scan()`
- Rename the two functions `test_point_nadir_manager_sends_pitchyaw` → `test_point_scan_manager_sends_pitchyaw` and `test_point_nadir_mount_sends_mount_control` → `test_point_scan_mount_sends_mount_control`.

- [ ] **Step 6: Run the full suite**

```bash
$PY -m pytest tests/ -q
```
Expected: all pass. (`grep -rn "point_nadir" src/ tests/` returns nothing; `nadir_pitch_deg` still appears in `app.py`, `config.py`, `config.example.yaml`, and `tests/test_config.py` — those are renamed in Task 5.)

- [ ] **Step 7: Commit**

```bash
git add src/uav_target_locator/gimbal.py src/uav_target_locator/app.py src/uav_target_locator/web.py tests/test_gimbal.py
git commit -m "feat(gimbal): scan_pitch_deg semantics + commanded_orientation() accessor"
```

---

### Task 5: Config — `gimbal.scan_pitch_deg` with legacy alias

**Files:**
- Modify: `src/uav_target_locator/config.py` (Settings field + loader)
- Modify: `src/uav_target_locator/app.py` (use the renamed field)
- Modify: `config.example.yaml`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: nothing new.
- Produces: `Settings.gimbal_scan_pitch_deg: float` (replaces `gimbal_nadir_pitch_deg`). YAML: `gimbal.scan_pitch_deg` preferred; `gimbal.nadir_pitch_deg` legacy alias; new key wins when both present; default -90.0.

- [ ] **Step 1: Write the failing tests**

In `tests/test_config.py`, update the existing default assertion `assert s.gimbal_nadir_pitch_deg == -90.0` to `assert s.gimbal_scan_pitch_deg == -90.0`, and append:

```python
def test_gimbal_scan_pitch_new_key(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("gimbal:\n  scan_pitch_deg: -60.0\n")
    assert load_settings(str(p)).gimbal_scan_pitch_deg == -60.0


def test_gimbal_nadir_pitch_legacy_alias(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("gimbal:\n  nadir_pitch_deg: -85.0\n")
    assert load_settings(str(p)).gimbal_scan_pitch_deg == -85.0


def test_gimbal_scan_pitch_wins_over_alias(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("gimbal:\n  scan_pitch_deg: -60.0\n  nadir_pitch_deg: -85.0\n")
    assert load_settings(str(p)).gimbal_scan_pitch_deg == -60.0
```

(If `test_config.py` doesn't already import `load_settings`, add `from uav_target_locator.config import load_settings` — match the file's existing import style.)

- [ ] **Step 2: Run them to verify they fail**

```bash
$PY -m pytest tests/test_config.py -q
```
Expected: FAIL with `AttributeError: ... 'gimbal_scan_pitch_deg'`.

- [ ] **Step 3: Implement**

`src/uav_target_locator/config.py`:

- Settings field: `gimbal_nadir_pitch_deg: float` → `gimbal_scan_pitch_deg: float`
- Loader entry:

```python
        gimbal_scan_pitch_deg=float(_get(data, ["gimbal", "scan_pitch_deg"],
                                         _get(data, ["gimbal", "nadir_pitch_deg"], -90.0))),
```

`src/uav_target_locator/app.py`: `scan_pitch_deg=s.gimbal_nadir_pitch_deg` → `scan_pitch_deg=s.gimbal_scan_pitch_deg`

`config.example.yaml` — replace the `nadir_pitch_deg` line:

```yaml
gimbal:
  enabled: false
  protocol: manager        # manager (DO_GIMBAL_MANAGER_PITCHYAW) | mount (legacy DO_MOUNT_CONTROL)
  scan_pitch_deg: -90.0    # scanning pitch fed to BOTH the gimbal command and the geolocation
                           # geometry; -90 = nadir. Oblique scanning: e.g. -60 (error radius grows).
                           # Legacy key nadir_pitch_deg is still accepted.
```

- [ ] **Step 4: Run the full suite**

```bash
$PY -m pytest tests/ -q
```
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/uav_target_locator/config.py src/uav_target_locator/app.py config.example.yaml tests/test_config.py
git commit -m "feat(config): gimbal.scan_pitch_deg with nadir_pitch_deg legacy alias"
```

---

### Task 6: Pipeline `gimbal_fn` + app wiring

**Files:**
- Modify: `src/uav_target_locator/pipeline.py`
- Modify: `src/uav_target_locator/app.py` (Pipeline kwargs)
- Test: `tests/test_pipeline_targets.py`

**Interfaces:**
- Consumes: `locate(..., gimbal=...)` (Task 3), `GimbalController.commanded_orientation` (Task 4).
- Produces: `Pipeline(..., gimbal_fn=None)` — `gimbal_fn: Callable[[], GimbalOrientation] | None`; `None` preserves today's nadir behaviour exactly.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_pipeline_targets.py`:

```python
def test_gimbal_fn_feeds_geolocation_geometry():
    from uav_target_locator.geolocate import GimbalOrientation

    car = Detection(900, 900, 1100, 1050, 0.8, 0, "car")
    marker = Detection(980, 930, 1020, 970, 0.7, 1, "marker")
    telem = StaticTelemetryProvider(25.0, 121.0, 90.0, 0.0)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    sink_nadir = FakeSink()
    Pipeline(
        reader=object(), detector=FakeDetector([car, marker]), telemetry=telem,
        tracker=TargetTracker(n_frames=1), sink=sink_nadir, min_containment=0.80,
    )._process(frame)

    sink_oblique = FakeSink()
    Pipeline(
        reader=object(), detector=FakeDetector([car, marker]), telemetry=telem,
        tracker=TargetTracker(n_frames=1), sink=sink_oblique, min_containment=0.80,
        gimbal_fn=lambda: GimbalOrientation(pitch_deg=-45.0),
    )._process(frame)

    nadir_est = sink_nadir.calls[0][0]
    oblique_est = sink_oblique.calls[0][0]
    assert nadir_est is not None and nadir_est.valid
    assert oblique_est is not None and oblique_est.valid
    # The commanded orientation must reach the geometry: the same pixel geolocates
    # to a materially different spot under a -45 deg pitch than under nadir.
    # (This bbox sits low in the frame, so the oblique estimate is CLOSER: ~33 m vs ~42 m.)
    assert abs((oblique_est.distance_m or 0.0) - (nadir_est.distance_m or 0.0)) > 5.0
    assert oblique_est.target_lat_deg != nadir_est.target_lat_deg
```

- [ ] **Step 2: Run it to verify it fails**

```bash
$PY -m pytest tests/test_pipeline_targets.py -q
```
Expected: new test FAILS with `TypeError: Pipeline.__init__() got an unexpected keyword argument 'gimbal_fn'`; the three existing tests pass.

- [ ] **Step 3: Implement in `pipeline.py`**

1. Constructor — after `locked_fn=None,` add parameter `gimbal_fn=None,` and after the `self._locked_fn` assignment add:

```python
        # Returns the commanded gimbal orientation for geolocation; None means "assume
        # nadir" (no controllable gimbal). Open loop: commanded, not measured.
        self._gimbal_fn = gimbal_fn
```

2. In `_process`, right after `telem = self._telemetry.get() if self._telemetry else None`, add:

```python
        gimbal = self._gimbal_fn() if self._gimbal_fn is not None else None
```

3. Pass it to both `locate()` calls (raw-detections loop and confirmed-tracks loop):

```python
            est = locate(det, w, h, telem, intr, self._camera_to_body_yaw_offset_deg,
                         gimbal=gimbal)
```

```python
            est = locate(tr.car, w, h, telem, intr, self._camera_to_body_yaw_offset_deg,
                         gimbal=gimbal)
```

- [ ] **Step 4: Wire it in `app.py`**

In the `Pipeline(...)` construction, after the `locked_fn=...` line add:

```python
        gimbal_fn=(gimbal.commanded_orientation if gimbal is not None else None),
```

- [ ] **Step 5: Run the full suite**

```bash
$PY -m pytest tests/ -q
```
Expected: all pass — including `test_locked_gimbal_suppresses_target_output`, which proves ROI lock still yields IDLE.

- [ ] **Step 6: Commit**

```bash
git add src/uav_target_locator/pipeline.py src/uav_target_locator/app.py tests/test_pipeline_targets.py
git commit -m "feat(pipeline): feed commanded gimbal orientation into geolocation"
```

---

### Task 7: Documentation sweep + final verification

**Files:**
- Modify: `CLAUDE.md`
- Modify: `README.md`
- Modify: `docs/gimbal.md`
- Modify: `docs/mavlink.md`

**Interfaces:** none (docs only).

- [ ] **Step 1: Update `CLAUDE.md`**

- Sibling-projects section: delete the `../uav_gps_locate` dependency entry; add in its place: "Geolocation is vendored at `src/uav_target_locator/geolocate/` (upstream reference: `../drone-GPS-locate`, package `target_gps_locate`). Keep vendored files line-comparable to upstream; sync algorithm fixes by diffing against that repo."
- Architecture pipeline diagram: `locate.locate (car bbox + telemetry + intrinsics → GPS via target_gps_locate)` → `locate.locate (car bbox + telemetry + intrinsics + commanded gimbal orientation → GPS via vendored geolocate)`.
- "Geolocation validity gating" bullet: replace "the geolocation assumes a nadir (straight-down) camera" with "the geolocation uses the commanded scan orientation (`gimbal.scan_pitch_deg`, default -90 = nadir); while the gimbal is ROI-locked (`GimbalController.is_locked`) the actual angles are unknown (ArduPilot points the mount, no feedback), so the pipeline nulls the estimate and emits IDLE".
- Dev-environment note "needs editable install of ../uav_gps_locate" (in the Orin install context): remove.

- [ ] **Step 2: Update `README.md`**

- Pipeline bullet: `locate.locate — 由車輛框 + 無人機遙測 + 相機內參推算目標 GPS (演算法來自 target_gps_locate)` → `locate.locate — 由車輛框 + 無人機遙測 + 相機內參 + 雲台指令角度推算目標 GPS (演算法 vendored 於 geolocate/，上游參考 ../drone-GPS-locate)`.
- Deployment line `pip install -e .          # 需先 editable 安裝相依的 ../uav_gps_locate` → `pip install -e .` (drop the comment).
- 相依姊妹專案 section: replace the `target_gps_locate` entry with: `**drone-GPS-locate**(本機 ../drone-GPS-locate)— bbox→GPS 演算法上游參考。演算法已 vendor 進本專案 src/uav_target_locator/geolocate/，不再以套件安裝；演算法修正請在該 repo 開發後 diff 同步進來。`
- Web 監看一節: `雲台鎖定偏離 nadir 期間，地理定位無效` stays true — leave as-is.

- [ ] **Step 3: Update `docs/gimbal.md` and `docs/mavlink.md`**

- `docs/gimbal.md`: document `scan_pitch_deg` (renamed from `nadir_pitch_deg`, legacy key still read); note that the same value drives the command and the geolocation geometry, and that oblique scanning is now supported with automatically inflated `error_radius_m`. Keep the ROI-lock = IDLE explanation. Add the calibration warning: commanded-vs-actual pitch offsets (ArduPilot `MNT1_PITCHMIN/MAX` vs. real PWM travel) translate directly into position error — bench-verify before scoring runs.
- `docs/mavlink.md`: in the geolocation-assumptions section, replace "camera pointed straight down" with "camera at the commanded scan orientation (open-loop trust); `h_acc` grows with obliqueness via the error model". Note the heading fallback (`hdg == 65535` → 0.0) matters more off-nadir.

- [ ] **Step 4: Final verification**

```bash
$PY -m pytest tests/ -q
grep -rn "target_gps_locate\|uav_gps_locate" src/ tests/ README.md CLAUDE.md docs/*.md pyproject.toml
```
Expected: all tests pass; grep hits only the geolocate `__init__.py` docstring attribution and the docs' "upstream reference" mentions of `drone-GPS-locate` (no remaining `uav_gps_locate` references, no external imports).

- [ ] **Step 5: Commit**

```bash
git add CLAUDE.md README.md docs/gimbal.md docs/mavlink.md
git commit -m "docs: vendored geolocate, scan_pitch_deg semantics, oblique scanning"
```

---

## Merge

After all tasks pass review, merge per repo convention:

```bash
git checkout main && git merge --no-ff feat/vendored-geolocation -m "Merge feat/vendored-geolocation: vendored gimbal-aware geolocation"
```

# Gimbal Control (Tarot T-3D VI) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Command the Tarot T-3D VI gimbal through ArduPilot over the existing MAVLink link — hold nadir for geolocation, and let an operator lock/release a confirmed target (ROI) on demand.

**Architecture:** A new `gimbal.py` `GimbalController` builds MAVLink gimbal commands and sends them via the shared `MavlinkLink.send()`. Config gains a default-disabled `gimbal:` block; `app.build()` commands nadir at startup when enabled; `web.py` exposes two operator POST endpoints. No pipeline or algorithm changes.

**Tech Stack:** Python 3.10+, pymavlink (`common` v20: COMMAND_LONG + COMMAND_INT), FastAPI, PyYAML.

## Global Constraints

- Project root: `/mnt/8tb_hdd2/johnson/uav-target-locator`.
- Python interpreter for ALL commands: `P=/mnt/8tb_hdd2/johnson/uav-yolo-detection/.venv/bin/python`
- Run tests from the project root: `PYTHONPATH=src:. $P -m pytest <path> -q`
- Do NOT modify `target_gps_locate` or `dji-control`.
- MAVLink facts (verified against pymavlink `common` v20): `MAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW`=1000, `MAV_CMD_DO_MOUNT_CONTROL`=205, `MAV_CMD_DO_SET_ROI_LOCATION`=195, `MAV_CMD_DO_SET_ROI_NONE`=197, `MAV_MOUNT_MODE_MAVLINK_TARGETING`=2, `MAV_FRAME_GLOBAL`=0. `DO_SET_ROI_LOCATION` must be sent via `command_int_send` (lat/lon as degE7 int32 `x`/`y`), NOT `command_long_send` (float → precision loss). Pitch/yaw and mount-control angles go via `command_long_send`.
- `Settings` gains: `gimbal_enabled: bool`, `gimbal_protocol: str`, `gimbal_nadir_pitch_deg: float`.
- `MavlinkLink.send(builder)` calls `builder(conn)` under a lock; `conn.mav.command_long_send`/`command_int_send` transmit; `conn.target_system`/`conn.target_component` identify the autopilot (fall back to 1).

---

### Task 1: Gimbal controller (`gimbal.py`)

**Files:**
- Create: `src/uav_target_locator/gimbal.py`
- Test: `tests/test_gimbal.py`

**Interfaces:**
- Consumes: `MavlinkLink` (existing).
- Produces: `pitchyaw_kwargs(pitch_deg, yaw_deg=0.0)->dict`, `mount_control_kwargs(pitch_deg)->dict`, `roi_location_kwargs(lat_deg, lon_deg, alt_m)->dict`, and `GimbalController(link, *, protocol="manager", nadir_pitch_deg=-90.0)` with `point_nadir()`, `lock_location(lat_deg, lon_deg, alt_m=0.0)`, `release()`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_gimbal.py`:
```python
from math import isnan

import pytest
from pymavlink.dialects.v20 import common as m

from uav_target_locator.gimbal import (
    pitchyaw_kwargs, mount_control_kwargs, roi_location_kwargs, GimbalController,
)
from uav_target_locator.mavlink_link import MavlinkLink


def test_pitchyaw_kwargs_nadir():
    k = pitchyaw_kwargs(-90.0)
    assert k["command"] == m.MAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW
    assert k["params"][0] == -90.0 and k["params"][1] == 0.0
    assert isnan(k["params"][2]) and isnan(k["params"][3])   # rate fields NaN (angle mode)


def test_mount_control_kwargs_targeting_mode():
    k = mount_control_kwargs(-90.0)
    assert k["command"] == m.MAV_CMD_DO_MOUNT_CONTROL
    assert k["params"][0] == -90.0
    assert k["params"][6] == float(m.MAV_MOUNT_MODE_MAVLINK_TARGETING)


def test_roi_location_kwargs_degE7():
    k = roi_location_kwargs(25.5, 121.5, 0.0)
    assert k["command"] == m.MAV_CMD_DO_SET_ROI_LOCATION
    assert k["frame"] == m.MAV_FRAME_GLOBAL
    assert k["x"] == 255000000 and k["y"] == 1215000000


def test_bad_protocol_raises():
    with pytest.raises(ValueError):
        GimbalController(MavlinkLink("udpin:0.0.0.0:14550"), protocol="nope")


class FakeConn:
    def __init__(self):
        self.target_system = 1
        self.target_component = 1
        self.long = []
        self.int = []
        self.mav = self

    def command_long_send(self, ts, tc, command, conf, *params):
        self.long.append((command, params))

    def command_int_send(self, ts, tc, frame, command, current, auto, *rest):
        self.int.append((frame, command, rest))   # rest = (p1,p2,p3,p4,x,y,z)


def _linked():
    link = MavlinkLink("udpin:0.0.0.0:14550")
    link._conn = FakeConn()          # white-box: simulate a connected link
    return link


def test_point_nadir_manager_sends_pitchyaw():
    link = _linked()
    GimbalController(link, protocol="manager", nadir_pitch_deg=-90.0).point_nadir()
    cmd, params = link._conn.long[0]
    assert cmd == m.MAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW
    assert params[0] == -90.0


def test_point_nadir_mount_sends_mount_control():
    link = _linked()
    GimbalController(link, protocol="mount").point_nadir()
    cmd, _params = link._conn.long[0]
    assert cmd == m.MAV_CMD_DO_MOUNT_CONTROL


def test_lock_location_uses_command_int_degE7():
    link = _linked()
    GimbalController(link).lock_location(25.5, 121.5)
    frame, command, rest = link._conn.int[0]
    assert command == m.MAV_CMD_DO_SET_ROI_LOCATION
    assert rest[4] == 255000000 and rest[5] == 1215000000   # x=lat*1e7, y=lon*1e7


def test_release_clears_roi_then_returns_to_nadir():
    link = _linked()
    GimbalController(link).release()
    cmds = [c for c, _ in link._conn.long]
    assert m.MAV_CMD_DO_SET_ROI_NONE in cmds
    assert m.MAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW in cmds
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /mnt/8tb_hdd2/johnson/uav-target-locator && PYTHONPATH=src:. $P -m pytest tests/test_gimbal.py -q`
Expected: FAIL (`ModuleNotFoundError: No module named 'uav_target_locator.gimbal'`).

- [ ] **Step 3: Write minimal implementation**

Create `src/uav_target_locator/gimbal.py`:
```python
"""Gimbal control for the Tarot T-3D VI via ArduPilot over the shared MavlinkLink.

The Tarot has no software API; it is a PWM/self-stabilising gimbal whose tilt input is wired
to a flight-controller servo output. ArduPilot's Servo Mount converts the MAVLink gimbal
commands below into that PWM. This module only builds and sends the commands.

Two operations: point straight down (nadir, the geolocation-valid orientation) and, on operator
demand, point at a target location (ROI), then release back to nadir. Open-loop: the gimbal
reports no measured angle, so the commanded angle is trusted."""

from __future__ import annotations

from math import nan

from pymavlink.dialects.v20 import common as mavlink2

from .mavlink_link import MavlinkLink

_CMD_PITCHYAW = mavlink2.MAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW       # 1000
_CMD_MOUNT_CONTROL = mavlink2.MAV_CMD_DO_MOUNT_CONTROL           # 205 (legacy)
_CMD_ROI_LOCATION = mavlink2.MAV_CMD_DO_SET_ROI_LOCATION         # 195
_CMD_ROI_NONE = mavlink2.MAV_CMD_DO_SET_ROI_NONE                 # 197
_MOUNT_MODE_MAVLINK = mavlink2.MAV_MOUNT_MODE_MAVLINK_TARGETING  # 2
_FRAME_GLOBAL = mavlink2.MAV_FRAME_GLOBAL                        # 0


def pitchyaw_kwargs(pitch_deg: float, yaw_deg: float = 0.0) -> dict:
    """DO_GIMBAL_MANAGER_PITCHYAW as a COMMAND_LONG param tuple (angle mode; rate fields NaN,
    flags 0, gimbal device id 0 = all)."""
    return {"command": _CMD_PITCHYAW, "params": (pitch_deg, yaw_deg, nan, nan, 0.0, 0.0, 0.0)}


def mount_control_kwargs(pitch_deg: float) -> dict:
    """DO_MOUNT_CONTROL (legacy) as a COMMAND_LONG param tuple; param7 selects MAVLink targeting."""
    return {"command": _CMD_MOUNT_CONTROL,
            "params": (pitch_deg, 0.0, 0.0, 0.0, 0.0, 0.0, float(_MOUNT_MODE_MAVLINK))}


def roi_location_kwargs(lat_deg: float, lon_deg: float, alt_m: float) -> dict:
    """DO_SET_ROI_LOCATION as a COMMAND_INT (lat/lon degE7 int to avoid float precision loss).
    param1 = gimbal device id (0 = all); x=lat*1e7, y=lon*1e7, z=alt metres."""
    return {"command": _CMD_ROI_LOCATION, "frame": _FRAME_GLOBAL,
            "params": (0.0, 0.0, 0.0, 0.0),
            "x": int(round(lat_deg * 1e7)), "y": int(round(lon_deg * 1e7)), "z": float(alt_m)}


class GimbalController:
    def __init__(self, link: MavlinkLink, *, protocol: str = "manager",
                 nadir_pitch_deg: float = -90.0):
        if protocol not in ("manager", "mount"):
            raise ValueError(f"unknown gimbal protocol: {protocol}")
        self._link = link
        self._protocol = protocol
        self._nadir_pitch_deg = nadir_pitch_deg

    def _send_long(self, command: int, params) -> None:
        def builder(conn):
            conn.mav.command_long_send(
                conn.target_system or 1, conn.target_component or 1, command, 0, *params)
        self._link.send(builder)

    def _send_int(self, frame: int, command: int, params, x: int, y: int, z: float) -> None:
        def builder(conn):
            conn.mav.command_int_send(
                conn.target_system or 1, conn.target_component or 1,
                frame, command, 0, 0, *params, x, y, z)
        self._link.send(builder)

    def point_nadir(self) -> None:
        k = pitchyaw_kwargs(self._nadir_pitch_deg) if self._protocol == "manager" \
            else mount_control_kwargs(self._nadir_pitch_deg)
        self._send_long(k["command"], k["params"])

    def lock_location(self, lat_deg: float, lon_deg: float, alt_m: float = 0.0) -> None:
        k = roi_location_kwargs(lat_deg, lon_deg, alt_m)
        self._send_int(k["frame"], k["command"], k["params"], k["x"], k["y"], k["z"])

    def release(self) -> None:
        self._send_long(_CMD_ROI_NONE, (0.0,) * 7)
        self.point_nadir()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /mnt/8tb_hdd2/johnson/uav-target-locator && PYTHONPATH=src:. $P -m pytest tests/test_gimbal.py -q`
Expected: PASS (8 passed).

- [ ] **Step 5: Commit**

```bash
cd /mnt/8tb_hdd2/johnson/uav-target-locator
git add src/uav_target_locator/gimbal.py tests/test_gimbal.py
git commit -m "feat: add Tarot gimbal controller (MAVLink pitchyaw/ROI via shared link)"
```

---

### Task 2: Config (`config.py` + `config.example.yaml`)

**Files:**
- Modify: `src/uav_target_locator/config.py` (add 3 fields + loader lines)
- Modify: `config.example.yaml` (add `gimbal:` block)
- Test: `tests/test_config.py` (append one test)

**Interfaces:**
- Produces new `Settings` fields: `gimbal_enabled: bool`, `gimbal_protocol: str`, `gimbal_nadir_pitch_deg: float`.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_config.py`:
```python
def test_gimbal_defaults(tmp_path):
    s = load_settings(str(tmp_path / "nope.yaml"))
    assert s.gimbal_enabled is False
    assert s.gimbal_protocol == "manager"
    assert s.gimbal_nadir_pitch_deg == -90.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /mnt/8tb_hdd2/johnson/uav-target-locator && PYTHONPATH=src:. $P -m pytest tests/test_config.py::test_gimbal_defaults -q`
Expected: FAIL (`AttributeError: 'Settings' object has no attribute 'gimbal_enabled'`).

- [ ] **Step 3: Write minimal implementation**

In `src/uav_target_locator/config.py`, add three fields to the `Settings` dataclass (after `web_port: int`):
```python
    gimbal_enabled: bool
    gimbal_protocol: str
    gimbal_nadir_pitch_deg: float
```
And in `load_settings`, add these to the `Settings(...)` construction (after `web_port=...`):
```python
        gimbal_enabled=bool(_get(data, ["gimbal", "enabled"], False)),
        gimbal_protocol=str(_get(data, ["gimbal", "protocol"], "manager")),
        gimbal_nadir_pitch_deg=float(_get(data, ["gimbal", "nadir_pitch_deg"], -90.0)),
```

In `config.example.yaml`, append:
```yaml

# Optional: FC-controlled gimbal (e.g. Tarot T-3D VI wired to an ArduPilot servo output).
# Leave disabled unless you have a gimbal ArduPilot can command. See docs/gimbal.md.
gimbal:
  enabled: false
  protocol: manager        # manager (DO_GIMBAL_MANAGER_PITCHYAW) | mount (legacy DO_MOUNT_CONTROL)
  nadir_pitch_deg: -90.0   # straight down = the geolocation-valid orientation
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /mnt/8tb_hdd2/johnson/uav-target-locator && PYTHONPATH=src:. $P -m pytest tests/test_config.py -q`
Expected: PASS (4 passed — the 3 existing + the new one).

- [ ] **Step 5: Commit**

```bash
cd /mnt/8tb_hdd2/johnson/uav-target-locator
git add src/uav_target_locator/config.py config.example.yaml tests/test_config.py
git commit -m "feat: add gimbal config (default disabled)"
```

---

### Task 3: Web endpoints (`web.py`)

**Files:**
- Modify: `src/uav_target_locator/web.py` (add `gimbal=None` param + two POST routes)
- Test: `tests/test_web_gimbal.py`

**Interfaces:**
- Consumes: `pipeline.latest_targets()`, `GimbalController.lock_location`/`release` (Task 1).
- Produces: `create_app(pipeline, fps_cap=30, gimbal=None)`; routes `POST /gimbal/nadir`, `POST /gimbal/lock/{track_id}`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_web_gimbal.py`:
```python
from fastapi.testclient import TestClient

from uav_target_locator.web import create_app


class FakeGimbal:
    def __init__(self):
        self.calls = []

    def lock_location(self, lat, lon, alt=0.0):
        self.calls.append(("lock", lat, lon, alt))

    def release(self):
        self.calls.append(("release",))


class FakePipeline:
    def __init__(self, targets):
        self._targets = targets

    def latest_jpeg(self):
        return None

    def latest_detections(self):
        return []

    def latest_targets(self):
        return self._targets


TARGET = {"track_id": 7, "gps": {"target_lat": 25.5, "target_lon": 121.5}}


def test_lock_known_target_calls_gimbal():
    g = FakeGimbal()
    client = TestClient(create_app(FakePipeline([TARGET]), gimbal=g))
    r = client.post("/gimbal/lock/7")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True and body["track_id"] == 7
    assert g.calls == [("lock", 25.5, 121.5, 0.0)]


def test_lock_unknown_target_reports_error():
    g = FakeGimbal()
    client = TestClient(create_app(FakePipeline([TARGET]), gimbal=g))
    body = client.post("/gimbal/lock/999").json()
    assert body["ok"] is False and body["error"] == "no such target"
    assert g.calls == []


def test_nadir_releases():
    g = FakeGimbal()
    client = TestClient(create_app(FakePipeline([]), gimbal=g))
    body = client.post("/gimbal/nadir").json()
    assert body["ok"] is True and body["state"] == "nadir"
    assert g.calls == [("release",)]


def test_gimbal_disabled_returns_error():
    client = TestClient(create_app(FakePipeline([]), gimbal=None))
    assert client.post("/gimbal/nadir").json() == {"ok": False, "error": "gimbal disabled"}
    assert client.post("/gimbal/lock/7").json() == {"ok": False, "error": "gimbal disabled"}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /mnt/8tb_hdd2/johnson/uav-target-locator && PYTHONPATH=src:. $P -m pytest tests/test_web_gimbal.py -q`
Expected: FAIL (`create_app()` has no `gimbal` kwarg → `TypeError`, or 404 on the routes).

- [ ] **Step 3: Write minimal implementation**

In `src/uav_target_locator/web.py`, change the signature `def create_app(pipeline, fps_cap: int = 30) -> FastAPI:` to:
```python
def create_app(pipeline, fps_cap: int = 30, gimbal=None) -> FastAPI:
```
Then add these two routes immediately after the existing `/targets` route (before `/stream`):
```python
    @app.post("/gimbal/nadir")
    async def gimbal_nadir() -> dict:
        """Release any ROI lock and return the gimbal to nadir (operator control)."""
        if gimbal is None:
            return {"ok": False, "error": "gimbal disabled"}
        gimbal.release()
        return {"ok": True, "state": "nadir"}

    @app.post("/gimbal/lock/{track_id}")
    async def gimbal_lock(track_id: int) -> dict:
        """Point the gimbal at the confirmed target with this track_id (ROI). Nadir scanning
        stops until /gimbal/nadir is called."""
        if gimbal is None:
            return {"ok": False, "error": "gimbal disabled"}
        for t in pipeline.latest_targets():
            if t.get("track_id") == track_id:
                gps = t.get("gps")
                if not gps or gps.get("target_lat") is None:
                    return {"ok": False, "error": "no gps"}
                lat, lon = gps["target_lat"], gps["target_lon"]
                gimbal.lock_location(lat, lon, 0.0)
                return {"ok": True, "state": "locked", "track_id": track_id, "lat": lat, "lon": lon}
        return {"ok": False, "error": "no such target"}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /mnt/8tb_hdd2/johnson/uav-target-locator && PYTHONPATH=src:. $P -m pytest tests/test_web_gimbal.py tests/test_web_targets.py -q`
Expected: PASS (4 gimbal + 1 targets = 5 passed; the existing `/targets` test still passes with the new signature).

- [ ] **Step 5: Commit**

```bash
cd /mnt/8tb_hdd2/johnson/uav-target-locator
git add src/uav_target_locator/web.py tests/test_web_gimbal.py
git commit -m "feat: add operator gimbal endpoints (/gimbal/nadir, /gimbal/lock/{id})"
```

---

### Task 4: App wiring (`app.py`)

**Files:**
- Modify: `src/uav_target_locator/app.py` (construct gimbal when enabled, command nadir, pass to web)
- Test: `tests/test_app_import.py` (unchanged assertion still holds; verify import)

**Interfaces:**
- Consumes: `GimbalController` (Task 1), new `Settings` gimbal fields (Task 2), `create_app(..., gimbal=...)` (Task 3).
- Produces: `build(config_path)` returns `(Settings, Pipeline, gimbal_or_None)`; `main` passes the gimbal to `create_app`.

- [ ] **Step 1: Modify `app.py`**

In `src/uav_target_locator/app.py`, inside `build()`, after the `tracker = TargetTracker(...)` line and before the `pipeline = Pipeline(...)` construction, add:
```python
    gimbal = None
    if link is not None and s.gimbal_enabled:
        from .gimbal import GimbalController
        gimbal = GimbalController(
            link, protocol=s.gimbal_protocol, nadir_pitch_deg=s.gimbal_nadir_pitch_deg,
        )
        gimbal.point_nadir()
        print(f"[locator] gimbal enabled (protocol={s.gimbal_protocol}) -> commanded nadir")
```
Change the end of `build()` from `return s, pipeline` to:
```python
    return s, pipeline, gimbal
```
In `main()`, change `s, pipeline = build(config_path)` to `s, pipeline, gimbal = build(config_path)`, and change `app = create_app(pipeline)` to `app = create_app(pipeline, gimbal=gimbal)`.

- [ ] **Step 2: Verify the app module imports cleanly**

Run: `cd /mnt/8tb_hdd2/johnson/uav-target-locator && PYTHONPATH=src $P -c "import uav_target_locator.app; print('app import OK')"`
Expected: prints `app import OK`.

- [ ] **Step 3: Run the app-import test and the full suite**

Run: `cd /mnt/8tb_hdd2/johnson/uav-target-locator && PYTHONPATH=src:. $P -m pytest tests/ -q`
Expected: PASS — all tests green (48 previous + 8 gimbal + 1 config + 4 web-gimbal = 61 passed).

- [ ] **Step 4: Commit**

```bash
cd /mnt/8tb_hdd2/johnson/uav-target-locator
git add src/uav_target_locator/app.py
git commit -m "feat: wire gimbal into app (nadir at startup, pass to web)"
```

---

### Task 5: Documentation (`docs/gimbal.md`)

**Files:**
- Create: `docs/gimbal.md`
- Modify: `docs/README.md` (add a one-line pointer to gimbal.md in the docs list)

**Interfaces:** none (documentation). Deliverable is the file with the required content.

- [ ] **Step 1: Write `docs/gimbal.md`**

Must contain these sections and facts:
- **Overview:** the Tarot T-3D VI has no software API; it is PWM/self-stabilising. Control is indirect: its tilt PWM input is wired to an ArduPilot servo output, and this project sends MAVLink gimbal commands over the existing link. Default disabled (`gimbal.enabled: false`).
- **Wiring:** Tarot tilt (T) signal → FC AUX/servo output (e.g. AUX1 = `SERVO9`), shared ground. GoPro on the gimbal; the FC↔Orin MAVLink link is the same one used for telemetry (see `docs/mavlink.md`).
- **ArduPilot params:** `MNT1_TYPE = 1` (Servo), set the chosen servo's function to mount pitch and `SERVOx_MIN`/`SERVOx_MAX` PWM to match the T-3D VI tilt travel (range −135°…+45°), `MNT1_PITCH_MIN = -90` / `MNT1_PITCH_MAX = 0`, optional `RCx_OPTION` for a manual pitch knob. Note the exact servo channel/PWM depends on the airframe.
- **Config block:** show the `config.yaml` `gimbal:` block (enabled/protocol/nadir_pitch_deg) and the `protocol` choices (`manager` → `DO_GIMBAL_MANAGER_PITCHYAW` on ArduPilot 4.3+; `mount` → legacy `DO_MOUNT_CONTROL`).
- **Operator endpoints:** `POST /gimbal/nadir` (release → nadir) and `POST /gimbal/lock/{track_id}` (ROI-lock a confirmed target from `/targets`), with `curl` examples against the web port.
- **MAVLink commands used:** nadir = `DO_GIMBAL_MANAGER_PITCHYAW` (or `DO_MOUNT_CONTROL`), lock = `DO_SET_ROI_LOCATION` (COMMAND_INT, lat/lon degE7), release = `DO_SET_ROI_NONE` then nadir.
- **Limitations (call out clearly):** geolocation is valid ONLY at nadir — locking a target tilts the camera and pauses geolocation of new detections until release; the gimbal is OPEN-LOOP (no angle feedback, commanded angle trusted); ROI lock uses `alt=0` (sea level) as a v1 approximation; nadir and lock are mutually exclusive states.
- **Bench verification:** point the link at a MAVLink source (SITL/real FC) and confirm the commands reach ArduPilot / drive the servo (manual — no hardware in the test suite).

- [ ] **Step 2: Add the pointer in `docs/README.md`**

In `docs/README.md`, in the list of docs, add a line pointing to `gimbal.md` (e.g. "`gimbal.md` — optional Tarot gimbal control: hold nadir, operator target-lock").

- [ ] **Step 3: Commit**

```bash
cd /mnt/8tb_hdd2/johnson/uav-target-locator
git add docs/gimbal.md docs/README.md
git commit -m "docs: gimbal wiring, ArduPilot params, endpoints, and limitations"
```

---

## Notes for the implementer

- **Task order:** 1 → 2 → 3 → 4 (4 depends on 1/2/3); 5 is independent (can follow 4). Follow numeric order.
- **No pipeline/algorithm changes** — the gimbal is commanded at startup (nadir) and via the web endpoints only.
- **No flight controller in tests** — everything is verified against a fake link/conn and TestClient.
</content>

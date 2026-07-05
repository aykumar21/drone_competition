# Gimbal Control (Tarot T-3D VI) — Design

**Date:** 2026-07-02
**Project:** `uav-target-locator`
**Status:** Approved design, pending spec review

## Goal

Let `uav-target-locator` command the drone's **Tarot TL3T06 (T-3D VI) 3-axis GoPro gimbal**
through the flight controller, using the MAVLink link the project already owns. Two operations:

1. **Maintain nadir** — command the gimbal to point straight down (pitch −90°), which is the
   camera orientation the geolocation algorithm assumes. Done once at startup and on release.
2. **On-demand target lock** — an operator can command the gimbal to point at a confirmed
   target's GPS (ROI), then release back to nadir.

The Tarot gimbal has **no software API/SDK**; it is a PWM/S-Bus-driven, self-stabilizing gimbal.
Control is therefore indirect: its tilt PWM input is wired to a flight-controller servo output,
ArduPilot's Servo-type Mount converts MAVLink gimbal commands to that PWM, and this project sends
those MAVLink commands over the existing bidirectional `MavlinkLink`.

Non-goals: modifying `target_gps_locate`; supporting off-nadir geolocation (the algorithm still
assumes near-nadir + flat ground — see Limitations); closed-loop angle feedback (the gimbal
provides none).

## Key Decisions (settled during brainstorming)

1. **Indirect control via ArduPilot** — no direct gimbal API exists; commands go through the FC.
2. **Manual/on-demand lock**, not automatic. Nadir scanning is the default; the gimbal only leaves
   nadir when an operator explicitly locks a target, because **nadir and ROI-lock are mutually
   exclusive camera states** (locking pauses geolocation of new detections).
3. **Default disabled** (`gimbal.enabled: false`) so rigs without a controllable gimbal are unaffected.
4. **Modern gimbal-manager protocol by default** (`DO_GIMBAL_MANAGER_PITCHYAW`, `DO_SET_ROI_LOCATION`,
   `DO_SET_ROI_NONE`), with a `protocol: mount` fallback to legacy `DO_MOUNT_CONTROL` for older ArduPilot.
5. **`alt=0` ROI approximation for v1** — the target record carries no altitude; sea-level ROI is
   accurate enough to point a wide GoPro at a car. Documented; refined later if needed.
6. **Open-loop** — the gimbal reports no measured angle; the system trusts the commanded angle.
   Fine for nadir (command −90, trust −90).

## Architecture

Reuses the shared `MavlinkLink` (bidirectional, lock-serialised `send()`). No pipeline changes; the
gimbal is commanded at startup (nadir) and via web endpoints (operator). The web layer reads the
confirmed-target list the pipeline already publishes.

```
                         app.build(): if link and gimbal.enabled -> GimbalController(link).point_nadir()
                                                        │
operator ──HTTP──▶ web: POST /gimbal/lock/{track_id} ──┤ looks up latest_targets()[track_id].gps
                   web: POST /gimbal/nadir ─────────────┤
                                                        ▼
                                        GimbalController ── link.send() ──▶ ArduPilot ──PWM──▶ Tarot tilt
                                          point_nadir / lock_location / release
```

### Component — `src/uav_target_locator/gimbal.py`

```python
class GimbalController:
    def __init__(self, link: MavlinkLink, *, protocol: str = "manager",
                 nadir_pitch_deg: float = -90.0): ...
    def point_nadir(self) -> None:
        """Command pitch = nadir_pitch_deg, yaw 0 (camera straight down)."""
    def lock_location(self, lat_deg: float, lon_deg: float, alt_m: float = 0.0) -> None:
        """Point the gimbal at a geographic location (ROI)."""
    def release(self) -> None:
        """Clear any ROI and return to nadir."""
```

Pure, testable command builders (no I/O), consumed by the methods above:

```python
def pitchyaw_kwargs(pitch_deg: float, yaw_deg: float = 0.0) -> dict     # DO_GIMBAL_MANAGER_PITCHYAW
def mount_control_kwargs(pitch_deg: float) -> dict                       # DO_MOUNT_CONTROL (legacy)
def roi_location_kwargs(lat_deg: float, lon_deg: float, alt_m: float) -> dict   # DO_SET_ROI_LOCATION
```

- `point_nadir` uses `pitchyaw_kwargs` (protocol `manager`) or `mount_control_kwargs` (protocol `mount`),
  sent via `link.send(lambda conn: conn.mav.command_long_send(...))` — the exact `command_long`
  param layout and `MAV_CMD_*` ids are verified against the pymavlink `common` dialect at plan time.
- `lock_location` sends `DO_SET_ROI_LOCATION` (lat/lon as degE7 int32, alt metres).
- `release` sends `DO_SET_ROI_NONE` then `point_nadir()`.
- All sends are best-effort through `link.send` (no-op if no connection), never raising into callers.

### Config (`config.py` + `config.example.yaml`)

```yaml
gimbal:
  enabled: false            # true only on a rig with a FC-controlled gimbal
  protocol: manager         # manager (DO_GIMBAL_MANAGER_PITCHYAW) | mount (legacy DO_MOUNT_CONTROL)
  nadir_pitch_deg: -90.0    # straight down
```

New `Settings` fields: `gimbal_enabled: bool`, `gimbal_protocol: str`, `gimbal_nadir_pitch_deg: float`.

### Wiring (`app.py`)

After the telemetry/sink wiring, if `link is not None and s.gimbal_enabled`:
`gimbal = GimbalController(link, protocol=s.gimbal_protocol, nadir_pitch_deg=s.gimbal_nadir_pitch_deg)`
then `gimbal.point_nadir()`. Pass `gimbal` into `create_app(pipeline, gimbal=gimbal)` (default `None`).

### Web endpoints (`web.py`)

`create_app(pipeline, fps_cap=30, gimbal=None)` gains two routes (only functional when `gimbal` is set):

- `POST /gimbal/nadir` → `gimbal.release()`; returns `{"ok": true, "state": "nadir"}`. If `gimbal is None`
  → `{"ok": false, "error": "gimbal disabled"}` (HTTP 200, explicit).
- `POST /gimbal/lock/{track_id}` → find that `track_id` in `pipeline.latest_targets()`; if present and it
  has a `gps` with `target_lat`/`target_lon`, call `gimbal.lock_location(lat, lon, 0.0)` and return
  `{"ok": true, "state": "locked", "track_id": N, "lat":…, "lon":…}`; if the target/GPS is absent →
  `{"ok": false, "error": "no such target" | "no gps"}`.

## Data Flow (operator locks then releases)

1. Startup: gimbal commanded to nadir; scanning geolocates targets at nadir.
2. Operator sees target `#7` on `/targets`, calls `POST /gimbal/lock/7`.
3. Web reads `latest_targets()`, finds `#7`'s `gps.target_lat/lon`, calls `gimbal.lock_location(...)`
   → `DO_SET_ROI_LOCATION` → ArduPilot slews the gimbal to the point.
4. Geolocation of *new* detections is not valid while off-nadir (documented).
5. Operator calls `POST /gimbal/nadir` → `release()` → `DO_SET_ROI_NONE` + nadir → scanning resumes.

## Error Handling & Edge Cases

- **Gimbal disabled / no link** → controller not constructed; endpoints return `{"ok": false}`; no crash.
- **Unknown `track_id` or target without GPS** → endpoint returns a clear `{"ok": false, "error": …}`.
- **MAVLink send fails** → swallowed by `link.send` (best-effort), logged; endpoints still return ok=true
  for "command sent" semantics (open-loop; there is no ack from this gimbal).
- **Wrong `protocol`** value → `GimbalController.__init__` raises `ValueError` at startup (fail fast).

## Limitations (documented in `docs/gimbal.md`)

- Geolocation is valid **only at nadir**; locking a target tilts the camera and pauses new-target
  geolocation until release.
- **Open-loop**: no measured gimbal angle; commanded angle is trusted.
- ROI lock uses **`alt=0`** (sea level) in v1 — good enough to point a wide GoPro at a car; not survey-grade.
- The Tarot itself has no API; all control is via ArduPilot's Servo Mount (PWM).

## Testing

- `gimbal.py`: unit-test `pitchyaw_kwargs`/`mount_control_kwargs`/`roi_location_kwargs` (command id +
  pitch/yaw values; lat/lon → degE7); and `point_nadir`/`lock_location`/`release` against a fake link
  that records the built `command_long`/ROI messages — no flight controller required. Test the
  `protocol` toggle and the `ValueError` on a bad protocol.
- `config.py`: gimbal defaults (`enabled False`, `protocol "manager"`, `nadir_pitch_deg -90.0`).
- `web.py`: `/gimbal/nadir` and `/gimbal/lock/{track_id}` via `TestClient` with a fake gimbal (records
  calls) and a fake pipeline (`latest_targets` returns a known target) — cover found/lock, unknown id,
  and gimbal-disabled paths.

## Documentation — `docs/gimbal.md`

Tarot tilt-PWM → FC AUX/`SERVO9` wiring; ArduPilot params (`MNT1_TYPE=1` Servo, the servo pitch
function, `MNT1_PITCH_MIN/MAX`, `SERVOx_MIN/MAX` matched to the T-3D VI tilt range −135°…+45°,
optional `RCx_OPTION` for manual); the MAVLink commands used per protocol; the `config.yaml gimbal:`
block; the `/gimbal/nadir` and `/gimbal/lock/{track_id}` endpoints; and the Limitations above.

## Rollout

1. `gimbal.py` + command builders + tests (fake link).
2. Config fields + `config.example.yaml` gimbal block + test.
3. `app.py` wiring (nadir at startup when enabled).
4. `web.py` endpoints + tests.
5. `docs/gimbal.md`.
6. Bench verify against a MAVLink source (SITL / real FC): confirm `DO_GIMBAL_MANAGER_PITCHYAW` and
   `DO_SET_ROI_LOCATION` reach ArduPilot and drive the servo (manual, no hardware here).
```

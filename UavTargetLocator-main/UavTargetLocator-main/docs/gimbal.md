# Gimbal Control (Tarot T-3D VI)

Optional module: hold the camera at a configured scan orientation (`gimbal.scan_pitch_deg`,
nadir by default — fixed oblique angles are also supported) and, on operator demand, point it
at a confirmed target. Default **disabled** (`gimbal.enabled: false`) — rigs without a
controllable gimbal are unaffected.

## Overview

The **Tarot T-3D VI (TL3T06)** 3-axis GoPro gimbal has **no software API or SDK**. It is a
PWM/S-Bus-driven, self-stabilising gimbal: it holds whatever tilt angle its PWM input tells it
to, and stabilises against airframe motion on its own.

Control is therefore **indirect**, via the flight controller:

1. The Tarot's tilt (`T`) signal is wired to an **ArduPilot servo output** (e.g. `AUX1` /
   `SERVO9`).
2. ArduPilot's **Servo-type Mount** (`MNT1_TYPE = 1`) converts MAVLink gimbal commands into the
   PWM pulse width that servo output drives.
3. `uav_target_locator` sends those MAVLink commands over the **same bidirectional MAVLink
   link** already used for telemetry and `CAMERA_TRACKING_GEO_STATUS` (see
   [`mavlink.md`](mavlink.md)) — no second link, no direct connection to the gimbal.

`src/uav_target_locator/gimbal.py`'s `GimbalController` builds and sends three commands:
point nadir, lock a location (ROI), and release back to nadir. It never talks to the Tarot
directly and never receives an angle back from it (open-loop — see Limitations).

## Wiring

- Tarot **tilt (`T`) PWM signal** → flight-controller **AUX/servo output** (e.g. `AUX1`, which
  ArduPilot numbers `SERVO9`). The exact channel depends on the airframe's existing AUX wiring —
  pick a free `SERVOx` output and note its number for the params below.
- **Shared ground** between the Tarot and the FC (standard servo 3-wire: signal/+5V/GND — the
  Tarot's +5V rail is typically its own BEC, not the FC's; do not back-feed the FC).
- The GoPro sits in the Tarot's gimbal cradle as normal.
- The FC↔Orin MAVLink link is unchanged — it's the same link described in
  [`mavlink.md`](mavlink.md) (direct serial or `mavlink-router`/UDP fan-out). No new physical
  link is needed for gimbal control.

## ArduPilot parameters

Set on the flight controller (Mission Planner → Config → Full Parameter List), then reboot the
FC:

| Param | Value | Meaning |
|---|---|---|
| `MNT1_TYPE` | `1` | Mount type = Servo (PWM output, no dedicated gimbal protocol) |
| `SERVOx_FUNCTION` | `7` (Mount1 Tilt/Pitch) | Set on whichever `SERVOx` the Tarot tilt wire is on (e.g. `SERVO9_FUNCTION = 7` for `AUX1`) |
| `SERVOx_MIN` / `SERVOx_MAX` | match the Tarot's PWM range | Calibrate so the PWM endpoints correspond to the T-3D VI's mechanical tilt travel, **−135° … +45°** |
| `MNT1_PITCH_MIN` | `-90` | ArduPilot's commandable pitch floor — clamp to the geolocation-supported scan range, nadir through oblique (do not open it to the Tarot's full −135° mechanical limit) |
| `MNT1_PITCH_MAX` | `0` (0° = level/forward) | ArduPilot's commandable pitch ceiling — set to the geolocation-supported scan range maximum, nadir through oblique. In practice keep the working ceiling meaningfully below 0°: a horizontal ray is rejected by the estimator's horizon guard as invalid, so don't rely on values near level |
| `RCx_OPTION` | optional | Assign a spare RC channel to manual pitch control (a physical override/knob), independent of this software |

The exact servo channel and PWM endpoints depend on the airframe's existing wiring — bench-test
the tilt travel with `SERVO_OUTPUT_RAW` / manual servo test in Mission Planner before trusting
software commands.

## `config.yaml` — the `gimbal:` block

```yaml
gimbal:
  enabled: false            # true only on a rig with a FC-controlled gimbal (see this doc)
  protocol: manager         # manager (DO_GIMBAL_MANAGER_PITCHYAW) | mount (legacy DO_MOUNT_CONTROL)
  scan_pitch_deg: -90.0     # scanning pitch fed to BOTH the gimbal command and the geolocation
                            # geometry; -90 = nadir. Oblique scanning: e.g. -60 (error radius grows).
                            # Legacy key nadir_pitch_deg is still accepted.
  scan_yaw_deg: 0.0         # scan yaw relative to the drone nose (positive = right); fed to BOTH
                            # the gimbal command and the geolocation geometry.
  scan_roll_deg: 0.0        # only commandable with protocol: mount (manager has no roll field;
                            # manager + non-zero roll fails at startup). Open loop, like pitch/yaw.
```

`protocol` selects the MAVLink command family used for nadir/pitch commands:

- **`manager`** (default) — `MAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW`, the modern gimbal-manager
  protocol. Requires **ArduPilot 4.3+**.
- **`mount`** — the legacy `MAV_CMD_DO_MOUNT_CONTROL` command, for ArduPilot versions before
  the gimbal-manager protocol landed.

An unrecognized `protocol` value raises `ValueError` at startup (fail fast, before any command
is sent).

`scan_pitch_deg` (renamed from `nadir_pitch_deg` — the legacy key is still read if present, but
the new key wins when both are set) is the pitch angle (degrees) commanded while scanning.
Leave at `-90.0` for nadir (straight down), or set a fixed oblique angle (e.g. `-60.0`) to scan
forward of straight-down.

The same value feeds two things: the MAVLink pitch command sent to the gimbal (open-loop — see
Limitations), and the geolocation geometry in `locate.locate`/`geolocate`. Because the estimator
now knows the commanded scan orientation rather than always assuming nadir, fixed oblique-angle
scanning is supported end to end — the geometry accounts for the extra ground-projection
distance, and `error_radius_m` (reported to Mission Planner as `h_acc`) grows automatically as
the angle moves away from nadir, reflecting the reduced accuracy of a shallower viewing angle.

`scan_yaw_deg` / `scan_roll_deg` (both default `0.0`) extend the same single-source-of-truth
rule to the other two axes: the configured values are sent in the scan command **and** fed to
the geolocation geometry via `commanded_orientation()`. Yaw is relative to the drone nose
(positive right; the manager command is sent in follow mode, so no frame conversion is needed).
Roll can only be *commanded* through the legacy `mount` protocol — `DO_GIMBAL_MANAGER_PITCHYAW`
has no roll field, so `protocol: manager` with a non-zero `scan_roll_deg` fails at startup.
Note the current rig wires only the Tarot's tilt input to a servo output, so commanded yaw/roll
may not physically move the camera; as with pitch, the commanded value is trusted open-loop.

## Operator endpoints

Available on the same FastAPI web server used for the live view (`web.port`, `8010` by
default — see [`config.example.yaml`](../config.example.yaml)). Both return `{"ok": false, ...}`
(HTTP 200) instead of erroring if the gimbal is disabled.

### `POST /gimbal/nadir`

Releases any active ROI lock and returns the gimbal to nadir. This is the "resume normal
scanning" command.

```bash
curl -X POST http://<orin-host>:8010/gimbal/nadir
# {"ok": true, "state": "nadir"}
```

### `POST /gimbal/lock/{track_id}`

Points the gimbal at a **confirmed target** currently reported by `GET /targets`, by its
`track_id`. Nadir scanning (and geolocation of *new* detections) stops until `/gimbal/nadir` is
called.

```bash
curl -X POST http://<orin-host>:8010/gimbal/lock/7
# {"ok": true, "state": "locked", "track_id": 7, "lat": 25.0341, "lon": 121.5647}
```

Failure cases (still HTTP 200):

- `{"ok": false, "error": "gimbal disabled"}` — no gimbal configured.
- `{"ok": false, "error": "no such target"}` — no confirmed target with that `track_id`.
- `{"ok": false, "error": "no gps"}` — the target exists but has no GPS estimate yet.

## MAVLink commands used

| Action | Command | Notes |
|---|---|---|
| Nadir (protocol `manager`) | `MAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW` | `COMMAND_LONG`; pitch = `scan_pitch_deg`, yaw = 0, rate fields `NaN` (angle mode), gimbal device id 0 (all) |
| Nadir (protocol `mount`) | `MAV_CMD_DO_MOUNT_CONTROL` | `COMMAND_LONG`, legacy; param7 = `MAV_MOUNT_MODE_MAVLINK_TARGETING` |
| Lock (ROI) | `MAV_CMD_DO_SET_ROI_LOCATION` | `COMMAND_INT` (not `COMMAND_LONG`) — lat/lon sent as `int32` degE7 to avoid float precision loss; `z` = altitude metres (`0.0` in v1, see Limitations) |
| Release | `MAV_CMD_DO_SET_ROI_NONE` followed immediately by the nadir command above | Clears the ROI, then re-commands nadir in the same call |

All sends go through the shared `MavlinkLink.send()` (best-effort, lock-serialised, silently
no-ops if there's no connection) — the same object used for telemetry reads and
`CAMERA_TRACKING_GEO_STATUS` writes.

## Limitations

- **Geolocation is valid at the commanded scan orientation; target output is gated while
  ROI-locked.** The vendored `geolocate` estimator takes `scan_pitch_deg` into its geometry, so
  scanning at a fixed oblique angle (not just nadir) is supported — see the `scan_pitch_deg`
  section above. What's still invalid is anything computed **while ROI-locked**:
  `/gimbal/lock/{track_id}` points the gimbal at a target via ArduPilot, open-loop (see below),
  so the actual pitch achieved during a lock is unknown and cannot feed the geometry. To avoid
  streaming garbage to the GCS, the pipeline **suppresses MAVLink target output while the gimbal
  is locked** — `CAMERA_TRACKING_GEO_STATUS` is sent as `IDLE` (tracking inactive) until
  `/gimbal/nadir` releases the lock and scanning resumes at `scan_pitch_deg`. Note the target
  still appears on the `/targets` debug endpoint (it stays confirmed); only the MAVLink emission
  is gated. This gate keys off the gimbal's own lock state, so it applies only when the gimbal is
  enabled and controlled by this system.
- **ROI-lock also slews the vehicle, not just the gimbal.** `DO_SET_ROI_LOCATION` is a
  *vehicle-level* ROI: depending on flight mode and airframe, ArduPilot may yaw the **aircraft
  nose** toward the ROI in addition to pointing the gimbal — so locking a target mid-flight can
  rotate the drone. `/gimbal/nadir` sends `DO_SET_ROI_NONE`, which clears the ROI and restores
  normal yaw control. Confirm the yaw behaviour for your flight mode on the bench before relying
  on lock in flight.
- **Open-loop control.** The Tarot reports no measured gimbal angle back over MAVLink; there is
  no feedback path. The system trusts that the commanded pitch was achieved — there's no way to
  verify it in software. If the mechanical linkage slips or the PWM calibration is off, the
  gimbal will silently be pointed somewhere other than commanded.
- **Commanded-vs-actual pitch offsets translate directly into position error.** The geolocation
  geometry trusts `scan_pitch_deg` as the true camera pitch. If the ArduPilot
  `MNT1_PITCH_MIN`/`MNT1_PITCH_MAX` calibration doesn't match the Tarot's real PWM travel — e.g.
  the servo endpoints imply a few degrees more or less tilt than the mechanism actually reaches —
  every estimate computed at that orientation is silently offset by the difference. This is the
  same open-loop trust problem above, but it matters for accuracy (not just availability) any
  time scanning is off nadir, since the error grows with obliqueness. **Bench-verify the
  commanded pitch against the gimbal's actual mechanical position** (`SERVO_OUTPUT_RAW` plus a
  level/protractor on the Tarot, or at minimum its mechanical detents) before trusting numbers
  from a scoring run.
- **ROI altitude is `alt=0` in v1.** Confirmed targets don't carry an altitude estimate, so
  `lock_location` always sends `alt_m=0.0`. The ROI is sent in the `GLOBAL_RELATIVE_ALT` frame, so
  `0` means **home/takeoff altitude** (a reasonable ground approximation near the launch site),
  not sea level. This is good enough to point a wide-FOV GoPro at a car-sized target, but not
  survey-grade, and will be measurably wrong with significant terrain elevation change.
- **Scanning and lock are mutually exclusive states.** There is no "track while still
  geolocating" mode — the gimbal is either scanning at `scan_pitch_deg` or locked onto one
  operator-selected ROI, never both. This is deliberate (see the design spec) and matches how
  the single MAVLink link and the geolocation algorithm are structured.

## Bench verification (manual — no hardware in the automated test suite)

There is no flight controller in the unit/integration test suite (`gimbal.py`'s command
builders and `web.py`'s two routes are tested against a fake link/gimbal and FastAPI's
`TestClient`). Before trusting this on a rig:

1. Point `mavlink_url` at a live MAVLink source — ArduPilot SITL, or a real FC on the bench —
   with `gimbal.enabled: true`.
2. Start the app and confirm a nadir command goes out at startup (watch `SERVO_OUTPUT_RAW` /
   the gimbal mount status in Mission Planner, or a MAVLink sniffer, for
   `DO_GIMBAL_MANAGER_PITCHYAW`/`DO_MOUNT_CONTROL`).
3. `curl -X POST http://localhost:8010/gimbal/lock/<id>` against a target with a GPS fix and
   confirm `DO_SET_ROI_LOCATION` is sent and the servo output actually moves.
4. `curl -X POST http://localhost:8010/gimbal/nadir` and confirm `DO_SET_ROI_NONE` followed by
   a nadir command, and that the servo returns to the nadir position.
</content>

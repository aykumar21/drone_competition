# MAVLink Integration

The Orin needs **one bidirectional MAVLink link** to the ArduPilot flight controller: it reads
`GLOBAL_POSITION_INT` telemetry (lat/lon/AGL/heading/AMSL) from it and sends
`CAMERA_TRACKING_GEO_STATUS` target reports back on the **same link**. Both directions are
handled by `mavlink_link.MavlinkLink`, which owns a single `mavutil` connection shared between
the telemetry reader thread and `MavlinkTargetSink`.

## Routing options

### Option 1: Orin reads the FC directly over serial

Simplest setup — the Orin talks straight to the FC's telemetry UART (see
[`hardware.md`](hardware.md) for the physical wiring):

```yaml
telemetry: mavlink
mavlink_url: /dev/ttyTHS0,57600     # ArduPilot serial port on the Orin
```

This works standalone, but Mission Planner needs its own separate telemetry radio/link to the
FC if it's also monitoring the aircraft — the Orin's serial connection doesn't share the FC's
port with anything else.

### Option 2: `mavlink-router` / UDP fan-out (Orin + Mission Planner share one stream)

When the FC has a single telemetry stream (e.g. one telemetry radio) that both **Mission
Planner** and the **Orin** need to see, fan it out with `mavlink-router` (or ArduPilot's
built-in SERIALn routing) to a UDP endpoint both consumers connect to:

```yaml
telemetry: mavlink
mavlink_url: udpin:0.0.0.0:14550
```

`mavlink-router` (or the FC/telemetry radio) forwards the FC's MAVLink stream to
`udpin:0.0.0.0:14550` on the Orin (and to Mission Planner's own UDP/serial endpoint). Because
the link is bidirectional and shared, `CAMERA_TRACKING_GEO_STATUS` messages the Orin sends are
carried back out over that **same** link — with a `udpin:` URL, `pymavlink` automatically
targets whichever remote address most recently sent it a packet (the GCS/router), so no
separate return address needs to be configured. This is why `MavlinkLink` is deliberately a
single shared connection rather than separate read/write sockets: with `udpin`, only one
process can bind the port, so the telemetry reader and the target sink must share it
(`MavlinkTargetSink.send_best` calls `MavlinkLink.send`, which serializes transmits with a lock
against the reader thread).

Either routing option is transparent to the rest of the pipeline — only `mavlink_url` changes.

## `CAMERA_TRACKING_GEO_STATUS` field mapping

`mavlink_sink.geo_status_kwargs()` builds the outgoing message (MAVLink common dialect,
message #276, `CAMERA_TRACKING_GEO_STATUS`) from the current `LocationEstimate` and
`DroneTelemetry`:

| Field | Value | Notes |
|---|---|---|
| `tracking_status` | `1` (ACTIVE) if a valid confirmed target exists, else `0` (IDLE) | `_ACTIVE = 1`, `_IDLE = 0` (`CAMERA_TRACKING_STATUS_FLAGS_*`) |
| `lat`, `lon` | target lat/lon, **degrees × 1e7 (degE7)**, integer | `int(round(target_lat_deg * 1e7))` |
| `alt` | **drone AMSL − AGL** | i.e. the target's estimated AMSL altitude, computed as the drone's current AMSL (`latest_amsl_m`, from `GLOBAL_POSITION_INT.alt`) minus the drone's AGL (`DroneTelemetry.agl_altitude_m`) — a flat-ground assumption (target sits at the same ground elevation directly below the drone's home/AGL reference) |
| `h_acc` | `error_radius_m` | horizontal accuracy = the geolocation error-radius estimate |
| `v_acc`, `vel_acc`, `hdg_acc` | `NaN` | unknown / not modeled |
| `vel_n`, `vel_e`, `vel_d` | `0.0` | the target is a **parked car** — zero velocity, not "unknown" |
| `dist` | `distance_m` | ground distance from drone to target |
| `hdg` | **radians**, `math.radians(bearing_deg)` | bearing from drone to target — **note this field is in radians**, not degrees, unlike many other MAVLink heading fields |

When there is no valid confirmed target, the message is still sent (rate-limited) as
`tracking_status=IDLE` with `lat=0, lon=0` and the rest of the numeric fields `NaN` — this
lets Mission Planner immediately see the loss of lock rather than staying stale on the last
good fix.

`MavlinkTargetSink` rate-limits sends to `target_send_hz` (`config.yaml`, default 2.0 Hz) and
always transmits the **single best** confirmed target (`pick_best`), never a list — MAVLink
target reporting is one-target-at-a-time by design here.

## Confirming receipt in Mission Planner

1. Connect Mission Planner to the same MAVLink stream the Orin is on (the FC's radio/serial, or
   the `mavlink-router`/UDP fan-out endpoint).
2. Open **Ctrl+F → MAVLink Inspector** (or the equivalent message-monitor / "Mavlink Inspector"
   panel depending on Mission Planner version).
3. Look for **`CAMERA_TRACKING_GEO_STATUS`** in the message list. While a target is confirmed
   and being tracked, you should see it update at roughly `target_send_hz` with
   `tracking_status = 1`, plausible `lat`/`lon` (compare against the known/surveyed target
   location), and a non-NaN `alt`, `dist`, `hdg`. When no target is locked, it should still
   arrive periodically with `tracking_status = 0`.
4. Cross-check `hdg` is in the sane 0–2π range (radians) if you're eyeballing raw values —
   a value like `6.1` is ~350°, not a bug.

For a no-fly bench check that exercises this whole chain (confirm → geolocate → emit →
receive) using a scripted `GLOBAL_POSITION_INT` feed instead of a real FC, see the MAVLink
loopback check in [`testing.md`](testing.md).

## Geolocation assumptions behind these numbers

The vendored `geolocate` estimator's geometry — and therefore everything reported here —
assumes:

- **The camera at the commanded scan orientation** (open-loop trust): `gimbal.scan_pitch_deg`
  feeds the geometry directly (nadir by default, but a fixed oblique angle is also supported —
  see [`gimbal.md`](gimbal.md)). No pitch/roll compensation beyond that commanded value is
  applied — this project, like the upstream `target_gps_locate` algorithm it vendors, does not
  correct for airframe attitude, and the gimbal reports no measured angle back, so the pitch is
  trusted as commanded, not verified. `h_acc` (`error_radius_m`) grows with obliqueness via the
  error model, so the accuracy Mission Planner sees degrades visibly as `scan_pitch_deg` moves
  away from nadir rather than silently staying optimistic. Note the telemetry heading fallback
  (`hdg == 65535` → `0.0`, in `mavlink_link.py`) matters more the further off nadir the scan
  angle is — near nadir the ray is nearly vertical and a wrong heading barely rotates the ground
  offset, but off-nadir the ray has a larger horizontal component, so the same heading error
  translates into more position error.
- **Flat ground** at the same elevation as the drone's AGL reference (the `alt = AMSL − AGL`
  computation above depends on this).
- **AGL within 60–120 m.** `LocatorConfig`'s default operating band is
  `min_operating_altitude_m = 60.0` / `max_operating_altitude_m = 120.0`. Outside that band, the
  estimate is still produced, but `LocationEstimate.quality_flags` gets an
  `altitude_out_of_range` entry (surfaced via `/detections`/`/targets` in the bench web view, or
  in the target JSON) flagging reduced confidence in the geometry-derived accuracy.

These assumptions, together with the scoring criterion of **≤ 50 m estimated-vs-actual
distance for full credit**, are why calibration (`calibration.md`), correct mounting
(`camera_to_body_yaw_offset_deg`, gimbal/mount alignment), an accurate `scan_pitch_deg` (see
[`gimbal.md`](gimbal.md) — the commanded-vs-actual pitch offset problem), and flying within the
60–120 m AGL band matter for score, not just for "does it work."

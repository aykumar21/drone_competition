# Testing / Bench Bring-up

Bring the system up in this order — each stage validates a layer before you add the next, so a
failure is easy to localize. Do stages 1–3 on the bench before ever touching a real flight
controller or flying.

## 1. Unit tests

```bash
PYTHONPATH=src /mnt/8tb_hdd2/johnson/uav-yolo-detection/.venv/bin/python -m pytest tests/ -q
```

This runs the ported core tests (`confirm`, `tracker`, `mavlink_link`, `mavlink_sink`,
`pipeline` `_process`) plus this project's own `capture`/`config`/`calibrate`/`web` tests — 47
tests as of this writing, all offline (no camera, no FC, no network required). This should be
green before doing anything else; if it isn't, stop and fix it here first — every later stage
builds on this code.

## 2. File/RTSP smoke test (no FC, no MAVLink)

Point `source` at a video file or an RTSP feed and set `telemetry: static` so the pipeline has
fixed, always-valid telemetry without needing a flight controller:

```yaml
source: /path/to/test_clip.mp4      # or an rtsp:// test stream
telemetry: static
static: {lat: 25.033964, lon: 121.564468, agl: 90.0, heading: 0.0}
```

```bash
PYTHONPATH=src /mnt/8tb_hdd2/johnson/uav-yolo-detection/.venv/bin/python -m uav_target_locator config.yaml
```

With `web.enabled: true` (the default), open the live view and poll the JSON endpoints:

```bash
curl http://localhost:8010/detections
curl http://localhost:8010/targets
```

`/detections` shows every raw detection (with GPS estimates once telemetry is available);
`/targets` shows only confirmed marker-on-car targets that survived tracking. This stage
validates capture → detect → confirm → track → locate end-to-end, without MAVLink in the loop
at all. If the test footage has no marker-on-car scene in it, `/detections` will show raw boxes
but `/targets` will correctly stay empty — that's expected, not a bug (see stage 3's note).

## 3. MAVLink loopback check (no flying, exercises the full MAVLink round-trip)

This validates the confirm → geolocate → emit chain against a **real MAVLink socket**, without
a flight controller or an aircraft. Run the pipeline with `telemetry: mavlink` pointed at a
local UDP endpoint:

```yaml
telemetry: mavlink
mavlink_url: udpin:0.0.0.0:14550
```

Then, in a second process/terminal, run a small pymavlink helper that plays the role of the
flight controller: it sends `GLOBAL_POSITION_INT` telemetry to the same UDP endpoint the
pipeline is listening on, and listens for the `CAMERA_TRACKING_GEO_STATUS` the pipeline sends
back. A minimal version:

```python
# scripts/mavlink_loopback.py (bench-only helper, not part of the package)
import time
from pymavlink import mavutil

conn = mavutil.mavlink_connection("udpout:127.0.0.1:14550")  # feeds the pipeline's udpin listener

while True:
    conn.mav.global_position_int_send(
        time_boot_ms=int(time.time() * 1000) & 0xFFFFFFFF,
        lat=int(25.033964 * 1e7), lon=int(121.564468 * 1e7),
        alt=105000, relative_alt=90000,      # mm AMSL, mm AGL
        vx=0, vy=0, vz=0, hdg=0,
    )
    msg = conn.recv_match(type="CAMERA_TRACKING_GEO_STATUS", blocking=False)
    if msg:
        print(msg)
    time.sleep(0.5)
```

Run the pipeline (`python -m uav_target_locator config.yaml`) and the loopback helper side by
side and watch for `CAMERA_TRACKING_GEO_STATUS` messages arriving at the helper — this
confirms telemetry is being consumed, and that the shared `MavlinkLink` can transmit back on
the same `udpin` socket it's receiving on (see [`mavlink.md`](mavlink.md) for why this needs to
be one shared connection).

**Important:** for `/targets` (and therefore `CAMERA_TRACKING_GEO_STATUS` with
`tracking_status=ACTIVE`) to ever populate, `source` must be footage that **actually contains a
confirmable red-X marker on a car** — synthetic/scripted telemetry alone does not manufacture a
target. If you only need to prove the MAVLink plumbing works (not the vision), it's normal and
expected to see `tracking_status=IDLE` messages arriving steadily with no active target; that
still proves the round-trip. To see an ACTIVE target, use test footage from
`uav-yolo-detection`'s dataset/validation clips (or real bench footage) that contains the
marker-on-car scene, alongside static or loopback telemetry with a plausible AGL (60–120 m —
see [`mavlink.md`](mavlink.md)).

## 4. Ground-truth accuracy check (the scoring criterion)

Once the plumbing (stages 1–3) is proven, validate actual geolocation accuracy against a known
answer:

1. Position the GoPro at a **known, measured height** (within the 60–120 m operating AGL band —
   or scaled appropriately for a bench/pole test) above a target whose **GPS position has been
   independently surveyed** (e.g. a handheld GPS/RTK fix, or a known landmark coordinate).
2. Keep the camera **near-nadir** (pointing straight down) and the ground **flat** between the
   camera and the target, matching the vendored `geolocate` module's geometry assumptions (see
   [`mavlink.md`](mavlink.md)).
3. Run the pipeline with telemetry (static, matching the actual height/heading of the rig, or
   live MAVLink if flying/on a pole with a real FC) and let it confirm and geolocate the
   target.
4. Compare the estimated lat/lon (from `/targets`, or the `CAMERA_TRACKING_GEO_STATUS`
   `lat`/`lon` fields observed in Mission Planner's MAVLink Inspector) against the surveyed
   ground truth using a haversine/great-circle distance.
5. **Pass criterion: estimated-vs-actual distance ≤ 50 m** — this is the scoring threshold for
   full geolocation credit in the competition. Repeat at a few different heights within
   60–120 m AGL and a few different off-nadir target positions within the frame to characterize
   error as a function of altitude and edge-of-frame distortion (calibration quality directly
   affects this — see [`calibration.md`](calibration.md)). Teams configuring a fixed oblique
   `gimbal.scan_pitch_deg` should also repeat this ground-truth accuracy validation at that
   actual commanded pitch, not only near-nadir, since the geometry and error model both change
   with the scan angle.

# Hardware

The rig is: **GoPro (video) → USB → Jetson Orin (compute) → serial/UART → ArduPilot flight
controller (FC) → Mission Planner (GCS, on the ground)**. This doc covers the two supported
ways to get GoPro video into the Orin over USB, the Orin's power/thermal envelope, and the
FC↔Orin link that carries MAVLink.

`capture.FrameSource` (`src/uav_target_locator/capture.py`) is source-agnostic: it accepts a
V4L2 device (int index or `/dev/videoN`), a stream URL (`rtsp://`, `udp://`, `http://`), or a
GStreamer pipeline string (anything containing `!`). Both GoPro-over-USB paths below map onto
one of these.

## Path A (recommended): HDMI → USB capture card (UVC)

GoPro HDMI-out → a UVC (USB Video Class) HDMI-to-USB capture dongle → the dongle enumerates as
a standard V4L2 webcam on the Orin, typically `/dev/video0`.

- Config: `source: 0` (or the explicit device path, `source: /dev/video0`). `FrameSource` opens
  it with `cv2.CAP_V4L2` and sets a 1-frame capture buffer, so the pipeline always sees the
  newest frame instead of accumulating latency.
- **The GoPro must output clean HDMI** — no on-screen overlay (battery icon, recording dot,
  Wi-Fi/GPS status, etc.) burned into the frame the detector sees. On recent GoPro firmware
  this is the **HDMI Output → "Live"** setting (as opposed to "Monitor", which overlays the
  camera UI). Turn off any on-screen display / status icon option.
- **Pick a resolution/frame rate that matches your calibration.** The GoPro's output
  resolution (and its Linear/Wide/SuperView lens mode — see [`calibration.md`](calibration.md))
  changes the intrinsics; if the live output doesn't match what you calibrated with, the
  distortion correction (and therefore the geolocation) will be wrong.
- Lowest, most deterministic latency of the two paths — this is why it's the recommended path
  for flight.
- Identify the device with `v4l2-ctl --list-devices` or `ls /dev/video*` after plugging in the
  capture card; confirm the format/resolution it advertises with
  `v4l2-ctl -d /dev/video0 --list-formats-ext`.

## Path B: GoPro Webcam mode

GoPro USB-C cable directly into the Orin's USB port, with the GoPro switched into **Webcam
mode**. On Linux the GoPro does **not** show up as a V4L2 UVC device this way — it enumerates
as a **USB network interface (RNDIS/CDC-NCM)** and streams video as a UDP/RTSP endpoint that
the GoPro's onboard webcam firmware serves on that virtual network link (the exact URL depends
on GoPro firmware version; consult the GoPro Webcam-mode docs for the current default, and
verify it with a manual `ffplay`/`vlc` test before wiring it into the config).

- Bridge it into something `FrameSource` can open:
  - Point `source:` directly at the stream URL if it's RTSP/UDP that OpenCV's FFmpeg backend
    can read (`source: udp://@:8554` / `source: rtsp://...`, handled via `cv2.CAP_FFMPEG`), or
  - Re-muxer/relay it with **ffmpeg** into a form the Orin consumes more reliably, or
  - Feed it through **v4l2loopback** to present it as a fake `/dev/videoN` device, so the same
    `source: 0`-style config works as in Path A.
- **Latency is higher and more variable than the capture card** — Webcam mode goes through the
  GoPro's own encode/USB-network/decode stack rather than a raw HDMI UVC bridge. Expect
  noticeably more end-to-end lag and occasional stream drops; `FrameSource`'s auto-reconnect
  (exponential backoff, up to 5 s) covers drops but does not fix the added latency.
  Use this path when a capture card isn't available or as a bench-testing fallback; prefer
  Path A for flight.
- Same clean-frame and resolution/lens-mode-matches-calibration caveats as Path A apply.

## Orin power and thermals

- Run the Orin from the airframe's regulated power rail sized for its peak draw under a live
  RT-DETR inference + MAVLink + (optional) MJPEG-serving workload — don't share a marginal BEC
  with other high-draw payloads.
- Provide airflow / a heatsink-fan combo appropriate to the enclosure; sustained inference at
  high clocks under a hot enclosure will hit thermal throttling and stall frames, which shows
  up as target-tracking gaps (mitigated by, but not a substitute for, the tracker's
  `max_misses` sticky-confirmation window).
- Prefer the Orin's max-performance power mode for the mission profile; validate current draw
  against your battery/BEC budget before first flight.
- Keep other heavy CPU/IO work (large file transfers, package installs, `apt`/`pip` operations)
  off the Orin while it is doing a live inference job — see the "don't run heavy CPU/IO during
  a live GPU job" note in [`deployment.md`](deployment.md).

## FC ↔ Orin link (MAVLink)

The Orin needs a bidirectional MAVLink link to the ArduPilot FC to both **read telemetry**
(`GLOBAL_POSITION_INT`: lat/lon/AGL/heading/AMSL) and **send** `CAMERA_TRACKING_GEO_STATUS`
target reports. Two common physical options:

- **Direct serial**: an FC UART wired to one of the Orin's serial headers
  (`/dev/ttyTHS0`/`/dev/ttyTHS1`, ...) at the FC's telemetry baud rate (typically 57600 for a
  standard telemetry port). Config: `mavlink_url: /dev/ttyTHS0,57600`.
- **UART-to-USB adapter**: if a native Orin serial header isn't wired up, an FC UART → USB-TTL
  adapter → an Orin USB port works identically; it just shows up as `/dev/ttyUSB0` (or similar)
  instead of `/dev/ttyTHS*`.

See [`mavlink.md`](mavlink.md) for the alternative UDP/`mavlink-router` routing (needed when
Mission Planner and the Orin must both see the same telemetry stream), the
`CAMERA_TRACKING_GEO_STATUS` field mapping, and how to confirm receipt in Mission Planner.

# Deployment (Jetson Orin)

## Building the TensorRT engine — ON the Orin

The detector (`detector.py`) accepts either a `.pt` (Ultralytics/RT-DETR checkpoint, used on
the dev box) or a TensorRT `.engine` (used on the Orin for real-time inference). The RT-DETR
weights themselves come from `../uav-yolo-detection` (see [`README.md`](README.md)).

**TensorRT engines are architecture- and TensorRT-version-specific.** An engine built on a dev
box GPU (or even a different Jetson/TensorRT/CUDA version) **will not load** on the Orin.
**Always build the engine on the Orin it will run on**, right before deploying — never copy an
`.engine` file from the dev box.

On the Orin, with the trained `best.pt` (copied over, or produced by `uav-yolo-detection`'s
export step) in place:

```bash
yolo export model=best.pt format=engine half=True imgsz=1280 nms=True
```

- `half=True` — FP16, the right precision/throughput tradeoff for Orin.
- `imgsz=1280` — must match the `imgsz` the model was trained/exported for (the marker is a
  small object, so this project trains and infers at a deliberately high resolution — keep
  train/export/runtime `imgsz` consistent).
- `nms=True` — bakes NMS into the engine.
- (An `int8=True` quantized variant is also possible if you need more throughput and have a
  calibration dataset — see `uav-yolo-detection`'s own export docs — but `half=True` FP16 is
  the default/recommended path here.)

This produces `best.engine` next to `best.pt`. Point the runtime config at it:

```yaml
model: best.engine
```

(`config.example.yaml` ships pointing `model:` at the dev-box `.pt` path under
`../uav-yolo-detection/runs/detect/rtdetr_v5/weights/best.pt` — swap this line for the
Orin-local `.engine` path in your deployed `config.yaml`.)

## Running as a systemd service (autostart on boot)

Create `/etc/systemd/system/uav-target-locator.service`:

```ini
[Unit]
Description=uav-target-locator onboard runtime
After=network.target

[Service]
Type=simple
WorkingDirectory=/opt/uav-target-locator
ExecStart=/opt/uav-target-locator/.venv/bin/python -m uav_target_locator /etc/uav-target-locator/config.yaml
Restart=always
RestartSec=2
User=orin
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
```

Notes:
- `WorkingDirectory` should be the project checkout on the Orin (adjust the path to match your
  install location).
- `ExecStart` invokes the same `python -m uav_target_locator <config>` entry point used on the
  dev box — point it at the venv's interpreter and an absolute config path
  (`/etc/uav-target-locator/config.yaml`, kept outside the checkout so it's not overwritten by
  a code update).
- `Restart=always` — recover automatically from a crash (e.g. GoPro disconnect that outlives
  `FrameSource`'s own reconnect backoff, MAVLink socket errors, unexpected exceptions).
- `After=network.target` — start once basic networking is up, relevant if `mavlink_url` uses a
  UDP endpoint (`udpin:0.0.0.0:14550`) that depends on the network stack being ready, or if the
  web view (`web.enabled: true`) needs to bind `0.0.0.0`.

Enable and start it:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now uav-target-locator.service
```

## Logs

The service prints structured, prefixed log lines to stdout/stderr (`[locator] ...`,
`[capture] ...`, `[mavlink-link] ...`) — with the `StandardOutput=journal` /
`StandardError=journal` directives above, these land in the systemd journal:

```bash
journalctl -u uav-target-locator.service -f          # follow live
journalctl -u uav-target-locator.service --since today
```

There is no separate log file by default; redirect `ExecStart`'s output elsewhere (or add a
`StandardOutput=append:/var/log/uav-target-locator.log` directive) if a plain file is preferred
for post-mission analysis.

## Don't run heavy CPU/IO during a live GPU job

Carried over from `uav-yolo-detection`'s own deployment guidance: **avoid heavy CPU/IO work
(`apt`/`pip`/`uv` operations, large file copies or unzips, etc.) on the Orin while the
detection pipeline is actively running.** Inference is latency-sensitive and shares the Orin's
CPU, memory bandwidth, and disk/IO with whatever else is running; a concurrent heavy job can
starve the capture/inference/MAVLink threads and cause dropped frames, tracking gaps, or
missed `CAMERA_TRACKING_GEO_STATUS` sends. Do software updates, log pulls, and file transfers
either before arming/flying or after the service is stopped, not while it's live.

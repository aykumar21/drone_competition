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

    # Validate intrinsics up front so we fail at startup, not silently on the first frame.
    # A GoPro needs a real calibration file (large barrel distortion); the FOV pinhole
    # fallback is a coarse last resort and is announced loudly.
    if s.intrinsics_json:
        from .intrinsics import load_intrinsics_json
        load_intrinsics_json(s.intrinsics_json)   # raises FileNotFoundError/ValueError if bad
        print(f"[locator] intrinsics: {s.intrinsics_json}")
    else:
        fov = s.hfov_deg if s.hfov_deg is not None else 82.1
        print(f"[locator] WARNING: no intrinsics_json set -> coarse FOV pinhole "
              f"(hfov={fov} deg, no distortion). Discouraged for GoPro; edge geolocation will be biased.")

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

    gimbal = None
    if link is not None and s.gimbal_enabled:
        from .gimbal import GimbalController
        gimbal = GimbalController(
            link, protocol=s.gimbal_protocol, scan_pitch_deg=s.gimbal_scan_pitch_deg,
            scan_yaw_deg=s.gimbal_scan_yaw_deg, scan_roll_deg=s.gimbal_scan_roll_deg,
        )
        gimbal.point_scan()
        print(f"[locator] gimbal enabled (protocol={s.gimbal_protocol}) -> commanded scan "
              f"pitch={s.gimbal_scan_pitch_deg} yaw={s.gimbal_scan_yaw_deg} "
              f"roll={s.gimbal_scan_roll_deg}")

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
        camera_to_body_yaw_offset_deg=s.camera_to_body_yaw_offset_deg,
        locked_fn=(gimbal.is_locked if gimbal is not None else None),
        gimbal_fn=(gimbal.commanded_orientation if gimbal is not None else None),
    ).start()
    return s, pipeline, gimbal


def main(config_path: str = "config.yaml") -> None:
    s, pipeline, gimbal = build(config_path)
    if s.web_enabled:
        app = create_app(pipeline, gimbal=gimbal)
        print(f"[locator] bench view at http://<orin-ip>:{s.web_port}")
        uvicorn.run(app, host=s.web_host, port=s.web_port, log_level="info")
    else:
        print("[locator] running headless (web disabled). Ctrl+C to stop.")
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            pipeline.stop()

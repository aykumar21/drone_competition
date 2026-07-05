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
    gimbal_enabled: bool
    gimbal_protocol: str
    gimbal_scan_pitch_deg: float
    gimbal_scan_yaw_deg: float
    gimbal_scan_roll_deg: float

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
        gimbal_enabled=bool(_get(data, ["gimbal", "enabled"], False)),
        gimbal_protocol=str(_get(data, ["gimbal", "protocol"], "manager")),
        gimbal_scan_pitch_deg=float(_get(data, ["gimbal", "scan_pitch_deg"],
                                         _get(data, ["gimbal", "nadir_pitch_deg"], -90.0))),
        gimbal_scan_yaw_deg=float(_get(data, ["gimbal", "scan_yaw_deg"], 0.0)),
        gimbal_scan_roll_deg=float(_get(data, ["gimbal", "scan_roll_deg"], 0.0)),
    )

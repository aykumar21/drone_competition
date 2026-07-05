import os
import textwrap

from uav_target_locator.config import load_settings

YAML = textwrap.dedent("""
    source: /dev/video0
    model: /models/best.pt
    device: "0"
    conf: 0.3
    imgsz: 1280
    intrinsics_json: gopro.json
    hfov_deg: null
    camera_to_body_yaw_offset_deg: 0.0
    telemetry: mavlink
    mavlink_url: /dev/ttyTHS0,57600
    telemetry_timeout_s: 3.0
    static: {lat: 25.0, lon: 121.0, agl: 90.0, heading: 0.0}
    confirm: {min_containment: 0.8, min_marker_conf: 0.3, min_car_conf: 0.25}
    track: {confirm_frames: 3, max_misses: 5}
    target_mavlink: true
    target_send_hz: 2.0
    web: {enabled: true, host: 0.0.0.0, port: 8010, jpeg_quality: 80}
""")


def _write(tmp_path, text):
    p = tmp_path / "config.yaml"
    p.write_text(text)
    return str(p)


def test_loads_yaml_values(tmp_path):
    s = load_settings(_write(tmp_path, YAML))
    assert s.source == "/dev/video0"
    assert s.model_path == "/models/best.pt"
    assert s.imgsz == 1280
    assert s.intrinsics_json == "gopro.json"
    assert s.hfov_deg is None
    assert s.telemetry_source == "mavlink"
    assert s.mavlink_url == "/dev/ttyTHS0,57600"
    assert s.static_lat == 25.0 and s.static_agl == 90.0
    assert s.min_containment == 0.8 and s.min_car_conf == 0.25
    assert s.confirm_frames == 3 and s.track_max_misses == 5
    assert s.target_mavlink is True and s.target_send_hz == 2.0
    assert s.web_enabled is True and s.web_port == 8010
    assert s.device_arg == 0


def test_env_overrides_win(tmp_path):
    cfg = _write(tmp_path, YAML)
    os.environ["UAV_SOURCE"] = "2"
    os.environ["UAV_MAVLINK_URL"] = "udpin:0.0.0.0:14550"
    try:
        s = load_settings(cfg)
        assert s.source == "2"
        assert s.mavlink_url == "udpin:0.0.0.0:14550"
    finally:
        del os.environ["UAV_SOURCE"]
        del os.environ["UAV_MAVLINK_URL"]


def test_missing_file_uses_defaults(tmp_path):
    s = load_settings(str(tmp_path / "nope.yaml"))
    assert s.telemetry_source == "none"
    assert s.imgsz == 1280
    assert s.device_arg == 0


def test_gimbal_defaults(tmp_path):
    s = load_settings(str(tmp_path / "nope.yaml"))
    assert s.gimbal_enabled is False
    assert s.gimbal_protocol == "manager"
    assert s.gimbal_scan_pitch_deg == -90.0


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


def test_gimbal_scan_yaw_roll_defaults(tmp_path):
    s = load_settings(_write(tmp_path, YAML))
    assert s.gimbal_scan_yaw_deg == 0.0
    assert s.gimbal_scan_roll_deg == 0.0


def test_gimbal_scan_yaw_roll_from_yaml(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("gimbal:\n  scan_yaw_deg: 15.0\n  scan_roll_deg: -2.5\n")
    s = load_settings(str(p))
    assert s.gimbal_scan_yaw_deg == 15.0
    assert s.gimbal_scan_roll_deg == -2.5

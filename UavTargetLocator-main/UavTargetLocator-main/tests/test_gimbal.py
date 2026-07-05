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
    assert k["frame"] == m.MAV_FRAME_GLOBAL_RELATIVE_ALT   # z=0 -> home altitude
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


def test_point_scan_manager_sends_pitchyaw():
    link = _linked()
    GimbalController(link, protocol="manager", scan_pitch_deg=-90.0).point_scan()
    cmd, params = link._conn.long[0]
    assert cmd == m.MAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW
    assert params[0] == -90.0


def test_point_scan_mount_sends_mount_control():
    link = _linked()
    GimbalController(link, protocol="mount").point_scan()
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


def test_lock_state_tracks_locked_and_nadir():
    gc = GimbalController(_linked())
    assert gc.is_locked() is False           # starts at nadir (not locked)
    gc.lock_location(25.5, 121.5)
    assert gc.is_locked() is True            # locked onto an ROI
    gc.release()
    assert gc.is_locked() is False           # release -> nadir clears the lock
    gc.lock_location(25.5, 121.5)
    gc.point_scan()
    assert gc.is_locked() is False           # explicit nadir also clears the lock


def test_commanded_orientation_reports_scan_pitch():
    gc = GimbalController(_linked(), scan_pitch_deg=-60.0)
    o = gc.commanded_orientation()
    assert o.pitch_deg == -60.0
    assert o.yaw_deg == 0.0
    assert o.roll_deg == 0.0


def test_commanded_orientation_default_is_nadir():
    o = GimbalController(_linked()).commanded_orientation()
    assert o.pitch_deg == -90.0


def test_pitchyaw_kwargs_passes_yaw():
    k = pitchyaw_kwargs(-60.0, yaw_deg=15.0)
    assert k["params"][0] == -60.0 and k["params"][1] == 15.0


def test_mount_control_kwargs_roll_and_yaw():
    k = mount_control_kwargs(-60.0, roll_deg=-2.5, yaw_deg=15.0)
    assert k["params"][0] == -60.0     # param1 = pitch
    assert k["params"][1] == -2.5      # param2 = roll
    assert k["params"][2] == 15.0      # param3 = yaw


def test_manager_with_nonzero_roll_raises():
    with pytest.raises(ValueError):
        GimbalController(_linked(), protocol="manager", scan_roll_deg=5.0)


def test_point_scan_manager_sends_configured_yaw():
    link = _linked()
    GimbalController(link, protocol="manager", scan_pitch_deg=-60.0,
                     scan_yaw_deg=15.0).point_scan()
    cmd, params = link._conn.long[0]
    assert cmd == m.MAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW
    assert params[0] == -60.0 and params[1] == 15.0


def test_point_scan_mount_sends_configured_roll_yaw():
    link = _linked()
    GimbalController(link, protocol="mount", scan_pitch_deg=-60.0,
                     scan_yaw_deg=15.0, scan_roll_deg=-2.5).point_scan()
    cmd, params = link._conn.long[0]
    assert cmd == m.MAV_CMD_DO_MOUNT_CONTROL
    assert params[0] == -60.0 and params[1] == -2.5 and params[2] == 15.0


def test_commanded_orientation_reports_yaw_roll():
    gc = GimbalController(_linked(), protocol="mount", scan_pitch_deg=-60.0,
                          scan_yaw_deg=15.0, scan_roll_deg=-2.5)
    o = gc.commanded_orientation()
    assert o.pitch_deg == -60.0
    assert o.yaw_deg == 15.0
    assert o.roll_deg == -2.5

"""Gimbal control for the Tarot T-3D VI via ArduPilot over the shared MavlinkLink.

The Tarot has no software API; it is a PWM/self-stabilising gimbal whose tilt input is wired
to a flight-controller servo output. ArduPilot's Servo Mount converts the MAVLink gimbal
commands below into that PWM. This module only builds and sends the commands.

Two operations: point at the configured scan pitch (default nadir, the geolocation-valid
orientation) and, on operator demand, point at a target location (ROI), then release back to
nadir. Open-loop: the gimbal reports no measured angle, so the commanded angle is trusted."""

from __future__ import annotations

from math import nan

from pymavlink.dialects.v20 import common as mavlink2

from .mavlink_link import MavlinkLink
from .geolocate import GimbalOrientation

_CMD_PITCHYAW = mavlink2.MAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW       # 1000
_CMD_MOUNT_CONTROL = mavlink2.MAV_CMD_DO_MOUNT_CONTROL           # 205 (legacy)
_CMD_ROI_LOCATION = mavlink2.MAV_CMD_DO_SET_ROI_LOCATION         # 195
_CMD_ROI_NONE = mavlink2.MAV_CMD_DO_SET_ROI_NONE                 # 197
_MOUNT_MODE_MAVLINK = mavlink2.MAV_MOUNT_MODE_MAVLINK_TARGETING  # 2
_FRAME_GLOBAL = mavlink2.MAV_FRAME_GLOBAL                        # 0 (alt = AMSL)
_FRAME_GLOBAL_RELATIVE_ALT = mavlink2.MAV_FRAME_GLOBAL_RELATIVE_ALT   # 3 (alt = above home)


def pitchyaw_kwargs(pitch_deg: float, yaw_deg: float = 0.0) -> dict:
    """DO_GIMBAL_MANAGER_PITCHYAW as a COMMAND_LONG param tuple (angle mode; rate fields NaN,
    flags 0, gimbal device id 0 = all)."""
    return {"command": _CMD_PITCHYAW, "params": (pitch_deg, yaw_deg, nan, nan, 0.0, 0.0, 0.0)}


def mount_control_kwargs(pitch_deg: float, roll_deg: float = 0.0, yaw_deg: float = 0.0) -> dict:
    """DO_MOUNT_CONTROL (legacy) as a COMMAND_LONG param tuple (param1=pitch, param2=roll,
    param3=yaw; param7 selects MAVLink targeting)."""
    return {"command": _CMD_MOUNT_CONTROL,
            "params": (pitch_deg, roll_deg, yaw_deg, 0.0, 0.0, 0.0, float(_MOUNT_MODE_MAVLINK))}


def roi_location_kwargs(lat_deg: float, lon_deg: float, alt_m: float) -> dict:
    """DO_SET_ROI_LOCATION as a COMMAND_INT (lat/lon degE7 int to avoid float precision loss).
    param1 = gimbal device id (0 = all); x=lat*1e7, y=lon*1e7, z=alt metres. Frame is
    GLOBAL_RELATIVE_ALT so z=0 means home/takeoff altitude (a far better ground approximation
    than sea level for a target near the launch elevation)."""
    return {"command": _CMD_ROI_LOCATION, "frame": _FRAME_GLOBAL_RELATIVE_ALT,
            "params": (0.0, 0.0, 0.0, 0.0),
            "x": int(round(lat_deg * 1e7)), "y": int(round(lon_deg * 1e7)), "z": float(alt_m)}


class GimbalController:
    def __init__(self, link: MavlinkLink, *, protocol: str = "manager",
                 scan_pitch_deg: float = -90.0, scan_yaw_deg: float = 0.0,
                 scan_roll_deg: float = 0.0):
        if protocol not in ("manager", "mount"):
            raise ValueError(f"unknown gimbal protocol: {protocol}")
        if protocol == "manager" and scan_roll_deg != 0.0:
            raise ValueError(
                "gimbal protocol 'manager' (DO_GIMBAL_MANAGER_PITCHYAW) cannot command roll; "
                "use protocol: mount or set scan_roll_deg: 0")
        self._link = link
        self._protocol = protocol
        self._scan_pitch_deg = scan_pitch_deg
        self._scan_yaw_deg = scan_yaw_deg
        self._scan_roll_deg = scan_roll_deg
        self._locked = False   # True while pointed at an ROI (geolocation invalid)

    def is_locked(self) -> bool:
        """True while the gimbal is aimed at a target ROI (i.e. NOT at the configured scan
        orientation). The pipeline uses this to suppress invalid target output while locked."""
        return self._locked

    def commanded_orientation(self) -> GimbalOrientation:
        """Last commanded scan orientation (open loop: trusted, not measured). Only
        meaningful while not ROI-locked; the pipeline gates output on is_locked()."""
        return GimbalOrientation(pitch_deg=self._scan_pitch_deg,
                                 yaw_deg=self._scan_yaw_deg,
                                 roll_deg=self._scan_roll_deg)

    def _send_long(self, command: int, params) -> None:
        def builder(conn):
            conn.mav.command_long_send(
                conn.target_system or 1, conn.target_component or 1, command, 0, *params)
        self._link.send(builder)

    def _send_int(self, frame: int, command: int, params, x: int, y: int, z: float) -> None:
        def builder(conn):
            conn.mav.command_int_send(
                conn.target_system or 1, conn.target_component or 1,
                frame, command, 0, 0, *params, x, y, z)
        self._link.send(builder)

    def point_scan(self) -> None:
        """Command the configured scan orientation (default -90 = nadir)."""
        k = pitchyaw_kwargs(self._scan_pitch_deg, self._scan_yaw_deg) \
            if self._protocol == "manager" \
            else mount_control_kwargs(self._scan_pitch_deg,
                                      roll_deg=self._scan_roll_deg,
                                      yaw_deg=self._scan_yaw_deg)
        self._send_long(k["command"], k["params"])
        self._locked = False

    def lock_location(self, lat_deg: float, lon_deg: float, alt_m: float = 0.0) -> None:
        k = roi_location_kwargs(lat_deg, lon_deg, alt_m)
        self._send_int(k["frame"], k["command"], k["params"], k["x"], k["y"], k["z"])
        self._locked = True

    def release(self) -> None:
        self._send_long(_CMD_ROI_NONE, (0.0,) * 7)
        self.point_scan()

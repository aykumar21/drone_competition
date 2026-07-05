"""MAVLink target sink. Single responsibility: transmit the single best confirmed
target as a CAMERA_TRACKING_GEO_STATUS (#276) on the shared MavlinkLink, rate-limited.

Field mapping (units per the common v20 dialect): lat/lon degE7, hdg in RADIANS,
distances/accuracies in metres. Velocities are 0 (target is a parked car); unknown
fields are NaN."""

from __future__ import annotations

import math
import time

from .geolocate import DroneTelemetry, LocationEstimate

from .mavlink_link import MavlinkLink

_IDLE = 0        # CAMERA_TRACKING_STATUS_FLAGS_IDLE
_ACTIVE = 1      # CAMERA_TRACKING_STATUS_FLAGS_ACTIVE
_NAN = float("nan")


def geo_status_kwargs(
    est: LocationEstimate | None,
    telem: DroneTelemetry | None,
    drone_amsl_m: float | None,
) -> dict:
    active = est is not None and est.valid and est.target_lat_deg is not None
    if not active:
        return dict(
            tracking_status=_IDLE, lat=0, lon=0, alt=_NAN, h_acc=_NAN, v_acc=_NAN,
            vel_n=_NAN, vel_e=_NAN, vel_d=_NAN, vel_acc=_NAN, dist=_NAN, hdg=_NAN, hdg_acc=_NAN,
        )
    if drone_amsl_m is None or telem is None:
        alt = _NAN
    else:
        alt = drone_amsl_m - telem.agl_altitude_m       # flat-ground target AMSL estimate
    return dict(
        tracking_status=_ACTIVE,
        lat=int(round(est.target_lat_deg * 1e7)),
        lon=int(round(est.target_lon_deg * 1e7)),
        alt=alt,
        h_acc=est.error_radius_m if est.error_radius_m is not None else _NAN,
        v_acc=_NAN,
        vel_n=0.0, vel_e=0.0, vel_d=0.0, vel_acc=_NAN,
        dist=est.distance_m if est.distance_m is not None else _NAN,
        hdg=math.radians(est.bearing_deg) if est.bearing_deg is not None else _NAN,
        hdg_acc=_NAN,
    )


class MavlinkTargetSink:
    def __init__(self, link: MavlinkLink, send_hz: float = 2.0, clock=None):
        self._link = link
        self._min_interval = 1.0 / max(0.1, send_hz)
        self._clock = clock or time.monotonic
        self._last: float | None = None

    def send_best(
        self,
        est: LocationEstimate | None,
        telem: DroneTelemetry | None,
        drone_amsl_m: float | None,
    ) -> None:
        now = self._clock()
        if self._last is not None and (now - self._last) < self._min_interval:
            return
        kwargs = geo_status_kwargs(est, telem, drone_amsl_m)
        self._link.send(lambda conn: conn.mav.camera_tracking_geo_status_send(**kwargs))
        self._last = now

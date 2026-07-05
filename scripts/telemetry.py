"""Telemetry providers for the georeferencing pipeline.

Two sources produce a common :class:`Telemetry` record:

* :class:`SimulatedTelemetry` - fixed / gently-animated values for bench
  testing when no flight controller is connected.
* :class:`MavlinkTelemetry` - live MAVLink (pymavlink) over UDP or serial.

Use :func:`get_telemetry_source` to pick automatically: it tries MAVLink and
falls back to the simulator on any failure ("if not connected during testing,
use the simulated value").
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass


@dataclass
class Telemetry:
    """A single telemetry sample. Angles in radians, yaw from true north."""

    lat: float          # degrees
    lon: float          # degrees
    alt_agl: float      # metres above ground
    roll: float         # radians
    pitch: float        # radians
    yaw: float          # radians, from true north (clockwise +)
    timestamp: float | None = None
    source: str = "sim"  # "live" | "sim"


class SimulatedTelemetry:
    """Static (or subtly animated) telemetry for offline testing.

    Constructor angles are given in DEGREES for convenience and converted to
    radians internally. Set ``animate=True`` to slowly advance yaw per read()
    so a demo video isn't perfectly static.
    """

    def __init__(
        self,
        lat: float = 25.0330,
        lon: float = 121.5654,
        alt_agl: float = 40.0,
        roll: float = 0.0,
        pitch: float = 0.0,
        yaw: float = 0.0,
        animate: bool = False,
        yaw_rate_deg: float = 0.5,
    ) -> None:
        self.lat = float(lat)
        self.lon = float(lon)
        self.alt_agl = float(alt_agl)
        self.roll = math.radians(roll)
        self.pitch = math.radians(pitch)
        self._yaw0 = math.radians(yaw)
        self.animate = animate
        self.yaw_rate = math.radians(yaw_rate_deg)
        self._n = 0

    @property
    def is_live(self) -> bool:
        return False

    def wait_ready(self, timeout: float = 0.0) -> bool:  # noqa: ARG002
        return True

    def read(self) -> Telemetry:
        yaw = self._yaw0
        if self.animate:
            # subtle drift, wrapped to [-pi, pi]
            yaw += self._n * self.yaw_rate
            yaw = (yaw + math.pi) % (2 * math.pi) - math.pi
        self._n += 1
        return Telemetry(
            lat=self.lat,
            lon=self.lon,
            alt_agl=self.alt_agl,
            roll=self.roll,
            pitch=self.pitch,
            yaw=yaw,
            timestamp=time.time(),
            source="sim",
        )


class MavlinkTelemetry:
    """Live telemetry over MAVLink using pymavlink.

    Example connection strings::

        udp:127.0.0.1:14550          # SITL / GCS forward
        /dev/ttyTHS1                 # Jetson serial UART to the FC
        /dev/ttyACM0                 # USB serial

    Reads GLOBAL_POSITION_INT (lat/lon 1e-7 deg, relative_alt mm) and ATTITUDE
    (roll/pitch/yaw rad). Last-known values are cached so read() is cheap and
    tolerant of dropped messages.
    """

    def __init__(self, connection: str, baud: int = 57600) -> None:
        try:
            from pymavlink import mavutil  # noqa: F401
        except ImportError as exc:  # pragma: no cover - env dependent
            raise ImportError(
                "pymavlink is required for MavlinkTelemetry. "
                "Install it with: .venv/bin/pip install pymavlink"
            ) from exc

        self._mavutil = mavutil
        self.connection = connection
        # Serial connections take a baud; UDP/TCP ignore it.
        is_serial = not any(
            connection.startswith(p) for p in ("udp", "tcp", "udpin", "udpout")
        )
        if is_serial:
            self.master = mavutil.mavlink_connection(connection, baud=baud)
        else:
            self.master = mavutil.mavlink_connection(connection)

        self._lat = 0.0
        self._lon = 0.0
        self._alt_agl = 0.0
        self._roll = 0.0
        self._pitch = 0.0
        self._yaw = 0.0
        self._got_pos = False
        self._got_att = False

    @property
    def is_live(self) -> bool:
        return True

    def wait_ready(self, timeout: float = 15.0) -> bool:
        """Block until a heartbeat plus a first position + attitude fix."""
        self.master.wait_heartbeat(timeout=timeout)
        deadline = time.time() + timeout
        while time.time() < deadline:
            self._pump()
            if self._got_pos and self._got_att:
                return True
            time.sleep(0.05)
        raise TimeoutError(
            f"No GLOBAL_POSITION_INT/ATTITUDE within {timeout:.0f}s on "
            f"{self.connection!r}"
        )

    def _pump(self) -> None:
        """Drain any pending messages, updating cached state."""
        while True:
            msg = self.master.recv_match(
                type=["GLOBAL_POSITION_INT", "ATTITUDE"],
                blocking=False,
            )
            if msg is None:
                break
            mtype = msg.get_type()
            if mtype == "GLOBAL_POSITION_INT":
                self._lat = msg.lat * 1e-7
                self._lon = msg.lon * 1e-7
                self._alt_agl = msg.relative_alt / 1000.0  # mm -> m
                self._got_pos = True
            elif mtype == "ATTITUDE":
                self._roll = msg.roll
                self._pitch = msg.pitch
                self._yaw = msg.yaw  # rad, from true north
                self._got_att = True

    def read(self) -> Telemetry:
        self._pump()
        return Telemetry(
            lat=self._lat,
            lon=self._lon,
            alt_agl=self._alt_agl,
            roll=self._roll,
            pitch=self._pitch,
            yaw=self._yaw,
            timestamp=time.time(),
            source="live",
        )


def parse_srt_telemetry(text: str) -> list[dict]:
    """Parse per-frame telemetry from a DJI-style ``.SRT`` sidecar.

    Handles the common bracketed form::

        [latitude: 23.563418] [longitude: 120.477461] [rel_alt: 65.000 abs_alt: 178.870]

    and the older ``GPS(longitude,latitude,alt)`` form. Returns a list of
    ``{"lat", "lon", "alt"}`` dicts, one per subtitle block (i.e. per frame).
    Altitude prefers ``rel_alt`` (height above take-off / AGL) and falls back to
    ``abs_alt`` or the previous known value.
    """
    lat_re = re.compile(r"latitude\s*[:=]\s*(-?\d+\.?\d*)", re.I)
    lon_re = re.compile(r"longitude\s*[:=]\s*(-?\d+\.?\d*)", re.I)
    rel_re = re.compile(r"rel_alt\s*[:=]\s*(-?\d+\.?\d*)", re.I)
    abs_re = re.compile(r"abs_alt\s*[:=]\s*(-?\d+\.?\d*)", re.I)
    # GPS(long,lat,alt) fallback
    gps_re = re.compile(
        r"GPS\s*\(?\s*(-?\d+\.\d+)\s*,\s*(-?\d+\.\d+)\s*,\s*(-?\d+\.?\d*)", re.I)

    blocks = re.split(r"\n\s*\n", text.replace("\r\n", "\n").strip())
    records: list[dict] = []
    last_alt = 0.0
    for b in blocks:
        lat = lon = None
        alt = None
        ml, mo = lat_re.search(b), lon_re.search(b)
        if ml and mo:
            lat, lon = float(ml.group(1)), float(mo.group(1))
        else:
            g = gps_re.search(b)
            if g:  # DJI GPS(longitude, latitude, alt)
                lon, lat, alt = float(g.group(1)), float(g.group(2)), float(g.group(3))
        mr, ma = rel_re.search(b), abs_re.search(b)
        if mr:
            alt = float(mr.group(1))
        elif alt is None and ma:
            alt = float(ma.group(1))
        if lat is None or lon is None:
            continue
        if alt is None:
            alt = last_alt
        last_alt = alt
        records.append({"lat": lat, "lon": lon, "alt": alt})
    return records


class SrtTelemetry:
    """Telemetry replayed from a parsed DJI ``.SRT`` (one sample per frame).

    Provides real recorded lat / lon / altitude for offline video runs where no
    flight controller is connected. Standard DJI SRTs do not carry vehicle
    attitude, so roll/pitch default to 0 and heading (yaw) may be supplied via
    ``yaw_deg`` (best-effort; needed to orient the marker offset).
    """

    def __init__(self, records: list[dict], yaw_deg: float = 0.0,
                 roll_deg: float = 0.0, pitch_deg: float = 0.0) -> None:
        self.records = records or []
        self._i = 0
        self._roll = math.radians(roll_deg)
        self._pitch = math.radians(pitch_deg)
        self._yaw = math.radians(yaw_deg)

    @property
    def is_live(self) -> bool:
        return False

    def wait_ready(self, timeout: float = 0.0) -> bool:  # noqa: ARG002
        return bool(self.records)

    def read(self) -> Telemetry:
        if not self.records:
            return Telemetry(0.0, 0.0, 0.0, self._roll, self._pitch, self._yaw,
                             timestamp=time.time(), source="srt")
        idx = min(self._i, len(self.records) - 1)
        r = self.records[idx]
        self._i += 1
        return Telemetry(
            lat=r["lat"], lon=r["lon"], alt_agl=r["alt"],
            roll=self._roll, pitch=self._pitch, yaw=self._yaw,
            timestamp=time.time(), source="srt",
        )


def get_telemetry_source(
    mavlink_conn: str | None = None,
    sim_kwargs: dict | None = None,
    mavlink_timeout: float = 15.0,
):
    """Return a telemetry provider, preferring live MAVLink.

    If ``mavlink_conn`` is given, try MavlinkTelemetry + wait_ready(); on ANY
    failure, warn and fall back to SimulatedTelemetry. With no connection, use
    the simulator directly.
    """
    sim_kwargs = dict(sim_kwargs or {})

    if mavlink_conn:
        try:
            print(f"[telemetry] connecting to MAVLink at {mavlink_conn!r} ...")
            src = MavlinkTelemetry(mavlink_conn)
            src.wait_ready(timeout=mavlink_timeout)
            print("[telemetry] MAVLink link ready -> using LIVE telemetry.")
            return src
        except Exception as exc:  # noqa: BLE001 - any failure -> fall back
            print(
                f"[telemetry] WARNING: MAVLink connection failed ({exc}); "
                f"falling back to SIMULATED telemetry."
            )

    print("[telemetry] using SIMULATED telemetry.")
    return SimulatedTelemetry(**sim_kwargs)


if __name__ == "__main__":
    sim = get_telemetry_source(None, {"lat": 25.0330, "lon": 121.5654, "alt_agl": 40})
    t = sim.read()
    print(t)

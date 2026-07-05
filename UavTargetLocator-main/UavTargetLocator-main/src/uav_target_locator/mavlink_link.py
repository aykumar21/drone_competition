"""Shared bidirectional MAVLink link. Single responsibility: own one mavutil
connection, keep the latest drone telemetry from GLOBAL_POSITION_INT, and let a
second consumer transmit on the *same* socket (with udpin only one socket can bind
the port, so reader and target-sink must share it).

Sends are serialised with a lock. Parsing is a pure function so it can be tested
without a socket; staleness uses an injectable clock for the same reason."""

from __future__ import annotations

import threading
import time

from .geolocate import DroneTelemetry


def telemetry_from_gpi(msg) -> tuple[DroneTelemetry, float]:
    """Parse a GLOBAL_POSITION_INT message into (DroneTelemetry, drone AMSL metres)."""
    heading = (msg.hdg / 100.0) if msg.hdg != 65535 else 0.0
    telem = DroneTelemetry(
        lat_deg=msg.lat / 1e7,
        lon_deg=msg.lon / 1e7,
        agl_altitude_m=msg.relative_alt / 1000.0,   # mm above home
        heading_deg=heading,
    )
    return telem, msg.alt / 1000.0                     # msg.alt is AMSL in mm


class MavlinkLink:
    def __init__(
        self,
        url: str,
        timeout_s: float = 3.0,
        source_system: int = 1,
        source_component: int = 191,     # MAV_COMP_ID_ONBOARD_COMPUTER
        connection_factory=None,
        clock=None,
    ):
        self._url = url
        self._timeout = timeout_s
        self._src_sys = source_system
        self._src_comp = source_component
        self._factory = connection_factory
        self._clock = clock or time.monotonic

        self._lock = threading.Lock()
        self._t: DroneTelemetry | None = None
        self._amsl: float | None = None
        self._t_mono = 0.0
        self._conn = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> "MavlinkLink":
        if self._thread is not None:
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="mavlink-link", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        self._thread = None

    def _ingest(self, msg) -> None:
        telem, amsl = telemetry_from_gpi(msg)
        with self._lock:
            self._t = telem
            self._amsl = amsl
            self._t_mono = self._clock()

    def _fresh(self) -> bool:
        return self._t is not None and (self._clock() - self._t_mono) <= self._timeout

    def latest_telemetry(self) -> DroneTelemetry | None:
        with self._lock:
            return self._t if self._fresh() else None

    def latest_amsl_m(self) -> float | None:
        with self._lock:
            return self._amsl if self._fresh() else None

    def send(self, builder) -> None:
        """Call ``builder(conn)`` while holding the lock, so transmits are serialised
        against each other and against the reader thread clearing/closing the connection
        on reconnect. Best-effort: no connection yet or a transmit error never propagates."""
        with self._lock:
            conn = self._conn
            if conn is None:
                return
            try:
                builder(conn)
            except Exception as exc:           # pragma: no cover - network variability
                print(f"[mavlink-link] send failed: {exc}")

    def _run(self) -> None:
        from pymavlink import mavutil

        while not self._stop.is_set():
            try:
                if self._factory is not None:
                    conn = self._factory()
                else:
                    conn = mavutil.mavlink_connection(
                        self._url,
                        source_system=self._src_sys,
                        source_component=self._src_comp,
                    )
            except Exception:
                time.sleep(1.0)
                continue
            with self._lock:
                self._conn = conn
            try:
                while not self._stop.is_set():
                    msg = conn.recv_match(type="GLOBAL_POSITION_INT", blocking=True, timeout=1.0)
                    if msg is None:
                        continue
                    self._ingest(msg)
            finally:
                with self._lock:
                    self._conn = None
                try:
                    conn.close()
                except Exception:
                    pass

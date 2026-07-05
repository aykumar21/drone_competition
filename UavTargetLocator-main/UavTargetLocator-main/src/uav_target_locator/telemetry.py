"""Telemetry providers. Single responsibility: hand the pipeline the latest
drone telemetry snapshot (lat/lon/AGL/heading), or None if unavailable.

Pluggable so the same pipeline runs offline (StaticTelemetryProvider) or live
against a MAVLink ground station (MavlinkTelemetryProvider). The RTMP video path
carries no telemetry, so this is the seam where real telemetry is injected.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from .geolocate import DroneTelemetry

from .mavlink_link import MavlinkLink


@runtime_checkable
class TelemetryProvider(Protocol):
    def start(self) -> "TelemetryProvider": ...
    def stop(self) -> None: ...
    def get(self) -> DroneTelemetry | None: ...


class StaticTelemetryProvider:
    """Fixed telemetry. For offline testing or a known stationary hover."""

    def __init__(self, lat: float, lon: float, agl: float, heading: float):
        self._t = DroneTelemetry(
            lat_deg=lat, lon_deg=lon, agl_altitude_m=agl, heading_deg=heading
        )

    def start(self) -> "StaticTelemetryProvider":
        return self

    def stop(self) -> None:
        pass

    def get(self) -> DroneTelemetry | None:
        return self._t


class MavlinkTelemetryProvider:
    """Adapter: exposes the shared MavlinkLink's latest telemetry as a TelemetryProvider.

    url examples:
      udpin:0.0.0.0:14550      (listen for the GCS forwarding telemetry to us)
      udpout:127.0.0.1:14550   (connect out)
      /dev/ttyUSB0             (serial; append ,57600 for baud)
    """

    def __init__(self, link: MavlinkLink):
        self._link = link

    def start(self) -> "MavlinkTelemetryProvider":
        self._link.start()
        return self

    def stop(self) -> None:
        self._link.stop()

    def get(self) -> DroneTelemetry | None:
        return self._link.latest_telemetry()


def build_telemetry(settings) -> tuple[TelemetryProvider | None, MavlinkLink | None]:
    """Factory from Settings. Returns (provider, link). The link is non-None only for
    the mavlink source, and is shared with the target sink so both use one socket."""
    src = settings.telemetry_source.lower()
    if src == "none":
        return None, None
    if src == "static":
        provider = StaticTelemetryProvider(
            settings.static_lat, settings.static_lon,
            settings.static_agl, settings.static_heading,
        )
        return provider, None
    if src == "mavlink":
        link = MavlinkLink(settings.mavlink_url, settings.telemetry_timeout_s)
        return MavlinkTelemetryProvider(link), link
    raise ValueError(f"unknown telemetry source: {settings.telemetry_source}")

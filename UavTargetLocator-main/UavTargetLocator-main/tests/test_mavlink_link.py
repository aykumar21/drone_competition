from uav_target_locator.mavlink_link import telemetry_from_gpi, MavlinkLink


class FakeGPI:
    """Mimics a pymavlink GLOBAL_POSITION_INT message."""
    def __init__(self, lat, lon, relative_alt, hdg, alt):
        self.lat = lat
        self.lon = lon
        self.relative_alt = relative_alt
        self.hdg = hdg
        self.alt = alt


class FakeConn:
    def __init__(self):
        self.sent = []
        self.mav = self

    def camera_tracking_geo_status_send(self, **kwargs):
        self.sent.append(kwargs)


def test_telemetry_from_gpi_parses_fields_and_amsl():
    msg = FakeGPI(lat=250339640, lon=1215644680, relative_alt=90000, hdg=9000, alt=105000)
    t, amsl = telemetry_from_gpi(msg)
    assert abs(t.lat_deg - 25.033964) < 1e-6
    assert abs(t.lon_deg - 121.564468) < 1e-6
    assert t.agl_altitude_m == 90.0
    assert t.heading_deg == 90.0
    assert amsl == 105.0


def test_heading_unknown_sentinel_becomes_zero():
    t, _ = telemetry_from_gpi(FakeGPI(0, 0, 0, 65535, 0))
    assert t.heading_deg == 0.0


def test_latest_telemetry_none_until_ingest_then_stale():
    clock = {"t": 100.0}
    link = MavlinkLink("udpin:0.0.0.0:14550", timeout_s=3.0, clock=lambda: clock["t"])
    assert link.latest_telemetry() is None
    link._ingest(FakeGPI(250000000, 1210000000, 90000, 0, 100000))
    assert link.latest_telemetry() is not None
    assert link.latest_amsl_m() == 100.0
    clock["t"] = 104.0                                   # 4 s later > 3 s timeout
    assert link.latest_telemetry() is None
    assert link.latest_amsl_m() is None


def test_send_invokes_builder_on_current_conn():
    link = MavlinkLink("udpin:0.0.0.0:14550")
    conn = FakeConn()
    link._conn = conn                                    # white-box: simulate connected
    link.send(lambda c: c.mav.camera_tracking_geo_status_send(lat=123))
    assert conn.sent == [{"lat": 123}]


def test_send_is_noop_without_connection():
    link = MavlinkLink("udpin:0.0.0.0:14550")
    link.send(lambda c: c.mav.camera_tracking_geo_status_send(lat=1))   # must not raise

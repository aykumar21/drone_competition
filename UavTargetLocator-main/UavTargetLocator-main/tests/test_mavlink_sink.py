import math

from uav_target_locator.geolocate import DroneTelemetry, LocationEstimate
from uav_target_locator.mavlink_sink import geo_status_kwargs, MavlinkTargetSink
from uav_target_locator.mavlink_link import MavlinkLink


def make_est():
    return LocationEstimate(
        valid=True, target_lat_deg=25.5, target_lon_deg=121.5,
        x_right_m=3.0, y_forward_m=4.0, east_m=3.0, north_m=4.0,
        distance_m=5.0, bearing_deg=90.0, relative_direction="right",
        error_radius_m=6.0, quality_flags=(),
    )


def telem():
    return DroneTelemetry(lat_deg=25.0, lon_deg=121.0, agl_altitude_m=90.0, heading_deg=0.0)


def test_geo_status_active_maps_fields():
    kw = geo_status_kwargs(make_est(), telem(), drone_amsl_m=105.0)
    assert kw["tracking_status"] == 1                    # ACTIVE
    assert kw["lat"] == 255000000                        # 25.5 * 1e7
    assert kw["lon"] == 1215000000
    assert kw["h_acc"] == 6.0
    assert kw["dist"] == 5.0
    assert math.isclose(kw["hdg"], math.pi / 2)          # 90 deg -> radians
    assert kw["alt"] == 15.0                             # 105 amsl - 90 agl


def test_geo_status_idle_when_no_estimate():
    kw = geo_status_kwargs(None, None, None)
    assert kw["tracking_status"] == 0                    # IDLE
    assert kw["lat"] == 0 and kw["lon"] == 0
    assert math.isnan(kw["hdg"])


def test_geo_status_alt_nan_when_amsl_unknown():
    kw = geo_status_kwargs(make_est(), telem(), drone_amsl_m=None)
    assert math.isnan(kw["alt"])


class FakeConn:
    def __init__(self):
        self.sent = []
        self.mav = self

    def camera_tracking_geo_status_send(self, **kwargs):
        self.sent.append(kwargs)


def _connected_link():
    link = MavlinkLink("udpin:0.0.0.0:14550")
    link._conn = FakeConn()
    return link


def test_send_best_rate_limited():
    clock = {"t": 0.0}
    link = _connected_link()
    sink = MavlinkTargetSink(link, send_hz=2.0, clock=lambda: clock["t"])   # min interval 0.5 s
    sink.send_best(make_est(), telem(), 105.0)
    sink.send_best(make_est(), telem(), 105.0)          # 0 s later -> suppressed
    assert len(link._conn.sent) == 1
    clock["t"] = 0.6                                     # past the 0.5 s interval
    sink.send_best(make_est(), telem(), 105.0)
    assert len(link._conn.sent) == 2
    assert link._conn.sent[0]["tracking_status"] == 1

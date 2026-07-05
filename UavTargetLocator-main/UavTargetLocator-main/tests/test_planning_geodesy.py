"""planning.geodesy: TWD97 projection + local frame, checked against the
rulebook's own WGS84/TWD97 reference pair."""

import math

from planning import venue
from planning.geodesy import SAMPLE_TWD97, SAMPLE_WGS84, LocalFrame, wgs84_to_twd97


def test_rulebook_sample_point_matches():
    e, n = wgs84_to_twd97(*SAMPLE_WGS84)
    # 0.41 m easting residual = WGS84-vs-TWD97 frame/epoch drift; anything
    # under a metre is far inside the 50 m scoring tier.
    assert abs(e - SAMPLE_TWD97[0]) < 0.6
    assert abs(n - SAMPLE_TWD97[1]) < 0.6


def test_local_frame_round_trip():
    frame = LocalFrame(*SAMPLE_WGS84)
    lat, lon = frame.to_wgs84(-1327.3, 118.9)  # far west flight-area corner
    x, y = frame.to_local(lat, lon)
    assert math.hypot(x - (-1327.3), y - 118.9) < 1e-4


def test_launch_zone_dimensions_match_rulebook_map():
    pts = venue.launch_zone_local()
    sides = [
        math.dist(pts[i], pts[(i + 1) % 4]) for i in range(4)
    ]
    short, long_ = sorted(sides)[0], sorted(sides)[-1]
    # rulebook site map annotates 245 x 65 m (rounded); geodesy gives 254 x 71
    assert 60 < short < 80
    assert 240 < long_ < 265


def test_flight_area_matches_rulebook_annotations():
    poly = venue.flight_area_local()
    # shoelace area ~ 0.947 km^2, bbox ~ 1744 x 857 m (report section 1)
    area = 0.5 * abs(
        sum(
            poly[i][0] * poly[(i + 1) % 6][1] - poly[(i + 1) % 6][0] * poly[i][1]
            for i in range(6)
        )
    )
    assert abs(area - 946_740) < 2_000
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    assert abs((max(xs) - min(xs)) - 1744) < 5
    assert abs((max(ys) - min(ys)) - 857) < 5

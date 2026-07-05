"""planning.fov: HFOV from DJI SRT focal length + altitude-band coverage."""

import math

import pytest

from planning.fov import (
    camera_from_srt,
    coverage_report,
    hfov_deg_from_equiv_focal,
    median_ground_speed_ms,
)
from tools.srt_locate import SrtFrame, parse_srt_text

SRT_BLOCK = """1
00:00:00,000 --> 00:00:00,033
<font size="28">SrtCnt : 1, DiffTime : 33ms
2026-07-01 17:04:41.112
[iso : 110] [shutter : 1/350.0] [fnum : 170] [ev : 0] [ct : 5158] [color_md : default] [focal_len : 240] [dzoom_ratio: 10000, delta:0],[latitude: 23.562059] [longitude: 120.476688] [rel_alt: 36.600 abs_alt: 169.261] </font>
"""


def _frame(i, alt, focal=24.0, lat=23.562, lon=120.4767):
    return SrtFrame(index=i, lat_deg=lat, lon_deg=lon, rel_alt_m=alt,
                    abs_alt_m=alt + 130.0, focal_len_mm_equiv=focal)


def test_parser_extracts_focal_and_dzoom():
    f = parse_srt_text(SRT_BLOCK)[0]
    assert f.focal_len_mm_equiv == pytest.approx(24.0)
    assert f.dzoom_ratio == pytest.approx(1.0)


def test_parser_optics_fields_optional():
    f = parse_srt_text(SRT_BLOCK.replace("[focal_len : 240] ", ""))[0]
    assert f.focal_len_mm_equiv is None
    assert f.dzoom_ratio == pytest.approx(1.0)


def test_hfov_from_24mm_matches_dji_spec():
    hfov = hfov_deg_from_equiv_focal(24.0)
    assert hfov == pytest.approx(73.74, abs=0.05)
    # DJI publishes 82.1 deg DIAGONAL for its 24 mm cameras -> HFOV ~74.3
    assert abs(hfov - 74.3) < 1.0
    # digital zoom narrows the view
    assert hfov_deg_from_equiv_focal(24.0, dzoom_ratio=2.0) < hfov / 1.5


def test_camera_from_srt_derives_geometry():
    cam = camera_from_srt([_frame(i, 70.0) for i in range(3)])
    assert cam.hfov_deg == pytest.approx(73.74, abs=0.05)
    assert cam.capture_width_px == 3840
    # narrower than GoPro Linear: higher pixel density -> higher 8 px ceiling
    assert cam.alt_ceiling_m(0.8, 8.0) == pytest.approx(84.9, abs=0.5)
    with pytest.raises(ValueError):
        camera_from_srt([SrtFrame(index=0, lat_deg=0, lon_deg=0, rel_alt_m=70)])


def test_coverage_report_bands_and_area():
    frames = (
        [_frame(i, 45.0) for i in range(30)]            # below floor: excluded
        + [_frame(30 + i, 65.0) for i in range(60)]
        + [_frame(90 + i, 85.0) for i in range(30)]
    )
    cam = camera_from_srt(frames)
    rows = coverage_report(frames, cam, min_alt_m=60.0, band_m=10.0, fps=30.0)
    assert [(r.alt_lo_m, r.alt_hi_m) for r in rows] == [(60.0, 70.0), (80.0, 90.0)]
    b65, b85 = rows
    assert b65.n_frames == 60 and b65.seconds == pytest.approx(2.0)
    # area = W x L with W = 2 h tan(HFOV/2) = 1.5 h, L = W * 9/16
    w = 2 * 65.0 * math.tan(math.radians(cam.hfov_deg) / 2)
    assert b65.footprint_w_m == pytest.approx(w, rel=1e-6)
    assert b65.area_m2 == pytest.approx(w * w * 9 / 16, rel=1e-6)
    assert b85.marker_px < b65.marker_px < 12.0
    assert b65.swath_eff_m == pytest.approx(0.7 * w, rel=1e-6)


def test_median_ground_speed():
    # ~8 m/s northward: 8 m / 111320 m-per-deg per second at 30 fps
    dlat = 8.0 / 111_320.0 / 30.0
    frames = [_frame(i, 70.0, lat=23.562 + i * dlat) for i in range(300)]
    spd = median_ground_speed_ms(frames, min_alt_m=60.0, fps=30.0)
    assert spd == pytest.approx(8.0, abs=0.3)
    assert median_ground_speed_ms(frames[:10], min_alt_m=60.0) is None

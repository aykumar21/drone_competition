from math import isclose

import pytest

from tools.srt_locate import (
    SightingLog,
    SrtFrame,
    annotate_frame,
    annotate_target_frame,
    merge_by_gps,
    parse_srt_text,
    select_center_records,
    sighting_lines,
    summarize_track,
    telemetry_for,
    track_heading,
)

SRT_SAMPLE = """1
00:00:00,000 --> 00:00:00,033
<font size="28">SrtCnt : 1, DiffTime : 33ms
2026-07-01 16:55:09.254
[iso : 100] [shutter : 1/240.0] [fnum : 170] [ev : 0] [ct : 5396] [color_md : default] [focal_len : 240] [dzoom_ratio: 10000, delta:0],[latitude: 23.563716] [longitude: 120.477461] [rel_alt: 27.800 abs_alt: 161.348] </font>

2
00:00:00,033 --> 00:00:00,066
<font size="28">SrtCnt : 2, DiffTime : 33ms
2026-07-01 16:55:09.268
[iso : 100] [shutter : 1/240.0] [fnum : 170] [ev : 0] [ct : 5397] [color_md : default] [focal_len : 240] [dzoom_ratio: 10000, delta:0],[latitude: 23.563720] [longitude: 120.477465] [rel_alt: 27.900 abs_alt: 161.448] </font>
"""


def test_parse_srt_text_extracts_frames():
    frames = parse_srt_text(SRT_SAMPLE)
    assert len(frames) == 2
    f0 = frames[0]
    assert f0.index == 0                      # SrtCnt is 1-based -> index 0-based
    assert isclose(f0.lat_deg, 23.563716)
    assert isclose(f0.lon_deg, 120.477461)
    assert isclose(f0.rel_alt_m, 27.8)
    assert isclose(f0.abs_alt_m, 161.348)
    assert frames[1].index == 1
    assert isclose(frames[1].rel_alt_m, 27.9)


def test_parse_srt_text_missing_latitude_raises():
    broken = SRT_SAMPLE.replace("[latitude: 23.563716] ", "")
    with pytest.raises(ValueError, match="SrtCnt 1"):
        parse_srt_text(broken)


def test_parse_srt_text_drops_truncated_final_block():
    # DJI cuts the SRT mid-write when recording stops: the last block ends abruptly
    # (e.g. "[rel_alt: 0.000 abs_") — drop it instead of raising.
    truncated = SRT_SAMPLE.rstrip()[: SRT_SAMPLE.rstrip().rindex("abs_alt")] + "abs_"
    frames = parse_srt_text(truncated)
    assert [f.index for f in frames] == [0]


def test_telemetry_for_maps_fields():
    f = SrtFrame(index=5, lat_deg=23.5, lon_deg=120.4, rel_alt_m=30.0, abs_alt_m=160.0)
    t = telemetry_for(f)
    assert t.lat_deg == 23.5 and t.lon_deg == 120.4
    assert t.agl_altitude_m == 30.0
    assert t.heading_deg == 0.0
    assert telemetry_for(f, heading_deg=90.0).heading_deg == 90.0


def _frames_moving(dlat_per_frame: float, dlon_per_frame: float, n: int = 61):
    return [
        SrtFrame(index=i, lat_deg=23.5 + i * dlat_per_frame,
                 lon_deg=120.4 + i * dlon_per_frame, rel_alt_m=30.0, abs_alt_m=160.0)
        for i in range(n)
    ]


def test_track_heading_north_and_east():
    # ~3 m/s northward: 1e-6 deg lat/frame * 111320 m/deg * 30 fps ~ 3.3 m/s
    north = track_heading(_frames_moving(1e-6, 0.0), 30, fps=30.0)
    assert north is not None and (north < 5.0 or north > 355.0)
    east = track_heading(_frames_moving(0.0, 1e-6), 30, fps=30.0)
    assert east is not None and isclose(east, 90.0, abs_tol=5.0)


def test_track_heading_hover_returns_none():
    hover = _frames_moving(0.0, 0.0)
    assert track_heading(hover, 30, fps=30.0) is None


def _rec(distance_m, lat=23.5, lon=120.4, err=8.0, containment=0.9):
    return {
        "distance_m": distance_m, "lat": lat, "lon": lon,
        "error_radius_m": err, "containment": containment,
    }


def test_select_center_records_prefers_threshold():
    recs = [_rec(2.0), _rec(5.0), _rec(30.0), _rec(50.0)]
    chosen = select_center_records(recs, max_offset_m=8.0, min_count=1)
    assert [r["distance_m"] for r in chosen] == [2.0, 5.0]


def test_select_center_records_falls_back_to_smallest():
    recs = [_rec(20.0), _rec(15.0), _rec(30.0)]
    chosen = select_center_records(recs, max_offset_m=8.0, min_count=2)
    assert sorted(r["distance_m"] for r in chosen) == [15.0, 20.0]


def test_summarize_track_median_and_heading_bound():
    recs = [
        _rec(2.0, lat=23.5001, lon=120.4001),
        _rec(4.0, lat=23.5003, lon=120.4003),
        _rec(6.0, lat=23.5002, lon=120.4002),
    ]
    s = summarize_track(recs)
    assert isclose(s["lat"], 23.5002) and isclose(s["lon"], 120.4002)
    assert s["n_frames_used"] == 3
    assert isclose(s["max_heading_error_m"], 12.0)   # 2 x max distance used


def test_merge_by_gps_merges_close_targets():
    a = {"lat": 23.50000, "lon": 120.40000, "n_frames_used": 10, "n_frames_total": 15,
         "track_ids": [1], "max_heading_error_m": 4.0, "error_radius_m": 8.0, "containment": 0.9}
    # ~5.5 m north of a
    b = {"lat": 23.50005, "lon": 120.40000, "n_frames_used": 20, "n_frames_total": 25,
         "track_ids": [4], "max_heading_error_m": 6.0, "error_radius_m": 8.0, "containment": 0.9}
    # ~550 m north of a
    c = {"lat": 23.50500, "lon": 120.40000, "n_frames_used": 5, "n_frames_total": 5,
         "track_ids": [7], "max_heading_error_m": 4.0, "error_radius_m": 8.0, "containment": 0.9}
    merged = merge_by_gps([a, b, c], radius_m=10.0)
    assert len(merged) == 2
    big = next(m for m in merged if 4 in m["track_ids"])
    assert 1 in big["track_ids"]                      # a merged into b
    assert big["n_frames_used"] == 30
    assert big["n_frames_total"] == 40                # totals sum too, so used <= total


def test_sighting_log_splits_episodes_on_gap():
    log = SightingLog(gap_s=2.0)
    log.update(10.0, [_rec(5.0, lat=23.5001, lon=120.4001)])
    log.update(10.5, [_rec(2.0, lat=23.5002, lon=120.4002)])   # lower offset wins
    log.update(11.0, [])                                        # no target: no effect
    log.update(20.0, [_rec(9.0, lat=23.5010, lon=120.4010)])   # >2 s gap -> episode 2
    assert len(log.episodes) == 2
    assert log.episodes[0]["lat"] == 23.5002                    # min-offset record kept
    assert log.episodes[0]["min_offset_m"] == 2.0
    assert log.episodes[1]["start_s"] == 20.0


def test_sighting_log_continuous_is_one_episode():
    log = SightingLog(gap_s=2.0)
    for t in (5.0, 5.5, 6.0, 7.0, 8.5):
        log.update(t, [_rec(4.0)])
    assert len(log.episodes) == 1


def test_sighting_lines_reports_diff_in_meters():
    episodes = [
        {"start_s": 10.0, "lat": 23.50000, "lon": 120.40000, "min_offset_m": 2.0},
        # ~11.1 m north of episode 1
        {"start_s": 60.0, "lat": 23.50010, "lon": 120.40000, "min_offset_m": 3.0},
    ]
    lines = sighting_lines(episodes)
    assert len(lines) == 3
    assert lines[0].startswith("S1 @ 10.0s: 23.500000,120.400000")
    assert lines[1].startswith("S2 @ 60.0s: 23.500100,120.400000")
    assert "11.1 m" in lines[2]


def test_sighting_lines_single_episode_has_no_diff():
    lines = sighting_lines([{"start_s": 1.0, "lat": 23.5, "lon": 120.4, "min_offset_m": 1.0}])
    assert len(lines) == 1


def _track(track_id=1):
    from uav_target_locator.detector import Detection
    from uav_target_locator.tracker import Track

    car = Detection(100, 100, 300, 260, 0.9, 0, "car")
    marker = Detection(150, 150, 200, 200, 0.8, 1, "marker")
    return Track(track_id=track_id, car=car, marker=marker, containment=1.0)


def test_annotate_target_frame_draws_yellow_box_and_banner():
    import numpy as np
    from types import SimpleNamespace

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    est = SimpleNamespace(valid=True, target_lat_deg=23.500123, target_lon_deg=120.400456)
    out = annotate_target_frame(frame, [(_track(), est)])
    assert out.shape == (720, 1280, 3)
    assert (out[100, 200] == (0, 255, 255)).all()      # car box top edge is yellow
    assert out[:60, :400].any()                        # coordinate banner at top-left
    # no other draw layers: nothing outside box + banner regions
    assert not out[400:, :].any()


def test_annotate_target_frame_without_estimate_has_no_banner():
    import numpy as np

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    out = annotate_target_frame(frame, [(_track(), None)])
    assert (out[100, 200] == (0, 255, 255)).all()      # box still drawn
    assert not out[:60, :90].any()                     # but no coordinate banner


def test_annotate_target_frame_empty_is_clean():
    import numpy as np

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert not annotate_target_frame(frame, []).any()


def test_annotate_frame_draws_and_preserves_shape():
    import numpy as np

    from uav_target_locator.detector import Detection
    from uav_target_locator.tracker import Track

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    car = Detection(100, 100, 300, 260, 0.9, 0, "car")
    marker = Detection(150, 150, 200, 200, 0.8, 1, "marker")
    tr = Track(track_id=1, car=car, marker=marker, containment=1.0)
    srtf = SrtFrame(index=0, lat_deg=23.5, lon_deg=120.4, rel_alt_m=30.0, abs_alt_m=160.0)

    out = annotate_frame(frame, [(car, None)], [(tr, None)], best_id=1,
                         srtf=srtf, frame_idx=90, fps=30.0,
                         extra_lines=["S1 @ 10.0s: 23.500000,120.400000 (off 2m)",
                                      "S1-S2 diff: 11.1 m"])
    assert out.shape == (720, 1280, 3)
    assert out.any()                                  # something was actually drawn

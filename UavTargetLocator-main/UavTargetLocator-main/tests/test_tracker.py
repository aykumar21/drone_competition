from uav_target_locator.detector import Detection
from uav_target_locator.confirm import ConfirmedTarget
from uav_target_locator.tracker import TargetTracker, Track, pick_best


def target(cx1, cy1, cx2, cy2, conf=0.8, cont=0.95):
    car = Detection(cx1, cy1, cx2, cy2, conf, 0, "car")
    marker = Detection(cx1 + 5, cy1 + 5, cx1 + 15, cy1 + 15, 0.7, 1, "marker")
    return ConfirmedTarget(car=car, marker=marker, containment=cont)


def test_not_confirmed_before_n_frames():
    tr = TargetTracker(n_frames=3)
    assert tr.update([target(0, 0, 100, 100)]) == []      # frame 1
    assert tr.update([target(0, 0, 100, 100)]) == []      # frame 2
    confirmed = tr.update([target(0, 0, 100, 100)])        # frame 3
    assert len(confirmed) == 1
    assert confirmed[0].hits == 3


def test_stable_track_id_across_frames():
    tr = TargetTracker(n_frames=1)
    a = tr.update([target(0, 0, 100, 100)])[0]
    b = tr.update([target(2, 2, 102, 102)])[0]             # small jitter, high IoU
    assert a.track_id == b.track_id


def test_confirmed_track_stays_reported_through_gap_then_ages_out():
    # Once confirmed, a track keeps being reported during short gaps (<= max_misses),
    # then ages out; a later detection starts a fresh track.
    tr = TargetTracker(n_frames=1, max_misses=2)
    assert len(tr.update([target(0, 0, 100, 100)])) == 1   # confirmed (n_frames=1)
    assert len(tr.update([])) == 1                          # miss 1 -> still reported
    assert len(tr.update([])) == 1                          # miss 2 -> still reported
    assert tr.update([]) == []                              # miss 3 > max_misses -> aged out
    reborn = tr.update([target(0, 0, 100, 100)])
    assert reborn[0].hits == 1                              # brand-new track


def test_confirmed_track_keeps_id_across_gap_then_rematch():
    # A brief gap within max_misses must not change the track id -> lock preserved.
    tr = TargetTracker(n_frames=1, max_misses=3)
    a = tr.update([target(0, 0, 100, 100)])[0]
    assert len(tr.update([])) == 1                          # gap, still reported
    b = tr.update([target(0, 0, 100, 100)])[0]             # re-matched
    assert a.track_id == b.track_id


def test_pick_best_prefers_higher_confidence():
    lo = Track(1, Detection(0, 0, 100, 100, 0.5, 0, "car"),
               Detection(0, 0, 10, 10, 0.7, 1, "marker"), 0.9, hits=3, confirmed=True)
    hi = Track(2, Detection(500, 500, 600, 600, 0.9, 0, "car"),
               Detection(500, 500, 510, 510, 0.7, 1, "marker"), 0.9, hits=3, confirmed=True)
    assert pick_best([lo, hi], 1920, 1080).track_id == 2


def test_pick_best_none_when_empty():
    assert pick_best([], 1920, 1080) is None


def test_interior_gap_resets_consecutive_streak():
    # Matched in frames 1, 3, 5 but never 3 in a row -> must NOT confirm.
    tr = TargetTracker(n_frames=3, max_misses=5)
    assert tr.update([target(0, 0, 100, 100)]) == []   # hit  (streak 1)
    assert tr.update([]) == []                          # miss
    assert tr.update([target(0, 0, 100, 100)]) == []   # hit  (streak resets to 1)
    assert tr.update([]) == []                          # miss
    assert tr.update([target(0, 0, 100, 100)]) == []   # hit  (streak 1) -> not 3 consecutive


def test_pick_best_tiebreak_prefers_center():
    # Equal confidence: the car-box whose centre is closer to the image centre wins.
    near = Track(1, Detection(910, 490, 1010, 590, 0.7, 0, "car"),
                 Detection(910, 490, 920, 500, 0.7, 1, "marker"), 0.9, hits=3, confirmed=True)
    far = Track(2, Detection(0, 0, 100, 100, 0.7, 0, "car"),
                Detection(0, 0, 10, 10, 0.7, 1, "marker"), 0.9, hits=3, confirmed=True)
    assert pick_best([near, far], 1920, 1080).track_id == 1

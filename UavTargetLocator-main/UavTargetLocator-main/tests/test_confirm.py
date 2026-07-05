from uav_target_locator.detector import Detection
from uav_target_locator.confirm import containment, confirm_targets, ConfirmedTarget


def car(x1, y1, x2, y2, conf=0.8):
    return Detection(x1, y1, x2, y2, conf, 0, "car")


def marker(x1, y1, x2, y2, conf=0.7):
    return Detection(x1, y1, x2, y2, conf, 1, "marker")


def test_containment_small_marker_fully_inside_large_car_is_one():
    c = car(0, 0, 200, 100)
    m = marker(80, 40, 120, 60)          # entirely inside the car box
    assert containment(m, c) == 1.0


def test_containment_half_outside_is_half():
    c = car(0, 0, 100, 100)
    m = marker(50, 0, 150, 100)          # half of the marker overlaps the car
    assert containment(m, c) == 0.5


def test_confirm_pairs_marker_on_car():
    c = car(0, 0, 200, 100)
    m = marker(80, 40, 120, 60)
    targets = confirm_targets([c, m])
    assert len(targets) == 1
    assert targets[0].car is c and targets[0].marker is m
    assert targets[0].containment == 1.0


def test_marker_with_no_overlapping_car_is_dropped():
    c = car(0, 0, 100, 100)
    m = marker(500, 500, 540, 540)
    assert confirm_targets([c, m]) == []


def test_car_with_no_marker_is_not_a_target():
    assert confirm_targets([car(0, 0, 100, 100)]) == []


def test_two_markers_one_car_keeps_higher_containment():
    c = car(0, 0, 200, 100)
    m_high = marker(80, 40, 120, 60)        # fully inside -> containment 1.0
    m_mid = marker(160, 40, 205, 60)        # slight overhang -> containment ~0.889 (>= 0.80)
    targets = confirm_targets([c, m_high, m_mid])
    assert len(targets) == 1
    assert targets[0].marker is m_high
    assert targets[0].containment == 1.0


def test_low_confidence_marker_is_ignored():
    c = car(0, 0, 200, 100)
    m = marker(80, 40, 120, 60, conf=0.1)
    assert confirm_targets([c, m], min_marker_conf=0.30) == []


def test_low_confidence_car_is_ignored():
    c = car(0, 0, 200, 100, conf=0.1)
    m = marker(80, 40, 120, 60)
    assert confirm_targets([c, m], min_car_conf=0.25) == []

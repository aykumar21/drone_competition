import numpy as np

from uav_target_locator.detector import Detection
from uav_target_locator.tracker import Track
from uav_target_locator.overlay import draw_targets


def test_draw_targets_returns_same_shape_frame():
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    tr = Track(
        7,
        Detection(900, 900, 1100, 1050, 0.8, 0, "car"),
        Detection(980, 930, 1020, 970, 0.7, 1, "marker"),
        0.95, hits=3, confirmed=True,
    )
    out = draw_targets(frame, [(tr, None)], best_id=7)
    assert out.shape == (1080, 1920, 3)
    assert out is frame                       # draws in place
    assert frame.any()                        # something was drawn

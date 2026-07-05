import numpy as np
import pytest

from calibrate.calibrate import to_intrinsics_dict, calibrate_from_images


def test_to_intrinsics_dict_shape_and_model():
    K = np.array([[1200.0, 0.0, 960.0], [0.0, 1200.0, 540.0], [0.0, 0.0, 1.0]])
    dist = np.array([[-0.25, 0.10, 0.0, 0.0, -0.02]])
    d = to_intrinsics_dict(K, dist)
    assert d["distortion_model"] == "opencv"
    assert d["camera_matrix"] == [[1200.0, 0.0, 960.0], [0.0, 1200.0, 540.0], [0.0, 0.0, 1.0]]
    assert d["distortion_coeffs"] == [-0.25, 0.10, 0.0, 0.0, -0.02]


def test_calibrate_from_images_needs_detections(tmp_path):
    # A blank image has no chessboard corners -> calibrate must raise a clear error.
    import cv2
    blank = tmp_path / "blank.png"
    cv2.imwrite(str(blank), np.zeros((480, 640, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="no chessboard"):
        calibrate_from_images([str(blank)], rows=6, cols=9, square_mm=25.0)

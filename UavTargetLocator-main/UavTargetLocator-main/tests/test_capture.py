import cv2

from uav_target_locator.capture import FrameSource, _select_backend


def test_backend_int_device_is_v4l2():
    assert _select_backend(0) == (0, cv2.CAP_V4L2)


def test_backend_digit_string_is_v4l2_device():
    assert _select_backend("1") == (1, cv2.CAP_V4L2)


def test_backend_dev_video_path_is_v4l2():
    assert _select_backend("/dev/video2") == ("/dev/video2", cv2.CAP_V4L2)


def test_backend_rtsp_url_is_ffmpeg():
    assert _select_backend("rtsp://127.0.0.1:8554/live") == ("rtsp://127.0.0.1:8554/live", cv2.CAP_FFMPEG)


def test_backend_udp_url_is_ffmpeg():
    assert _select_backend("udp://172.29.100.51:8554") == ("udp://172.29.100.51:8554", cv2.CAP_FFMPEG)


def test_backend_gstreamer_pipeline_is_gstreamer():
    pipe = "v4l2src device=/dev/video0 ! videoconvert ! appsink"
    assert _select_backend(pipe) == (pipe, cv2.CAP_GSTREAMER)


def test_read_returns_none_before_connect():
    fs = FrameSource("rtsp://127.0.0.1:9/none")   # nothing there
    assert fs.read() is None

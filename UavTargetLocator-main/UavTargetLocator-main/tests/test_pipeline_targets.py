import numpy as np
import threading

from uav_target_locator.detector import Detection
from uav_target_locator.pipeline import Pipeline
from uav_target_locator.tracker import TargetTracker
from uav_target_locator.telemetry import StaticTelemetryProvider


class FakeDetector:
    def __init__(self, dets):
        self._dets = dets

    def detect(self, frame):
        return self._dets


class FakeSink:
    def __init__(self):
        self.calls = []

    def send_best(self, est, telem, amsl):
        self.calls.append((est, telem, amsl))


class OneFrameReader:
    def __init__(self, frame):
        self._frame = frame

    def read(self):
        return self._frame.copy()


class BlockingDetector:
    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()

    def detect(self, frame):
        self.entered.set()
        self.release.wait(timeout=2.0)
        return []


def test_pipeline_publishes_live_frame_before_blocking_inference():
    frame = np.full((80, 120, 3), 127, dtype=np.uint8)
    detector = BlockingDetector()
    pipe = Pipeline(reader=OneFrameReader(frame), detector=detector)

    pipe.start()
    try:
        assert detector.entered.wait(timeout=1.0)
        assert pipe.latest_jpeg() is not None
    finally:
        detector.release.set()
        pipe.stop()


def test_pipeline_confirms_locates_and_sends_best_target():
    car = Detection(900, 900, 1100, 1050, 0.8, 0, "car")     # bottom-centre ~ (1000, 1050)
    marker = Detection(980, 930, 1020, 970, 0.7, 1, "marker")  # inside the car box
    detector = FakeDetector([car, marker])
    telem = StaticTelemetryProvider(25.0, 121.0, 90.0, 0.0)
    sink = FakeSink()
    pipe = Pipeline(
        reader=object(), detector=detector, telemetry=telem,
        tracker=TargetTracker(n_frames=1), sink=sink, amsl_fn=lambda: 105.0,
        min_containment=0.80,
    )

    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    pipe._process(frame)

    targets = pipe.latest_targets()
    assert len(targets) == 1
    assert targets[0]["track_id"] == 1
    assert "gps" in targets[0] and targets[0]["gps"]["target_lat"] is not None
    assert len(sink.calls) == 1
    est, _telem, amsl = sink.calls[0]
    assert est is not None and est.valid
    assert amsl == 105.0
    # raw detections endpoint still carries both boxes
    assert len(pipe.latest_detections()) == 2


def test_locked_gimbal_suppresses_target_output():
    # While the gimbal is locked off nadir, the confirmed target's GPS is invalid, so the
    # sink must be sent IDLE (est=None) even though a target is confirmed on /targets.
    car = Detection(900, 900, 1100, 1050, 0.8, 0, "car")
    marker = Detection(980, 930, 1020, 970, 0.7, 1, "marker")
    detector = FakeDetector([car, marker])
    telem = StaticTelemetryProvider(25.0, 121.0, 90.0, 0.0)
    sink = FakeSink()
    pipe = Pipeline(
        reader=object(), detector=detector, telemetry=telem,
        tracker=TargetTracker(n_frames=1), sink=sink, amsl_fn=lambda: 105.0,
        min_containment=0.80, locked_fn=lambda: True,
    )
    pipe._process(np.zeros((1080, 1920, 3), dtype=np.uint8))

    assert len(pipe.latest_targets()) == 1          # target still confirmed + visible on /targets
    assert sink.calls == [(None, telem.get(), 105.0)]   # but MAVLink output is IDLE while locked


def test_pipeline_no_target_when_marker_absent():
    car = Detection(900, 900, 1100, 1050, 0.8, 0, "car")
    detector = FakeDetector([car])
    telem = StaticTelemetryProvider(25.0, 121.0, 90.0, 0.0)
    sink = FakeSink()
    pipe = Pipeline(
        reader=object(), detector=detector, telemetry=telem,
        tracker=TargetTracker(n_frames=1), sink=sink, amsl_fn=lambda: None,
    )
    pipe._process(np.zeros((1080, 1920, 3), dtype=np.uint8))
    assert pipe.latest_targets() == []
    # sink still pinged with an IDLE (est is None) so the GCS knows there is no lock
    assert sink.calls == [(None, telem.get(), None)]


def test_gimbal_fn_feeds_geolocation_geometry():
    from uav_target_locator.geolocate import GimbalOrientation

    car = Detection(900, 900, 1100, 1050, 0.8, 0, "car")
    marker = Detection(980, 930, 1020, 970, 0.7, 1, "marker")
    telem = StaticTelemetryProvider(25.0, 121.0, 90.0, 0.0)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    sink_nadir = FakeSink()
    Pipeline(
        reader=object(), detector=FakeDetector([car, marker]), telemetry=telem,
        tracker=TargetTracker(n_frames=1), sink=sink_nadir, min_containment=0.80,
    )._process(frame)

    sink_oblique = FakeSink()
    Pipeline(
        reader=object(), detector=FakeDetector([car, marker]), telemetry=telem,
        tracker=TargetTracker(n_frames=1), sink=sink_oblique, min_containment=0.80,
        gimbal_fn=lambda: GimbalOrientation(pitch_deg=-45.0),
    )._process(frame)

    nadir_est = sink_nadir.calls[0][0]
    oblique_est = sink_oblique.calls[0][0]
    assert nadir_est is not None and nadir_est.valid
    assert oblique_est is not None and oblique_est.valid
    # The commanded orientation must reach the geometry: the same pixel geolocates
    # to a materially different spot under a -45 deg pitch than under nadir.
    # (This bbox sits low in the frame, so the oblique estimate is CLOSER: ~33 m vs ~42 m.)
    assert abs((oblique_est.distance_m or 0.0) - (nadir_est.distance_m or 0.0)) > 5.0
    assert oblique_est.target_lat_deg != nadir_est.target_lat_deg

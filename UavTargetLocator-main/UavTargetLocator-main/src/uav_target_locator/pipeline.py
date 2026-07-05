"""Pipeline: stream -> detect -> (confirm targets, locate GPS) -> draw -> latest JPEG.

Runs inference in its own background thread. When it can't keep up it simply
processes the newest available frame next time (FrameSource already dropped the
stale ones), so latency never accumulates.

Exposes `latest_jpeg()` (MJPEG view), `latest_detections()` (all raw boxes, debug),
and `latest_targets()` (confirmed marker-on-car targets, debug). Confirmed targets
are geolocated from the CAR box and the single best one is transmitted over MAVLink
by the injected sink.
"""

from __future__ import annotations

import threading
import time

import cv2
import numpy as np

from .confirm import confirm_targets
from .detector import Detector
from .intrinsics import intrinsics_from_fov, load_intrinsics_json
from .locate import locate
from .overlay import draw_detections, draw_status, draw_targets
from .capture import FrameSource
from .telemetry import TelemetryProvider
from .tracker import TargetTracker, pick_best


def _placeholder(text: str) -> np.ndarray:
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(img, text, (40, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2, cv2.LINE_AA)
    return img


class Pipeline:
    def __init__(
        self,
        reader: FrameSource,
        detector: Detector,
        jpeg_quality: int = 80,
        telemetry: TelemetryProvider | None = None,
        hfov_deg: float = 82.1,
        intrinsics_json: str = "",
        tracker: TargetTracker | None = None,
        sink=None,
        amsl_fn=None,
        min_containment: float = 0.80,
        min_marker_conf: float = 0.30,
        min_car_conf: float = 0.25,
        camera_to_body_yaw_offset_deg: float = 0.0,
        locked_fn=None,
        gimbal_fn=None,
    ):
        self._reader = reader
        self._detector = detector
        self._telemetry = telemetry
        self._hfov_deg = hfov_deg
        self._intrinsics_json = intrinsics_json
        self._encode_params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)]

        self._tracker = tracker or TargetTracker()
        self._sink = sink
        self._amsl_fn = amsl_fn or (lambda: None)
        self._min_containment = min_containment
        self._min_marker_conf = min_marker_conf
        self._min_car_conf = min_car_conf
        self._camera_to_body_yaw_offset_deg = camera_to_body_yaw_offset_deg
        # Returns True while the gimbal is locked off nadir; target geolocations are then
        # invalid, so we emit IDLE instead of streaming garbage coordinates to the GCS.
        self._locked_fn = locked_fn or (lambda: False)
        # Returns the commanded gimbal orientation for geolocation; None means "assume
        # nadir" (no controllable gimbal). Open loop: commanded, not measured.
        self._gimbal_fn = gimbal_fn

        self._lock = threading.Lock()
        self._jpeg: bytes | None = None
        self._detections: list[dict] = []
        self._targets: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._fps = 0.0
        self._intrinsics_cache: dict[tuple[int, int], object] = {}

    def start(self) -> "Pipeline":
        self._thread = threading.Thread(target=self._run, name="pipeline", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        if self._telemetry:
            self._telemetry.stop()

    def latest_jpeg(self) -> bytes | None:
        with self._lock:
            return self._jpeg

    def latest_detections(self) -> list[dict]:
        with self._lock:
            return list(self._detections)

    def latest_targets(self) -> list[dict]:
        with self._lock:
            return list(self._targets)

    # --- internals ---
    def _intrinsics(self, width: int, height: int):
        key = (width, height)
        if key not in self._intrinsics_cache:
            if self._intrinsics_json:
                self._intrinsics_cache[key] = load_intrinsics_json(self._intrinsics_json)
            else:
                self._intrinsics_cache[key] = intrinsics_from_fov(width, height, self._hfov_deg)
        return self._intrinsics_cache[key]

    def _publish(self, frame: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", frame, self._encode_params)
        if ok:
            with self._lock:
                self._jpeg = buf.tobytes()

    def _process(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        try:
            dets = self._detector.detect(frame)
        except Exception as exc:
            cv2.putText(frame, f"infer error: {exc}", (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            self._publish(frame)
            return

        telem = self._telemetry.get() if self._telemetry else None
        intr = self._intrinsics(w, h) if telem is not None else None
        gimbal = self._gimbal_fn() if self._gimbal_fn is not None else None

        # Raw detections (unchanged /detections behaviour).
        items = []
        records = []
        for det in dets:
            est = locate(det, w, h, telem, intr, self._camera_to_body_yaw_offset_deg,
                         gimbal=gimbal)
            items.append((det, est))
            rec = {
                "name": det.name, "conf": round(det.conf, 3),
                "bbox": [round(det.x1), round(det.y1), round(det.x2), round(det.y2)],
            }
            if est is not None:
                rec["gps"] = est.to_dict()
            records.append(rec)
        draw_detections(frame, items)

        # Confirmed marker-on-car targets: geolocate the CAR box.
        candidates = confirm_targets(
            dets,
            min_marker_conf=self._min_marker_conf,
            min_car_conf=self._min_car_conf,
            min_containment=self._min_containment,
        )
        tracks = self._tracker.update(candidates)
        best = pick_best(tracks, w, h)

        target_items = []
        target_records = []
        est_by_id: dict[int, object] = {}
        for tr in tracks:
            est = locate(tr.car, w, h, telem, intr, self._camera_to_body_yaw_offset_deg,
                         gimbal=gimbal)
            est_by_id[tr.track_id] = est
            target_items.append((tr, est))
            rec = {
                "track_id": tr.track_id,
                "containment": round(tr.containment, 3),
                "conf": round(tr.car.conf, 3),
                "bbox": [round(tr.car.x1), round(tr.car.y1), round(tr.car.x2), round(tr.car.y2)],
                "marker_bbox": [round(tr.marker.x1), round(tr.marker.y1),
                                round(tr.marker.x2), round(tr.marker.y2)],
                "is_best": best is not None and tr.track_id == best.track_id,
            }
            if est is not None:
                rec["gps"] = est.to_dict()
            target_records.append(rec)
        draw_targets(frame, target_items, best_id=best.track_id if best else None)

        # Report the single best target (or IDLE when none) over MAVLink.
        if self._sink is not None:
            best_est = est_by_id.get(best.track_id) if best else None
            if self._locked_fn():
                best_est = None   # gimbal off nadir -> geolocation invalid -> emit IDLE
            self._sink.send_best(best_est, telem, self._amsl_fn())

        state = "off" if self._telemetry is None else ("ok" if telem is not None else "no-fix")
        draw_status(frame, self._fps, state)

        with self._lock:
            self._detections = records
            self._targets = target_records
        self._publish(frame)

    def _run(self) -> None:
        last = time.monotonic()
        while not self._stop.is_set():
            frame = self._reader.read()
            if frame is None:
                self._publish(_placeholder("Waiting for drone stream..."))
                with self._lock:
                    self._detections = []
                    self._targets = []
                time.sleep(0.1)
                continue

            now = time.monotonic()
            dt = now - last
            last = now
            if dt > 0:
                self._fps = 0.9 * self._fps + 0.1 * (1.0 / dt)

            try:
                self._publish(frame)
                self._process(frame)
            except Exception as exc:
                cv2.putText(frame, f"pipeline error: {exc}", (20, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                self._publish(frame)

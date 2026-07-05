"""Latest-frame-only capture with auto-reconnect. Source-agnostic:

- an int / "N" / "/dev/videoN" V4L2 device (HDMI->USB capture card), or
- a stream URL (rtsp://, udp://, http://) / file path via FFmpeg, or
- a GStreamer pipeline string (contains "!").

A background thread continuously drains the capture and keeps ONLY the newest
frame, so the pipeline always processes the freshest image and never accumulates
latency. read() returns None until a frame is available; the reader auto-reconnects
with exponential backoff and never raises into the consumer.
"""

from __future__ import annotations

import os
import threading
import time

import cv2

# FFmpeg: TCP transport + small buffers -> lower latency for RTSP/UDP.
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;500000",
)


def _select_backend(source):
    """Map a source to (opencv_source, cv2 backend flag)."""
    if isinstance(source, int):
        return source, cv2.CAP_V4L2
    s = str(source)
    if s.isdigit():
        return int(s), cv2.CAP_V4L2
    if s.startswith("/dev/video"):
        return s, cv2.CAP_V4L2
    if "!" in s:                       # GStreamer pipeline
        return s, cv2.CAP_GSTREAMER
    return s, cv2.CAP_FFMPEG           # rtsp:// udp:// http:// or a file path


class FrameSource:
    def __init__(self, source, reconnect_max: float = 5.0):
        self._source = source
        self._reconnect_max = reconnect_max
        self._lock = threading.Lock()
        self._frame = None
        self._connected = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._announced_waiting = False

    def start(self) -> "FrameSource":
        self._thread = threading.Thread(target=self._run, name="frame-source", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def read(self):
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    @property
    def connected(self) -> bool:
        return self._connected

    def _open(self):
        src, backend = _select_backend(self._source)
        cap = cv2.VideoCapture(src, backend)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    def _log(self, msg: str) -> None:
        print(f"[capture] {msg}", flush=True)

    def _run(self) -> None:
        backoff = 0.5
        while not self._stop.is_set():
            cap = self._open()
            if not cap.isOpened():
                self._connected = False
                if not self._announced_waiting:
                    self._log(f"waiting for source {self._source} ...")
                    self._announced_waiting = True
                time.sleep(backoff)
                backoff = min(self._reconnect_max, backoff * 2)
                continue

            backoff = 0.5
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if not self._connected:
                    self._log("source connected")
                    self._announced_waiting = False
                self._connected = True
                with self._lock:
                    self._frame = frame
            cap.release()
            if self._connected:
                self._log("source lost, reconnecting ...")
            self._connected = False
            time.sleep(0.2)

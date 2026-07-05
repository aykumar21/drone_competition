"""Live two-stage detector + GPS georeferencing pipeline with a rich overlay.

Stage 1: car model on the full frame.
Stage 2: each car crop -> marker model.
For every detected marker, its full-frame pixel centre is georeferenced to a
GPS coordinate using onboard telemetry (live MAVLink, or simulated) and the
fixed 45 deg camera geometry from :mod:`geolocation`.

The original scripts/pipeline_infer.py is left untouched; this file re-uses the
same two-stage logic and adds telemetry + GPS + an attractive overlay, and
works on images, folders, video files, and camera/RTSP streams.

Examples
--------
Simulated telemetry over the test images::

    .venv/bin/python scripts/pipeline_live.py --source testing_dataset \
        --device 0 --out runs/pipeline_live

Live on a Jetson (serial to the flight controller)::

    .venv/bin/python scripts/pipeline_live.py --source 0 --save-video \
        --mavlink /dev/ttyTHS1 --out runs/pipeline_live

Live over UDP (SITL / MAVProxy forward)::

    .venv/bin/python scripts/pipeline_live.py --source rtsp://... \
        --mavlink udp:127.0.0.1:14550 --save-video
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
from ultralytics import YOLO

from geolocation import build_camera, marker_gps
from telemetry import get_telemetry_source

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CAR = ROOT / "runs/car_yolov11s_1280_v2/weights/best.pt"
DEFAULT_MARKER = ROOT / "runs/marker_yolov11s_1280/weights/best.pt"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".MP4", ".MOV", ".AVI"}

# Colours (BGR)
C_MARKED = (60, 60, 235)     # red-ish  (car with marker)
C_UNMARKED = (80, 200, 90)   # green    (car without marker)
C_MARKER = (0, 165, 255)     # orange   (marker box)
C_WHITE = (245, 245, 245)
C_MUTED = (185, 185, 185)
C_ACCENT = (90, 220, 255)    # amber accent for GPS
C_LIVE = (90, 230, 120)
C_SIM = (70, 180, 255)


# --------------------------------------------------------------------------- #
# MJPEG streaming server (headless-friendly live preview over HTTP)
# --------------------------------------------------------------------------- #
class MJPEGServer:
    """Serve the latest annotated frame as an MJPEG stream over HTTP.

    Open http://<host>:<port>/ in a browser to watch live inference. Works on
    headless OpenCV builds (no GTK/Qt) and over the network / SSH tunnels.
    """

    def __init__(self, port: int = 8090, quality: int = 80):
        self.port = port
        self.quality = int(max(1, min(100, quality)))
        self._cond = threading.Condition()
        self._frame: bytes | None = None
        self._httpd = None

    def update(self, bgr) -> None:
        ok, buf = cv2.imencode(".jpg", bgr,
                               [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            return
        data = buf.tobytes()
        with self._cond:
            self._frame = data
            self._cond.notify_all()

    def start(self) -> None:
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_a):  # silence per-request logging
                pass

            def do_GET(self):  # noqa: N802
                if self.path in ("/", "/index.html"):
                    body = (
                        b"<!doctype html><html><head><meta charset='utf-8'>"
                        b"<title>drone_competition | live inference</title>"
                        b"<style>html,body{margin:0;height:100%;background:#0d0d0f;}"
                        b"img{width:100vw;height:100vh;object-fit:contain;}</style>"
                        b"</head><body><img src='/stream'></body></html>")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/stream":
                    self.send_response(200)
                    self.send_header("Age", "0")
                    self.send_header("Cache-Control", "no-cache, private")
                    self.send_header("Pragma", "no-cache")
                    self.send_header(
                        "Content-Type",
                        "multipart/x-mixed-replace; boundary=FRAME")
                    self.end_headers()
                    try:
                        while True:
                            with server._cond:
                                server._cond.wait(timeout=5.0)
                                frame = server._frame
                            if frame is None:
                                continue
                            self.wfile.write(b"--FRAME\r\n")
                            self.wfile.write(b"Content-Type: image/jpeg\r\n")
                            self.wfile.write(
                                f"Content-Length: {len(frame)}\r\n\r\n".encode())
                            self.wfile.write(frame)
                            self.wfile.write(b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    return
                self.send_error(404)

        self._httpd = ThreadingHTTPServer(("0.0.0.0", self.port), Handler)
        self._httpd.daemon_threads = True
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()


# --------------------------------------------------------------------------- #
# Source abstraction: unify images / folders / video / streams into frames
# --------------------------------------------------------------------------- #
def _is_int(s: str) -> bool:
    try:
        int(s)
        return True
    except (TypeError, ValueError):
        return False


class FrameSource:
    """Yields (name, frame) pairs and reports whether it is a video stream."""

    def __init__(self, source: str):
        self.source = source
        self.is_video = False
        self.fps = 0.0
        self._images: list[Path] = []
        self._cap = None

        p = Path(source)
        if _is_int(source) or "://" in source:
            # webcam index or stream URL
            self.is_video = True
            cap_arg = int(source) if _is_int(source) else source
            self._cap = cv2.VideoCapture(cap_arg)
            self.fps = self._cap.get(cv2.CAP_PROP_FPS) or 0.0
        elif p.is_file() and p.suffix in VIDEO_EXTS:
            self.is_video = True
            self._cap = cv2.VideoCapture(str(p))
            self.fps = self._cap.get(cv2.CAP_PROP_FPS) or 0.0
        elif p.is_file() and p.suffix in IMG_EXTS:
            self._images = [p]
        elif p.is_dir():
            self._images = sorted(q for q in p.rglob("*") if q.suffix in IMG_EXTS)
        else:
            raise SystemExit(f"Unsupported / missing source: {source}")

        if self.is_video and (self._cap is None or not self._cap.isOpened()):
            raise SystemExit(f"Could not open video/stream source: {source}")
        if not self.is_video and not self._images:
            raise SystemExit(f"No images found at {source}")

    def frames(self):
        if self.is_video:
            idx = 0
            while True:
                ok, frame = self._cap.read()
                if not ok:
                    break
                yield f"frame_{idx:06d}", frame
                idx += 1
        else:
            for pth in self._images:
                frame = cv2.imread(str(pth))
                if frame is None:
                    print(f"skip unreadable {pth}")
                    continue
                yield pth.name, frame

    def release(self):
        if self._cap is not None:
            self._cap.release()


# --------------------------------------------------------------------------- #
# Overlay drawing helpers
# --------------------------------------------------------------------------- #
def _panel(img, x1, y1, x2, y2, color=(20, 20, 20), alpha=0.55):
    """Draw a translucent filled rectangle in-place."""
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(img.shape[1], x2); y2 = min(img.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return
    sub = img[y1:y2, x1:x2]
    overlay = sub.copy()
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, sub, 1 - alpha, 0, sub)


def _text(img, s, org, scale=0.6, color=C_WHITE, thick=1, shadow=True):
    if shadow:
        cv2.putText(img, s, (org[0] + 1, org[1] + 1), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick,
                cv2.LINE_AA)


def _label_box(img, x, y, text, fg=C_WHITE, bg=(30, 30, 30), scale=0.55, thick=1):
    """A small filled label chip with text, top-left anchored at (x, y)."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    pad = 4
    y0 = max(0, y - th - 2 * pad)
    _panel(img, x, y0, x + tw + 2 * pad, y0 + th + 2 * pad, color=bg, alpha=0.65)
    cv2.putText(img, text, (x + pad, y0 + th + pad - 1), cv2.FONT_HERSHEY_SIMPLEX,
                scale, fg, thick, cv2.LINE_AA)


def draw_overlay(img, frame_name, stats, cars, primary_gps, telem, is_live):
    """Render header (GPS), stats panel, and per-detection annotations."""
    h, w = img.shape[:2]

    # ---- per-car / per-marker boxes ----
    for car in cars:
        x1, y1, x2, y2 = car["xyxy"]
        marked = car["has_marker"]
        color = C_MARKED if marked else C_UNMARKED
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        if marked:
            best = max(m["conf"] for m in car["markers"])
            _label_box(img, x1, y1, f"car {car['car_conf']:.2f}  +MARKER {best:.2f}",
                       fg=C_WHITE, bg=(40, 40, 150))
        else:
            _label_box(img, x1, y1, f"car {car['car_conf']:.2f}",
                       fg=C_WHITE, bg=(30, 90, 40))

        for m in car["markers"]:
            bx1, by1, bx2, by2 = m["xyxy"]
            cv2.rectangle(img, (bx1, by1), (bx2, by2), C_MARKER, 2, cv2.LINE_AA)
            _text(img, f"{m['conf']:.2f}", (bx1, max(12, by1 - 6)),
                  scale=0.5, color=C_MARKER, thick=1)
            if m.get("gps"):
                gtxt = f"{m['gps']['lat']:.6f}, {m['gps']['lon']:.6f}"
                _label_box(img, bx1, by2 + 20, gtxt, fg=C_ACCENT, bg=(25, 25, 25),
                           scale=0.48)

    # ---- top header bar: primary marker GPS ----
    hdr_h = 58
    _panel(img, 0, 0, w, hdr_h, color=(15, 15, 18), alpha=0.62)
    cv2.line(img, (0, hdr_h), (w, hdr_h), C_ACCENT, 2, cv2.LINE_AA)
    if primary_gps is not None:
        _text(img, "MARKER GPS", (16, 24), scale=0.6, color=C_MUTED, thick=1)
        gps_str = f"{primary_gps['lat']:.6f},  {primary_gps['lon']:.6f}"
        _text(img, gps_str, (16, 48), scale=0.92, color=C_ACCENT, thick=2)
        rng = f"ground range {primary_gps['ground_range_m']:.0f} m"
        (tw, _), _ = cv2.getTextSize(gps_str, cv2.FONT_HERSHEY_SIMPLEX, 0.92, 2)
        _text(img, rng, (16 + tw + 24, 48), scale=0.6, color=C_MUTED, thick=1)
    else:
        _text(img, "MARKER GPS", (16, 24), scale=0.6, color=C_MUTED, thick=1)
        dg = (f"drone {telem.lat:.6f}, {telem.lon:.6f}"
              if telem is not None else "\u2014")
        _text(img, "\u2014   (no marker)", (16, 48), scale=0.9, color=C_MUTED,
              thick=2)
        _text(img, dg, (300, 48), scale=0.55, color=C_MUTED, thick=1)

    # ---- stats panel (second row, top-left) ----
    py = hdr_h + 10
    _panel(img, 10, py, 470, py + 92, color=(15, 15, 18), alpha=0.55)
    import math
    yaw_deg = (math.degrees(telem.yaw) % 360.0) if telem is not None else 0.0
    alt = telem.alt_agl if telem is not None else 0.0
    _text(img, f"Frame: {stats['frame']}", (22, py + 24), scale=0.58)
    _text(img, f"FPS: {stats['fps']:.1f}", (170, py + 24), scale=0.58)
    _text(img, f"Latency: {stats['latency_ms']:.1f} ms", (290, py + 24), scale=0.58)
    _text(img, f"Cars: {stats['cars']}", (22, py + 50), scale=0.58)
    _text(img, f"Markers: {stats['markers']}", (170, py + 50), scale=0.58)
    _text(img, f"Alt(AGL): {alt:.1f} m", (22, py + 76), scale=0.58, color=C_MUTED)
    _text(img, f"Heading: {yaw_deg:.0f} deg", (200, py + 76), scale=0.58,
          color=C_MUTED)

    # telemetry status chip (top-right)
    chip = "TELEMETRY: LIVE" if is_live else "TELEMETRY: SIMULATED"
    ccol = C_LIVE if is_live else C_SIM
    (tw, th), _ = cv2.getTextSize(chip, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cx0 = w - tw - 24
    _panel(img, cx0 - 12, 12, w - 8, 12 + th + 12, color=(15, 15, 18), alpha=0.6)
    cv2.circle(img, (cx0 - 2, 12 + (th + 12) // 2), 5, ccol, -1, cv2.LINE_AA)
    _text(img, chip, (cx0 + 10, 12 + th + 4), scale=0.55, color=ccol, thick=1)
    return img


# --------------------------------------------------------------------------- #
# Model resolution + detection (two-stage, optionally pipelined / downscaled)
# --------------------------------------------------------------------------- #
def resolve_weights(path: str | Path) -> str:
    """Prefer a TensorRT ``.engine`` beside the ``.pt`` weights when present."""
    p = Path(path)
    engine = p.with_suffix(".engine")
    if engine.is_file():
        return str(engine)
    return str(p)


def _predict_opts(args, half: bool) -> dict:
    """Shared Ultralytics predict kwargs tuned for throughput."""
    return dict(device=args.device, half=half, verbose=False, stream=False)


def _marker_predict_batched(marker_model, crops, args, half, marker_imgsz, trt_batch):
    """Run marker model on crop list, padding/chunking for static TRT batch."""
    import numpy as np
    opts = {**_predict_opts(args, half), "conf": args.marker_conf,
            "imgsz": marker_imgsz}
    n = len(crops)
    if not trt_batch or n <= trt_batch:
        batch, n_real = crops, n
        if trt_batch and 0 < n < trt_batch:
            batch = crops + [np.zeros_like(crops[0])] * (trt_batch - n)
        return marker_model.predict(batch, **opts)[:n_real]
    merged = []
    for i in range(0, n, trt_batch):
        chunk = crops[i:i + trt_batch]
        n_real = len(chunk)
        if n_real < trt_batch:
            chunk = chunk + [np.zeros_like(chunk[0])] * (trt_batch - n_real)
        merged.extend(marker_model.predict(chunk, **opts)[:n_real])
    return merged


def _car_stage(image, car_model, args, half: bool):
    """Stage 1: full-frame car detect. Returns cars skeleton + crop lists."""
    h, w = image.shape[:2]
    car_res = car_model.predict(
        image, conf=args.car_conf, imgsz=args.imgsz, **_predict_opts(args, half))[0]
    cars, crops, offsets, car_to_crop = [], [], [], []
    for box in car_res.boxes:
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
        pw, ph = int((x2 - x1) * args.pad), int((y2 - y1) * args.pad)
        cx1, cy1 = max(0, x1 - pw), max(0, y1 - ph)
        cx2, cy2 = min(w, x2 + pw), min(h, y2 + ph)
        crop = image[cy1:cy2, cx1:cx2]
        cars.append({
            "car_conf": round(float(box.conf[0]), 3),
            "xyxy": [x1, y1, x2, y2],
            "has_marker": False,
            "markers": [],
        })
        if crop.size == 0:
            car_to_crop.append(-1)
        else:
            car_to_crop.append(len(crops))
            crops.append(crop)
            offsets.append((cx1, cy1))
    return cars, crops, offsets, car_to_crop


def _marker_stage(crops, offsets, cars, car_to_crop, marker_model, telem,
                  cam, args, half: bool):
    """Stage 2: batched marker detect + georeference on car crops."""
    marker_imgsz = int(getattr(args, "marker_imgsz", 0) or args.imgsz)
    trt_batch = int(getattr(args, "trt_marker_batch", 0) or 0)
    mk_results = []
    if crops:
        mk_results = _marker_predict_batched(
            marker_model, crops, args, half, marker_imgsz, trt_batch)
    for car, crop_idx in zip(cars, car_to_crop):
        if crop_idx < 0:
            continue
        cx1, cy1 = offsets[crop_idx]
        markers = []
        for mb in mk_results[crop_idx].boxes:
            mx1, my1, mx2, my2 = (int(v) for v in mb.xyxy[0].tolist())
            fx1, fy1 = cx1 + mx1, cy1 + my1
            fx2, fy2 = cx1 + mx2, cy1 + my2
            ucen = (fx1 + fx2) / 2.0
            vcen = (fy1 + fy2) / 2.0
            gps = marker_gps(ucen, vcen, telem, cam,
                             mount_pitch_deg=args.mount_pitch,
                             target_height_m=args.target_height)
            markers.append({
                "conf": round(float(mb.conf[0]), 3),
                "xyxy": [fx1, fy1, fx2, fy2],
                "pixel": [round(ucen, 1), round(vcen, 1)],
                "gps": gps,
            })
        car["markers"] = markers
        car["has_marker"] = len(markers) > 0
    return cars


def detect_and_locate(image, car_model, marker_model, telem, camera, args):
    """Two-stage detect + georeference (single-threaded)."""
    h, w = image.shape[:2]
    cam = camera.scaled_to(w, h) if (w, h) != (camera.width, camera.height) else camera
    half = bool(getattr(args, "half", False))
    cars, crops, offsets, car_to_crop = _car_stage(image, car_model, args, half)
    return _marker_stage(crops, offsets, cars, car_to_crop, marker_model,
                         telem, cam, args, half)


def detect_and_locate_fast(image, car_model, marker_model, telem, camera, args):
    """Like :func:`detect_and_locate` but downscales wide frames for stage-1.

    Car detection runs on a resized copy (``infer_max_width``, default 1920);
    boxes are mapped back to full resolution before cropping for marker stage.
    """
    h, w = image.shape[:2]
    max_w = int(getattr(args, "infer_max_width", 0) or 0)
    half = bool(getattr(args, "half", False))
    cam = camera.scaled_to(w, h) if (w, h) != (camera.width, camera.height) else camera

    if max_w and w > max_w:
        scale = max_w / float(w)
        nw, nh = max_w, max(1, int(h * scale))
        small = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
        cars, _, _, car_to_crop = _car_stage(small, car_model, args, half)
        inv = 1.0 / scale
        full_crops, full_offsets, remap = [], [], []
        for car, cidx in zip(cars, car_to_crop):
            x1, y1, x2, y2 = car["xyxy"]
            x1, y1, x2, y2 = int(x1 * inv), int(y1 * inv), int(x2 * inv), int(y2 * inv)
            car["xyxy"] = [x1, y1, x2, y2]
            if cidx < 0:
                remap.append(-1)
                continue
            pw = int((x2 - x1) * args.pad)
            ph = int((y2 - y1) * args.pad)
            cx1, cy1 = max(0, x1 - pw), max(0, y1 - ph)
            cx2, cy2 = min(w, x2 + pw), min(h, y2 + ph)
            crop = image[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                remap.append(-1)
            else:
                remap.append(len(full_crops))
                full_crops.append(crop)
                full_offsets.append((cx1, cy1))
        return _marker_stage(full_crops, full_offsets, cars, remap,
                             marker_model, telem, cam, args, half)

    return detect_and_locate(image, car_model, marker_model, telem, camera, args)


class FrameInferenceWorker:
    """Overlap GPU inference with CPU video encode / dashboard I/O.

    Submit frame *N* while the main thread renders/writes frame *N-1*.
    """

    def __init__(self, car_model, marker_model, camera, args):
        import queue
        self._car_model = car_model
        self._marker_model = marker_model
        self._camera = camera
        self._args = args
        self._in_q: queue.Queue = queue.Queue(maxsize=1)
        self._out_q: queue.Queue = queue.Queue(maxsize=2)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            item = self._in_q.get()
            if item is None:
                break
            frame, telem, name, fidx = item
            t0 = time.perf_counter()
            cars = detect_and_locate_fast(
                frame, self._car_model, self._marker_model, telem, self._camera, self._args)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            self._out_q.put((frame, telem, cars, latency_ms, name, fidx))

    def submit(self, frame, telem, name: str, fidx: int) -> None:
        self._in_q.put((frame, telem, name, fidx))

    def poll(self):
        import queue
        try:
            return self._out_q.get_nowait()
        except queue.Empty:
            return None

    def take(self, timeout: float = 120.0):
        return self._out_q.get(timeout=timeout)

    def close(self) -> None:
        self._stop.set()
        self._in_q.put(None)
        self._thread.join(timeout=5.0)


def pick_primary_gps(cars):
    """Highest-confidence marker's GPS across all cars, or None."""
    best = None
    for car in cars:
        for m in car["markers"]:
            if m.get("gps") is None:
                continue
            if best is None or m["conf"] > best[0]:
                best = (m["conf"], m["gps"])
    return best[1] if best else None


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True,
                    help="image file, folder, video file, camera index, or RTSP URL")
    ap.add_argument("--car-weights", default=str(DEFAULT_CAR))
    ap.add_argument("--marker-weights", default=str(DEFAULT_MARKER))
    ap.add_argument("--car-conf", type=float, default=0.25)
    ap.add_argument("--marker-conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--marker-imgsz", type=int, default=448,
                    help="imgsz for the batched marker stage (crops are small)")
    ap.add_argument("--half", action="store_true",
                    help="FP16 inference (recommended on Jetson/CUDA)")
    ap.add_argument("--pad", type=float, default=0.10)
    ap.add_argument("--device", default="0", help="cuda device index or 'cpu'")
    ap.add_argument("--out", default=str(ROOT / "runs/pipeline_live"))
    ap.add_argument("--save-video", action="store_true",
                    help="write an mp4 instead of/in addition to frames")
    ap.add_argument("--show", action="store_true",
                    help="display a live OpenCV preview window (needs a GUI-enabled "
                         "OpenCV build; press q/Esc to quit)")
    ap.add_argument("--window-scale", type=float, default=1.0,
                    help="scale factor for the preview window size")
    ap.add_argument("--stream", action="store_true",
                    help="serve a live MJPEG preview over HTTP (headless-friendly); "
                         "open http://<host>:<port>/ in a browser")
    ap.add_argument("--stream-port", type=int, default=8090,
                    help="port for the MJPEG stream server")
    ap.add_argument("--stream-quality", type=int, default=80,
                    help="JPEG quality (1-100) for the MJPEG stream")

    # camera / geometry
    ap.add_argument("--mount-pitch", type=float, default=45.0,
                    help="camera downward tilt in degrees (fixed rig)")
    ap.add_argument("--camera", default="gopro_linear",
                    help="camera preset: gopro_linear|gopro_wide|gopro_narrow")
    ap.add_argument("--hfov", type=float, default=None,
                    help="override horizontal FOV (deg); supersedes --camera")
    ap.add_argument("--target-height", type=float, default=1.5,
                    help="height of the marker target above ground (m), e.g. car roof")

    # telemetry
    ap.add_argument("--mavlink", default=None,
                    help="MAVLink conn string, e.g. udp:127.0.0.1:14550 or /dev/ttyTHS1")
    ap.add_argument("--sim-lat", type=float, default=25.0330)
    ap.add_argument("--sim-lon", type=float, default=121.5654)
    ap.add_argument("--sim-alt", type=float, default=40.0)
    ap.add_argument("--sim-yaw", type=float, default=0.0, help="simulated heading (deg)")
    ap.add_argument("--sim-animate", action="store_true",
                    help="slowly drift simulated yaw so a demo isn't static")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- models ---
    print("[pipeline] loading models ...")
    car_model = YOLO(args.car_weights)
    marker_model = YOLO(args.marker_weights)

    # --- camera model ---
    camera = build_camera(args.camera, hfov_deg=args.hfov)
    print(f"[pipeline] camera: {camera}")

    # --- telemetry source ---
    sim_kwargs = dict(lat=args.sim_lat, lon=args.sim_lon, alt_agl=args.sim_alt,
                      yaw=args.sim_yaw, animate=args.sim_animate)
    telem_src = get_telemetry_source(args.mavlink, sim_kwargs)
    is_live = getattr(telem_src, "is_live", False)

    # --- source ---
    src = FrameSource(args.source)
    writer = None
    save_video = args.save_video or src.is_video

    win = "drone_competition | live inference"
    if args.show:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    mjpeg = None
    if args.stream:
        mjpeg = MJPEGServer(port=args.stream_port, quality=args.stream_quality)
        mjpeg.start()
        print(f"[pipeline] MJPEG live stream on "
              f"http://0.0.0.0:{args.stream_port}/  (open in a browser)")

    results = []
    ema_fps = 0.0
    frame_idx = 0
    t_last = time.time()
    stopped = False

    for name, frame in src.frames():
        telem = telem_src.read()

        t0 = time.perf_counter()
        cars = detect_and_locate(frame, car_model, marker_model, telem, camera, args)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        now = time.time()
        inst_fps = 1.0 / max(1e-6, now - t_last)
        t_last = now
        ema_fps = inst_fps if ema_fps == 0 else 0.9 * ema_fps + 0.1 * inst_fps

        n_cars = len(cars)
        n_markers = sum(len(c["markers"]) for c in cars)
        primary_gps = pick_primary_gps(cars)

        stats = {"frame": frame_idx, "fps": ema_fps, "cars": n_cars,
                 "markers": n_markers, "latency_ms": latency_ms}
        annotated = draw_overlay(frame, name, stats, cars, primary_gps, telem, is_live)

        # --- live preview window ---
        if args.show:
            disp = annotated
            if args.window_scale != 1.0:
                disp = cv2.resize(
                    annotated, None, fx=args.window_scale, fy=args.window_scale,
                    interpolation=cv2.INTER_AREA)
            cv2.imshow(win, disp)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # q or Esc
                print("[pipeline] quit requested from preview window")
                stopped = True

        if mjpeg is not None:
            mjpeg.update(annotated)

        # --- write output ---
        if save_video:
            if writer is None:
                h, w = annotated.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                out_fps = src.fps if (src.is_video and src.fps > 1) else 10.0
                writer = cv2.VideoWriter(str(out_dir / "output.mp4"), fourcc,
                                         out_fps, (w, h))
            writer.write(annotated)
        if not src.is_video:
            cv2.imwrite(str(out_dir / name), annotated)

        # --- json record ---
        results.append({
            "frame": frame_idx,
            "name": name,
            "telemetry": {
                "lat": telem.lat, "lon": telem.lon, "alt_agl": telem.alt_agl,
                "yaw_deg": round((telem.yaw * 180.0 / 3.141592653589793) % 360.0, 2),
                "source": telem.source,
            },
            "cars": n_cars,
            "markers": n_markers,
            "latency_ms": round(latency_ms, 1),
            "primary_gps": primary_gps,
            "detections": cars,
        })

        pg = (f"{primary_gps['lat']:.6f},{primary_gps['lon']:.6f}"
              if primary_gps else "-")
        print(f"[{frame_idx:04d}] {name}: cars={n_cars} markers={n_markers} "
              f"fps={ema_fps:4.1f} lat={latency_ms:5.1f}ms gps={pg}")
        frame_idx += 1
        if stopped:
            break

    src.release()
    if args.show:
        cv2.destroyAllWindows()
    if mjpeg is not None:
        mjpeg.stop()
    if writer is not None:
        writer.release()
        print(f"[pipeline] wrote video -> {out_dir / 'output.mp4'}")

    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    print(f"[pipeline] processed {frame_idx} frames -> {out_dir}")
    print(f"[pipeline] results.json + annotated output in {out_dir}")


if __name__ == "__main__":
    main()

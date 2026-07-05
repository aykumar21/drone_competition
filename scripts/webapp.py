"""Web dashboard for the drone_competition two-stage detector + GPS pipeline.

A military-surveillance style control station that can:

  * run **LIVE** inference from a camera index / RTSP stream, or
  * run **PLAYBACK** inference on an uploaded video file,

while streaming the annotated feed (MJPEG) and all live parameters (JSON) to a
browser dashboard. Every run is saved to ``runs/<name>/`` (the uploaded video's
name for playback, or ``live_<timestamp>`` for a camera feed) containing an
annotated ``output.mp4`` and a per-frame ``results.json``.

Run::

    /usr/bin/python3 scripts/webapp.py --host 0.0.0.0 --port 8000

Then open http://<host>:8000/ in a browser.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from flask import (Flask, Response, jsonify, request, send_from_directory)
from werkzeug.utils import secure_filename

from geolocation import build_camera, decimal_to_dms, enrich_gps
from telemetry import SrtTelemetry, get_telemetry_source, parse_srt_telemetry
from pipeline_live import (C_MARKED, C_MARKER, C_UNMARKED, DEFAULT_CAR,
                           DEFAULT_MARKER, IMG_EXTS, VIDEO_EXTS, FrameSource,
                           FrameInferenceWorker, detect_and_locate_fast,
                           pick_primary_gps, resolve_weights)
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
WEBUI = Path(__file__).resolve().parent / "webui"
UPLOAD_DIR = ROOT / "uploads"
RUNS_DIR = ROOT / "runs"


# --------------------------------------------------------------------------- #
# Clean feed renderer: detection boxes only, no info/text overlays
# (all telemetry / stats / GPS are shown in the dashboard panels instead)
# --------------------------------------------------------------------------- #
def render_feed(frame, cars):
    for car in cars:
        x1, y1, x2, y2 = car["xyxy"]
        color = C_MARKED if car["has_marker"] else C_UNMARKED
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        for m in car["markers"]:
            bx1, by1, bx2, by2 = m["xyxy"]
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), C_MARKER, 2, cv2.LINE_AA)
    return frame


# --------------------------------------------------------------------------- #
# Inference engine: single worker thread, one active job at a time
# --------------------------------------------------------------------------- #
class Engine:
    def __init__(self, args):
        self.cfg = SimpleNamespace(
            car_conf=args.car_conf,
            marker_conf=args.marker_conf,
            imgsz=args.imgsz,
            marker_imgsz=args.marker_imgsz,
            half=args.half,
            pad=args.pad,
            device=args.device,
            mount_pitch=args.mount_pitch,
            target_height=args.target_height,
            infer_max_width=args.infer_max_width,
            record_max_width=args.record_max_width,
            pipeline=args.pipeline,
            status_stride=max(1, args.status_stride),
            trt_marker_batch=args.trt_marker_batch,
        )
        car_path = resolve_weights(args.car_weights)
        mk_path = resolve_weights(args.marker_weights)
        print("[webapp] loading models ...")
        print(f"[webapp]   car   -> {car_path}")
        print(f"[webapp]   marker-> {mk_path}")
        self.car_model = YOLO(car_path)
        self.marker_model = YOLO(mk_path)
        self.camera = build_camera(args.camera, hfov_deg=args.hfov)
        print(f"[webapp] camera: {self.camera}")

        self.model_info = {
            "car_weights": Path(car_path).name,
            "marker_weights": Path(mk_path).name,
            "camera": repr(self.camera),
            "tensorrt": str(car_path).endswith(".engine") or str(mk_path).endswith(".engine"),
        }

        # Browser preview settings: keep streaming lightweight so it never
        # steals time from the detection loop (latency / FPS stay bound to
        # inference, not to JPEG encoding of full-res frames).
        self._preview_width = int(getattr(args, "preview_width", 960) or 0)
        self._preview_quality = int(getattr(args, "preview_quality", 75))
        self._preview_interval = 1.0 / max(1.0, float(getattr(args, "preview_fps", 12)))
        self._last_pub = 0.0

        self._cond = threading.Condition()
        self._standby = self._make_standby()
        self._jpeg = self._encode(self._standby)

        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

        self.status = self._idle_status()

    # ---- frame plumbing ---------------------------------------------------- #
    @staticmethod
    def _encode(bgr, quality: int = 75) -> bytes:
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes() if ok else b""

    def _publish(self, bgr, force: bool = False) -> None:
        # Throttle to preview FPS and downscale before JPEG encoding so the
        # web preview costs a fixed, tiny slice of time regardless of the
        # (possibly 4K) inference frame size.
        now = time.time()
        if not force and (now - self._last_pub) < self._preview_interval:
            return
        self._last_pub = now
        h, w = bgr.shape[:2]
        if self._preview_width and w > self._preview_width:
            s = self._preview_width / float(w)
            bgr = cv2.resize(bgr, (self._preview_width, max(1, int(h * s))),
                             interpolation=cv2.INTER_AREA)
        data = self._encode(bgr, self._preview_quality)
        with self._cond:
            self._jpeg = data
            self._cond.notify_all()

    def _make_standby(self):
        h, w = 720, 1280
        img = np.zeros((h, w, 3), np.uint8)
        img[:] = (10, 12, 14)
        for x in range(0, w, 40):
            cv2.line(img, (x, 0), (x, h), (20, 26, 30), 1)
        for y in range(0, h, 40):
            cv2.line(img, (0, y), (w, y), (20, 26, 30), 1)
        cv2.rectangle(img, (40, 40), (w - 40, h - 40), (0, 90, 70), 1)
        cv2.putText(img, "// NO SIGNAL", (w // 2 - 150, h // 2 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 190, 150), 2, cv2.LINE_AA)
        cv2.putText(img, "AWAITING FEED SELECTION", (w // 2 - 175, h // 2 + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 120, 120), 1, cv2.LINE_AA)
        return img

    def mjpeg(self):
        """Generator yielding the latest annotated JPEG as multipart MJPEG."""
        boundary = b"--FRAME\r\n"
        last = None
        while True:
            with self._cond:
                self._cond.wait(timeout=2.0)
                frame = self._jpeg
            if frame is None or frame is last:
                # heartbeat: re-send last frame so the connection stays warm
                if frame is None:
                    continue
            last = frame
            yield (boundary + b"Content-Type: image/jpeg\r\n"
                   + f"Content-Length: {len(frame)}\r\n\r\n".encode()
                   + frame + b"\r\n")

    # ---- status ------------------------------------------------------------ #
    def _idle_status(self) -> dict:
        return {
            "running": False,
            "mode": "IDLE",
            "state": "STANDBY",
            "source": "-",
            "output_dir": "-",
            "frame": 0,
            "total": 0,
            "fps": 0.0,
            "latency_ms": 0.0,
            "elapsed_s": 0.0,
            "cars": 0,
            "markers": 0,
            "total_markers_seen": 0,
            "telemetry": {
                "lat": 0.0, "lon": 0.0, "alt_agl": 0.0,
                "yaw_deg": 0.0, "roll_deg": 0.0, "pitch_deg": 0.0,
                "source": "-", "is_live": False,
            },
            "primary_gps": None,
            "detections": [],
            "message": "System idle. Select a feed source.",
        }

    def get_status(self) -> dict:
        with self._lock:
            st = json.loads(json.dumps(self.status))  # deep copy
        st["model_info"] = self.model_info
        st["config"] = {
            "car_conf": self.cfg.car_conf,
            "marker_conf": self.cfg.marker_conf,
            "imgsz": self.cfg.imgsz,
            "marker_imgsz": self.cfg.marker_imgsz,
            "half": self.cfg.half,
            "device": self.cfg.device,
            "mount_pitch": self.cfg.mount_pitch,
            "target_height": self.cfg.target_height,
        }
        return st

    def _apply_overrides(self, data: dict) -> None:
        for key in ("car_conf", "marker_conf", "mount_pitch", "target_height"):
            if key in data and data[key] not in (None, ""):
                try:
                    setattr(self.cfg, key, float(data[key]))
                except (TypeError, ValueError):
                    pass
        for key in ("imgsz", "marker_imgsz"):
            if data.get(key):
                try:
                    setattr(self.cfg, key, int(data[key]))
                except (TypeError, ValueError):
                    pass
        if "half" in data and data["half"] not in (None, ""):
            self.cfg.half = str(data["half"]).lower() in ("1", "true", "yes", "on")

    # ---- lifecycle --------------------------------------------------------- #
    def is_busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def stop(self, wait: bool = True) -> None:
        self._stop.set()
        if wait and self._thread is not None:
            self._thread.join(timeout=10.0)
        self._thread = None

    @staticmethod
    def _sim_kwargs(data: dict) -> dict:
        return dict(
            lat=float(data.get("sim_lat", 25.0330)),
            lon=float(data.get("sim_lon", 121.5654)),
            alt_agl=float(data.get("sim_alt", 40.0)),
            yaw=float(data.get("sim_yaw", 0.0)),
            animate=bool(data.get("sim_animate", True)),
        )

    def start_live(self, data: dict) -> dict:
        self.stop()
        self._apply_overrides(data)
        # Real-time rig: GoPro on a fixed mount looking 40 deg down. Attitude,
        # heading and position come from the flight controller / IMU, so this
        # tilt is a hard constant and is NOT taken from the dashboard field.
        self.cfg.mount_pitch = 40.0
        source = str(data.get("source", "0"))
        telem_conf = {"mavlink": data.get("mavlink") or None,
                      "sim_kwargs": self._sim_kwargs(data)}
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = RUNS_DIR / f"live_{ts}"
        self._launch(source, out_dir, "LIVE", telem_conf)
        return {"ok": True, "mode": "LIVE", "output_dir": str(out_dir)}

    def start_playback(self, video_path: Path, data: dict,
                       srt_records: list | None = None) -> dict:
        self.stop()
        self._apply_overrides(data)
        telem_conf = {
            "mavlink": data.get("mavlink") or None,
            "sim_kwargs": self._sim_kwargs(data),
            "srt_records": srt_records,
            "srt_yaw": float(data.get("srt_yaw", data.get("sim_yaw", 0.0)) or 0.0),
        }
        out_dir = RUNS_DIR / video_path.stem
        self._launch(str(video_path), out_dir, "PLAYBACK", telem_conf)
        result = {"ok": True, "mode": "PLAYBACK", "output_dir": str(out_dir)}
        if srt_records is not None:
            result["srt_samples"] = len(srt_records)
        return result

    def _launch(self, source, out_dir, mode, telem_conf) -> None:
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._worker,
            args=(source, out_dir, mode, telem_conf),
            daemon=True,
        )
        self._thread.start()

    # ---- the worker -------------------------------------------------------- #
    def _worker(self, source, out_dir, mode, telem_conf) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        with self._lock:
            self.status = self._idle_status()
            self.status.update(running=True, mode=mode, state="INITIALIZING",
                               source=str(source), output_dir=str(out_dir),
                               message=f"Acquiring telemetry + {mode.lower()} source ...")

        srt_records = telem_conf.get("srt_records")
        if srt_records:
            telem_src = SrtTelemetry(srt_records,
                                     yaw_deg=telem_conf.get("srt_yaw", 0.0))
            telem_note = f"SRT telemetry ({len(srt_records)} samples)"
            print(f"[webapp] using {telem_note}.")
        else:
            telem_src = get_telemetry_source(telem_conf.get("mavlink"),
                                             telem_conf.get("sim_kwargs"))
            telem_note = "SIMULATED telemetry (no .SRT sidecar found)"
            print(f"[webapp] WARNING: {telem_note}.")
        is_live_telem = getattr(telem_src, "is_live", False)

        try:
            src = FrameSource(str(source))
        except SystemExit as exc:
            with self._lock:
                self.status.update(running=False, state="ERROR",
                                   message=f"Source error: {exc}")
            self._publish(self._standby, force=True)
            return

        total = 0
        if src.is_video and src._cap is not None:
            total = int(src._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        writer = None
        results = []
        ema_fps = 0.0
        t_last = time.time()
        t_start = time.time()
        frame_idx = 0
        markers_seen = 0

        # per-marker CSV log: marker GPS + drone telemetry, one row per marker
        csv_path = out_dir / "marker_gps_log.csv"
        csv_file = open(csv_path, "w", newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            "timestamp", "frame", "frame_name",
            "marker_id", "marker_conf",
            "marker_lat", "marker_lon", "ground_range_m", "slant_range_m",
            "drone_lat", "drone_lon", "drone_alt_agl_m",
            "drone_roll_deg", "drone_pitch_deg", "drone_yaw_deg",
            "telemetry_source",
        ])
        csv_file.flush()

        with self._lock:
            self.status.update(state="TRACKING", total=total,
                               message=f"{mode} inference active — {telem_note}.")

        pipe = (FrameInferenceWorker(self.car_model, self.marker_model,
                                     self.camera, self.cfg)
                if self.cfg.pipeline else None)
        primed = False

        def _handle(out_frame, telem, cars, latency_ms, name, fidx):
            nonlocal writer, ema_fps, t_last, markers_seen, results
            now = time.time()
            inst_fps = 1.0 / max(1e-6, now - t_last)
            t_last = now
            ema_fps = inst_fps if ema_fps == 0 else 0.9 * ema_fps + 0.1 * inst_fps

            n_cars = len(cars)
            n_markers = sum(len(c["markers"]) for c in cars)
            markers_seen += n_markers
            primary = enrich_gps(pick_primary_gps(cars))

            annotated = render_feed(out_frame, cars)
            rec = annotated
            rw = int(self.cfg.record_max_width or 0)
            if rw and annotated.shape[1] > rw:
                s = rw / float(annotated.shape[1])
                rec = cv2.resize(annotated, (rw, max(1, int(annotated.shape[0] * s))),
                                 interpolation=cv2.INTER_AREA)

            if writer is None:
                h, w = rec.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                out_fps = src.fps if (src.is_video and src.fps > 1) else 10.0
                writer = cv2.VideoWriter(str(out_dir / "output.mp4"), fourcc,
                                         out_fps, (w, h))
            writer.write(rec)
            self._publish(annotated)

            row_ts = datetime.now().isoformat(timespec="milliseconds")
            yaw_deg = round(math.degrees(telem.yaw) % 360.0, 2)
            roll_deg = round(math.degrees(telem.roll), 2)
            pitch_deg = round(math.degrees(telem.pitch), 2)
            mk_id = 0
            drone_lat_dms = decimal_to_dms(telem.lat, is_latitude=True)
            drone_lon_dms = decimal_to_dms(telem.lon, is_latitude=False)
            for c in cars:
                for m in c["markers"]:
                    g = enrich_gps(m.get("gps")) or {}
                    csv_writer.writerow([
                        row_ts, fidx, name,
                        mk_id, m["conf"],
                        g.get("lat_dms", ""),
                        g.get("lon_dms", ""),
                        round(g["ground_range_m"], 2) if g.get("ground_range_m") is not None else "",
                        round(g["slant_range_m"], 2) if g.get("slant_range_m") is not None else "",
                        drone_lat_dms, drone_lon_dms,
                        round(telem.alt_agl, 2),
                        roll_deg, pitch_deg, yaw_deg,
                        telem.source,
                    ])
                    mk_id += 1
            if n_markers:
                csv_file.flush()

            det_list = [{
                "car_conf": c["car_conf"],
                "has_marker": c["has_marker"],
                "xyxy": c["xyxy"],
                "markers": [{"conf": m["conf"], "gps": m["gps"]}
                            for m in c["markers"]],
            } for c in cars]

            if (fidx % self.cfg.status_stride) == 0 or n_markers:
                with self._lock:
                    self.status.update(
                        frame=fidx,
                        fps=round(ema_fps, 2),
                        latency_ms=round(latency_ms, 1),
                        elapsed_s=round(now - t_start, 1),
                        cars=n_cars,
                        markers=n_markers,
                        total_markers_seen=markers_seen,
                        primary_gps=primary,
                        detections=det_list,
                        telemetry={
                            "lat": round(telem.lat, 7),
                            "lon": round(telem.lon, 7),
                            "lat_dms": decimal_to_dms(telem.lat, is_latitude=True),
                            "lon_dms": decimal_to_dms(telem.lon, is_latitude=False),
                            "alt_agl": round(telem.alt_agl, 2),
                            "yaw_deg": round(math.degrees(telem.yaw) % 360.0, 1),
                            "roll_deg": round(math.degrees(telem.roll), 1),
                            "pitch_deg": round(math.degrees(telem.pitch), 1),
                            "source": telem.source,
                            "is_live": is_live_telem,
                        },
                    )

            results.append({
                "frame": fidx,
                "name": name,
                "telemetry": {
                    "lat": telem.lat, "lon": telem.lon, "alt_agl": telem.alt_agl,
                    "yaw_deg": round(math.degrees(telem.yaw) % 360.0, 2),
                    "source": telem.source,
                },
                "cars": n_cars,
                "markers": n_markers,
                "latency_ms": round(latency_ms, 1),
                "primary_gps": primary,
                "detections": cars,
            })

        for name, frame in src.frames():
            if self._stop.is_set():
                break
            telem = telem_src.read()

            if pipe is not None:
                if primed:
                    out_frame, out_telem, cars, latency_ms, out_name, out_fidx = pipe.take()
                    _handle(out_frame, out_telem, cars, latency_ms, out_name, out_fidx)
                else:
                    primed = True
                pipe.submit(frame, telem, name, frame_idx)
            else:
                t0 = time.perf_counter()
                cars = detect_and_locate_fast(
                    frame, self.car_model, self.marker_model,
                    telem, self.camera, self.cfg)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                _handle(frame, telem, cars, latency_ms, name, frame_idx)

            frame_idx += 1

        if pipe is not None and primed and frame_idx > 0:
            out_frame, out_telem, cars, latency_ms, out_name, out_fidx = pipe.take()
            _handle(out_frame, out_telem, cars, latency_ms, out_name, out_fidx)
            pipe.close()

        src.release()
        if writer is not None:
            writer.release()
        csv_file.flush()
        csv_file.close()
        (out_dir / "results.json").write_text(json.dumps(results, indent=2))

        finished = "STOPPED" if self._stop.is_set() else "COMPLETED"
        with self._lock:
            self.status.update(
                running=False, state=finished,
                message=(f"{mode} {finished.lower()} - {frame_idx} frames, "
                         f"{markers_seen} marker hits -> {out_dir.name}/"))
        self._publish(self._standby, force=True)


def _find_srt_sidecar(video_path: Path) -> Path | None:
    """Return a matching ``.SRT`` sidecar for *video_path*, if one exists."""
    stem = video_path.stem
    folders = (video_path.parent, UPLOAD_DIR)

    def _candidates(name: str):
        for folder in folders:
            for ext in (".srt", ".SRT"):
                p = folder / f"{name}{ext}"
                if p.is_file():
                    yield p

    # 1) exact stem: DJI_0034_30s.mp4 -> DJI_0034_30s.srt
    for p in _candidates(stem):
        return p

    # 2) trimmed clips often keep the base flight name in the sidecar
    #    DJI_0034_30s.mp4 + DJI_0034.SRT (strip _30s, _clip, _trim, …)
    base = re.sub(r"_(?:\d+s|clip|trim|short|cut)$", "", stem, flags=re.I)
    if base != stem:
        for p in _candidates(base):
            return p

    # 3) case-insensitive exact stem match in uploads/
    low = stem.lower()
    for folder in folders:
        if not folder.is_dir():
            continue
        for p in folder.iterdir():
            if p.is_file() and p.suffix.lower() == ".srt" and p.stem.lower() == low:
                return p
    return None


def _load_srt_records(text: str) -> list[dict]:
    records = parse_srt_telemetry(text)
    if not records:
        raise ValueError("no telemetry parsed from .SRT")
    return records


# --------------------------------------------------------------------------- #
# Flask app
# --------------------------------------------------------------------------- #
app = Flask(__name__)
ENGINE: Engine | None = None


@app.route("/")
def index():
    return (WEBUI / "dashboard.html").read_text()


@app.route("/video_feed")
def video_feed():
    return Response(ENGINE.mjpeg(),
                    mimetype="multipart/x-mixed-replace; boundary=FRAME")


@app.route("/api/status")
def api_status():
    return jsonify(ENGINE.get_status())


@app.route("/api/start_live", methods=["POST"])
def api_start_live():
    data = request.get_json(silent=True) or {}
    return jsonify(ENGINE.start_live(data))


@app.route("/api/upload", methods=["POST"])
def api_upload():
    if "video" not in request.files:
        return jsonify({"ok": False, "error": "no file field 'video'"}), 400
    f = request.files["video"]
    if not f.filename:
        return jsonify({"ok": False, "error": "empty filename"}), 400
    name = secure_filename(f.filename)
    if Path(name).suffix not in VIDEO_EXTS:
        return jsonify({"ok": False,
                        "error": f"unsupported video type {Path(name).suffix}"}), 400
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    dest = UPLOAD_DIR / name
    f.save(str(dest))

    # optional .SRT telemetry sidecar (DJI-style) for GPS estimation
    srt_records = None
    srt_source = None
    srt_file = request.files.get("srt")
    if srt_file and srt_file.filename:
        try:
            text = srt_file.read().decode("utf-8", errors="ignore")
            srt_records = _load_srt_records(text)
            srt_source = srt_file.filename
            # keep a copy next to the video for the record
            (UPLOAD_DIR / (Path(name).stem + ".srt")).write_text(text)
        except Exception as exc:  # noqa: BLE001
            return jsonify({"ok": False,
                            "error": f"SRT parse failed: {exc}"}), 400
    else:
        sidecar = _find_srt_sidecar(dest)
        if sidecar is not None:
            try:
                text = sidecar.read_text(encoding="utf-8", errors="ignore")
                srt_records = _load_srt_records(text)
                srt_source = sidecar.name
                print(f"[webapp] auto-loaded SRT sidecar {sidecar}")
            except Exception as exc:  # noqa: BLE001
                print(f"[webapp] WARNING: sidecar {sidecar} failed to parse: {exc}")

    # options may be passed as form fields
    data = {k: v for k, v in request.form.items()}
    result = ENGINE.start_playback(dest, data, srt_records=srt_records)
    if srt_source and srt_records is not None:
        result["srt_source"] = srt_source
    return jsonify(result)


@app.route("/api/stop", methods=["POST"])
def api_stop():
    ENGINE.stop()
    return jsonify({"ok": True})


@app.route("/api/runs")
def api_runs():
    items = []
    if RUNS_DIR.exists():
        for d in sorted(RUNS_DIR.iterdir(), key=lambda p: p.stat().st_mtime,
                        reverse=True):
            if not d.is_dir():
                continue
            rj = d / "results.json"
            out = d / "output.mp4"
            if rj.exists() or out.exists():
                items.append({
                    "name": d.name,
                    "has_video": out.exists(),
                    "has_json": rj.exists(),
                    "mtime": datetime.fromtimestamp(d.stat().st_mtime)
                    .strftime("%Y-%m-%d %H:%M:%S"),
                })
    return jsonify(items[:40])


@app.route("/runs/<path:relpath>")
def serve_run(relpath):
    return send_from_directory(RUNS_DIR, relpath)


def build_argparser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--car-weights", default=str(DEFAULT_CAR))
    ap.add_argument("--marker-weights", default=str(DEFAULT_MARKER))
    ap.add_argument("--car-conf", type=float, default=0.25)
    ap.add_argument("--marker-conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=960,
                    help="car stage inference size (960 is faster than 1280 on Orin)")
    ap.add_argument("--marker-imgsz", type=int, default=384,
                    help="imgsz for the batched marker stage (crops are small)")
    ap.add_argument("--half", action="store_true", default=True,
                    help="FP16 inference (default on; use --no-half to disable)")
    ap.add_argument("--no-half", dest="half", action="store_false")
    ap.add_argument("--pad", type=float, default=0.10)
    ap.add_argument("--device", default="0")
    ap.add_argument("--infer-max-width", type=int, default=1920,
                    help="downscale 4K frames to this width for car detection (0=off)")
    ap.add_argument("--record-max-width", type=int, default=1920,
                    help="max width of saved output.mp4 (0=full res)")
    ap.add_argument("--pipeline", action="store_true", default=True,
                    help="overlap inference with video encode (default on)")
    ap.add_argument("--no-pipeline", dest="pipeline", action="store_false")
    ap.add_argument("--status-stride", type=int, default=2,
                    help="update dashboard JSON every N frames")
    ap.add_argument("--trt-marker-batch", type=int, default=8,
                    help="static TRT batch size for marker engine (pad/chunk crops)")
    ap.add_argument("--camera", default="gopro_linear")
    ap.add_argument("--hfov", type=float, default=None)
    ap.add_argument("--mount-pitch", type=float, default=40.0,
                    help="camera down-tilt (deg); LIVE always forces 40")
    ap.add_argument("--target-height", type=float, default=1.5)
    ap.add_argument("--preview-width", type=int, default=960,
                    help="max width of the browser MJPEG preview (0 = full res)")
    ap.add_argument("--preview-fps", type=float, default=12.0,
                    help="cap the preview stream FPS so it never throttles inference")
    ap.add_argument("--preview-quality", type=int, default=75,
                    help="JPEG quality for the browser preview (lower = cheaper)")
    return ap


def main():
    global ENGINE
    args = build_argparser().parse_args()
    ENGINE = Engine(args)
    print(f"[webapp] ready -> http://{args.host}:{args.port}/")
    app.run(host=args.host, port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()

"""FastAPI MJPEG server. A phone/tablet browser opens `/` and sees the annotated
live feed via an <img> tag pointed at `/stream` (multipart/x-mixed-replace)."""

from __future__ import annotations

import asyncio

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, Response, StreamingResponse

from .pipeline import Pipeline

_PAGE = """<!doctype html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>uav-target-locator — RT-DETR Live</title>
<style>
  html,body{margin:0;background:#111;height:100%}
  .wrap{display:flex;align-items:center;justify-content:center;height:100%}
  img{max-width:100%;max-height:100vh}
</style></head>
<body><div class="wrap"><img src="/stream" alt="live"></div></body></html>
"""

BOUNDARY = "frame"


def create_app(pipeline: Pipeline, fps_cap: int = 30, gimbal=None) -> FastAPI:
    app = FastAPI(title="uav-target-locator")
    frame_interval = 1.0 / max(1, fps_cap)

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return _PAGE

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"ok": True, "has_frame": pipeline.latest_jpeg() is not None}

    @app.get("/detections")
    async def detections() -> dict:
        """Latest detections with GPS estimates (when telemetry is available).
        Suitable for downstream consumers / debugging."""
        return {"detections": pipeline.latest_detections()}

    @app.get("/targets")
    async def targets() -> dict:
        """Confirmed marker-on-car targets (debug view). The single best target is
        also transmitted over MAVLink; this endpoint is not a comms channel."""
        return {"targets": pipeline.latest_targets()}

    @app.post("/gimbal/nadir")
    async def gimbal_nadir() -> dict:
        """Release any ROI lock and return the gimbal to the scan orientation
        (default nadir). Operator control."""
        if gimbal is None:
            return {"ok": False, "error": "gimbal disabled"}
        gimbal.release()
        return {"ok": True, "state": "nadir"}

    @app.post("/gimbal/lock/{track_id}")
    async def gimbal_lock(track_id: int) -> dict:
        """Point the gimbal at the confirmed target with this track_id (ROI). Scanning
        stops until /gimbal/nadir is called."""
        if gimbal is None:
            return {"ok": False, "error": "gimbal disabled"}
        for t in pipeline.latest_targets():
            if t.get("track_id") == track_id:
                gps = t.get("gps")
                if not gps or gps.get("target_lat") is None or gps.get("target_lon") is None:
                    return {"ok": False, "error": "no gps"}
                lat, lon = gps["target_lat"], gps["target_lon"]
                gimbal.lock_location(lat, lon, 0.0)
                return {"ok": True, "state": "locked", "track_id": track_id, "lat": lat, "lon": lon}
        return {"ok": False, "error": "no such target"}

    @app.get("/stream")
    async def stream() -> StreamingResponse:
        async def gen():
            while True:
                jpeg = pipeline.latest_jpeg()
                if jpeg is not None:
                    yield (
                        b"--" + BOUNDARY.encode() + b"\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n"
                        + jpeg + b"\r\n"
                    )
                await asyncio.sleep(frame_interval)

        return StreamingResponse(
            gen(),
            media_type=f"multipart/x-mixed-replace; boundary={BOUNDARY}",
        )

    return app

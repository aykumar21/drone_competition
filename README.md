# Drone Competition — Two-Stage Detection + GPS

Jetson Orin pipeline: YOLO car detector → marker detector on car crops → GPS georeferencing from drone telemetry.

## Quick start
 
```bash
# Web dashboard (live camera or uploaded video + optional SRT sidecar)
/usr/bin/python3 scripts/webapp.py --host 0.0.0.0 --port 8000

# CLI live / offline pipeline
/usr/bin/python3 scripts/pipeline_live.py --source testing_dataset --device 0
``` 
 
Open `http://<host>:8000/` for the surveillance dashboard.
 
<img width="1847" height="964" alt="image (5)" src="https://github.com/user-attachments/assets/21924912-ef98-46b4-bef0-d3dbb23052ab" />

## Layout

| Path | Purpose |
|------|---------|
| `scripts/pipeline_live.py` | Two-stage detect + GPS (core) |
| `scripts/webapp.py` | Flask dashboard + MJPEG feed |  
| `scripts/geolocation.py` | Pinhole camera → GPS math |
| `scripts/telemetry.py` | MAVLink / SRT / simulated telemetry |
| `UavTargetLocator-main/` | Reference geolocation repo (vendored) |
 
## Models
 
Place trained weights under `runs/` (gitignored):
 
- `runs/car_yolov11s_1280_v2/weights/best.pt` (+ optional `.engine`)
- `runs/marker_yolov11s_1280/weights/best.pt` (+ optional `.engine`) 
 
Export TensorRT: `python scripts/export_trt.py`

## Notes

- Datasets, videos, SRT files, and run outputs are kept locally (see `.gitignore`). 
- Use system Python on Jetson (`/usr/bin/python3`); the bundled `.venv` may be x86-only.

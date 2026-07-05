# GoPro Calibration

## Why this is mandatory

GoPro lenses have **large barrel distortion**, much more than a typical machine-vision or
phone camera. The vendored `geolocate` module's geolocation math (`locator.py`) assumes a pinhole camera
after undistortion: it back-projects a pixel to a ground-plane ray using the camera intrinsics
and the drone's AGL/heading. If the intrinsics don't capture the GoPro's real distortion, a
target near the edge of the frame — exactly where a wide GoPro FOV puts a lot of usable ground
coverage — gets **mis-projected**, and the geolocation error grows with distance from image
center. This directly threatens the ≤ 50 m accuracy target. Calibration is not optional for
this rig; `config.yaml`'s `intrinsics_json` should always point at a real calibration file for
GoPro. (`hfov_deg` is a coarse pinhole-only fallback for when `intrinsics_json` is empty, and
is discouraged for GoPro precisely because it skips distortion correction entirely.)

## What you need

- A **printed chessboard** calibration target, flat and rigid (mounted on cardboard/foamboard —
  any warp introduces calibration error). Use a standard **9×6 inner-corner** board (i.e. a
  10×7 grid of squares) as the default (`--rows 6 --cols 9` matches `calibrate.py`'s `--rows`
  = inner corners per column, `--cols` = inner corners per row); any other rows×cols works as
  long as you pass the matching numbers.
- Know the **printed square size in millimetres** (e.g. 25 mm) — this sets the absolute scale
  of the calibration and is passed as `--square-mm`.
- The GoPro mounted and configured **exactly as it will fly**: same lens/FOV mode (Linear or
  Wide/SuperView — see caveat below), same capture path (HDMI capture card or Webcam mode, per
  [`hardware.md`](hardware.md)), and the **same output resolution**. A calibration shot in one
  mode/resolution does not transfer to another.

## Procedure

1. Shoot **~20 views** of the chessboard, covering:
   - Different **positions across the frame** (corners, edges, and center — not just the
     middle of the image), and
   - Different **angles/tilts** relative to the camera (not just fronto-parallel), so the
     solver can separate focal length from distortion.
   All shots must be at the **same GoPro mode and resolution** you intend to fly with.

2. Capture frames with the bundled tool, pointed at the same `source` you'd use in
   `config.yaml` (V4L2 capture-card index or a GoPro Webcam-mode URL):

   ```bash
   python calibrate/capture_chessboard.py --source 0            # HDMI capture card, /dev/video0
   # or
   python calibrate/capture_chessboard.py --source rtsp://...   # GoPro Webcam-mode stream
   ```

   A preview window opens; press **SPACE** to save the current frame, **q** to quit. Frames are
   written to `calib_images/frame_000.png`, `frame_001.png`, ... Move the board (or the camera)
   between saves to get the position/angle spread described above.

3. Run the calibration solver over the captured images:

   ```bash
   python calibrate/calibrate.py --images 'calib_images/*.png' \
       --rows 6 --cols 9 --square-mm 25 --out gopro_intrinsics.json
   ```

   This runs `cv2.findChessboardCorners` + sub-pixel corner refinement + `cv2.calibrateCamera`
   over every image where the board was found, and writes
   `gopro_intrinsics.json = {"camera_matrix": [...], "distortion_coeffs": [...],
   "distortion_model": "opencv"}` — the format `geolocate/locator.py` expects for full
   undistortion. It also prints the RMS reprojection error, the number of images actually used,
   and the image size, e.g.:

   ```
   wrote gopro_intrinsics.json: rms=0.412px, used 18 images, size=(1920, 1080)
   ```

## Acceptable RMS

Treat **RMS reprojection error under ~1 px** as a good calibration. If it's noticeably above
that:
- Check board flatness and print quality (blurry/warped squares hurt corner detection).
- Make sure `--rows`/`--cols` match the board's actual inner-corner count (a mismatch causes
  `findChessboardCorners` to silently fail on many images, or fit against the wrong pattern).
- Add more views, especially ones you're missing (corners of the frame, larger tilt angles).
- Re-shoot at the exact mode/resolution you'll fly with if it doesn't already match.

## GoPro Linear vs. Wide/SuperView — read this before skipping calibration

GoPro's **lens/FOV mode matters a lot** here:

- **Linear mode** applies in-camera correction that removes most of the barrel distortion
  before the frame is even output. In Linear mode, the residual distortion is small enough
  that a **coarse pinhole approximation (`hfov_deg` fallback) may be acceptable** if you are in
  a pinch — though a real calibration is still recommended for the best accuracy.
- **Wide or SuperView mode** ships the raw, heavily distorted lens output (that's the point of
  those modes — maximum FOV). In Wide/SuperView, the barrel distortion is severe and **a full
  chessboard calibration with the `opencv` distortion model is mandatory** — do not fly
  Wide/SuperView with only the `hfov_deg` pinhole fallback; edge-of-frame targets will be
  significantly mis-located.

Whichever mode you fly, the calibration **must be redone if the mode changes** — Linear and
Wide/SuperView have different intrinsics and distortion coefficients; a calibration from one
does not apply to the other.

## Wiring it into the config

Point `config.yaml` at the calibration output:

```yaml
intrinsics_json: gopro_intrinsics.json
```

`Detector`/`Pipeline` load this at startup (`intrinsics.load_intrinsics_json`); a missing or
invalid `intrinsics_json` is treated as a startup error unless you've explicitly opted into the
`hfov_deg` fallback (see the Linear-mode note above for when that's acceptable).

"""GoPro intrinsics calibration. Runs cv2.calibrateCamera over chessboard images and
writes a target_gps_locate-format intrinsics JSON (camera_matrix + distortion_coeffs +
distortion_model="opencv"). GoPro barrel distortion is large, so this feeds the full
undistort model in uav_target_locator/geolocate/locator.py.

Usage:
  python calibrate/calibrate.py --images calib_images/*.png --rows 6 --cols 9 \
      --square-mm 25 --out gopro_intrinsics.json
(rows/cols are the number of INNER corners of the chessboard.)
"""

from __future__ import annotations

import argparse
import glob
import json

import cv2
import numpy as np


def to_intrinsics_dict(camera_matrix, dist_coeffs) -> dict:
    return {
        "camera_matrix": np.asarray(camera_matrix).tolist(),
        "distortion_coeffs": np.asarray(dist_coeffs).ravel().tolist(),
        "distortion_model": "opencv",
    }


def calibrate_from_images(image_paths, rows: int, cols: int, square_mm: float) -> dict:
    """Return {camera_matrix, distortion_coeffs, distortion_model, rms, image_size, n_used}."""
    pattern = (cols, rows)  # cv2 uses (points_per_row, points_per_col) = (cols, rows) inner corners
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_mm)

    obj_points, img_points = [], []
    image_size = None
    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        image_size = (gray.shape[1], gray.shape[0])
        found, corners = cv2.findChessboardCorners(gray, pattern, None)
        if not found:
            continue
        corners = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
        )
        obj_points.append(objp)
        img_points.append(corners)

    if not obj_points:
        raise ValueError("no chessboard corners found in any image")

    rms, K, dist, _rvecs, _tvecs = cv2.calibrateCamera(
        obj_points, img_points, image_size, None, None
    )
    out = to_intrinsics_dict(K, dist)
    out["rms"] = float(rms)
    out["image_size"] = list(image_size)
    out["n_used"] = len(obj_points)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrate a GoPro from chessboard images.")
    ap.add_argument("--images", nargs="+", required=True, help="image paths or globs")
    ap.add_argument("--rows", type=int, required=True, help="inner corners per column")
    ap.add_argument("--cols", type=int, required=True, help="inner corners per row")
    ap.add_argument("--square-mm", type=float, required=True)
    ap.add_argument("--out", default="gopro_intrinsics.json")
    args = ap.parse_args()

    paths = []
    for pat in args.images:
        paths.extend(sorted(glob.glob(pat)))
    result = calibrate_from_images(paths, args.rows, args.cols, args.square_mm)
    with open(args.out, "w") as fh:
        json.dump({k: result[k] for k in ("camera_matrix", "distortion_coeffs", "distortion_model")}, fh, indent=2)
    print(f"wrote {args.out}: rms={result['rms']:.3f}px, used {result['n_used']} images, size={result['image_size']}")


if __name__ == "__main__":
    main()

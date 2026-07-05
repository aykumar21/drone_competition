"""Build CameraIntrinsics for GPS estimation.

For a pinhole model, the focal length in pixels follows from the horizontal FOV
and the image width:  fx = (W/2) / tan(HFOV/2). We assume square pixels (fy=fx)
and the principal point at the image centre. This is a coarse but reasonable model
for the Mini 3 Pro when no calibration file is supplied.
"""

from __future__ import annotations

import json
from math import radians, tan

from .geolocate import CameraIntrinsics


def intrinsics_from_fov(width: int, height: int, hfov_deg: float) -> CameraIntrinsics:
    fx = (width / 2.0) / tan(radians(hfov_deg) / 2.0)
    return CameraIntrinsics(
        fx=fx,
        fy=fx,
        cx=width / 2.0,
        cy=height / 2.0,
        distortion_coeffs=(),
        distortion_model="none",
    )


def load_intrinsics_json(path: str) -> CameraIntrinsics:
    with open(path) as fh:
        return CameraIntrinsics.from_mapping(json.load(fh))

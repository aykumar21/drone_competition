"""GPS georeferencing of image pixels for a fixed-tilt drone camera.

Pure-numpy camera geometry: given a pixel (u, v) in a drone frame plus the
vehicle's telemetry (lat/lon, height above ground, roll/pitch/yaw) and the
camera mounting angle, project the pixel's line-of-sight onto the flat ground
plane and convert the resulting local offset into a GPS coordinate.

Frames
------
Body (aerospace / NED-style):  x = forward, y = right, z = down
Camera (OpenCV):               x = right,   y = down,  z = optical (forward)
World (NED):                    x = north,   y = east,  z = down

The camera is rigidly mounted looking DOWN from body-forward by ``mount_pitch``
degrees (45 deg for this competition rig).

Run ``python scripts/geolocation.py`` for a self-test.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan, cos, degrees, hypot, radians, sin, tan

import numpy as np

EARTH_RADIUS_M = 6378137.0  # WGS-84 equatorial radius

# Horizontal FOV presets (degrees) for common GoPro digital-lens modes.
# "Linear" is rectilinear (pinhole valid); the others are approximate.
GOPRO_PRESETS: dict[str, float] = {
    "gopro_linear": 87.0,
    "gopro_wide": 118.2,
    "gopro_narrow": 73.0,
}

DEFAULT_CAMERA = "gopro_linear"
REF_WIDTH = 1920
REF_HEIGHT = 1080


# --------------------------------------------------------------------------- #
# Camera model
# --------------------------------------------------------------------------- #
class CameraModel:
    """Pinhole intrinsics built from a horizontal FOV + resolution.

    Intrinsics are defined at a reference resolution (``ref_width`` x
    ``ref_height``). If a frame of a different size is projected, call
    :meth:`scaled_to` (or pass ``actual_width/height`` to :meth:`intrinsics`)
    so fx, fy, cx, cy scale by actual/reference.
    """

    def __init__(
        self,
        preset: str | None = DEFAULT_CAMERA,
        hfov_deg: float | None = None,
        width: int = REF_WIDTH,
        height: int = REF_HEIGHT,
        fx: float | None = None,
        fy: float | None = None,
        cx: float | None = None,
        cy: float | None = None,
    ) -> None:
        self.width = int(width)
        self.height = int(height)

        if hfov_deg is None:
            if preset is not None and preset in GOPRO_PRESETS:
                hfov_deg = GOPRO_PRESETS[preset]
            elif preset is not None:
                raise ValueError(
                    f"Unknown camera preset {preset!r}; "
                    f"choose from {sorted(GOPRO_PRESETS)} or pass hfov_deg."
                )
            else:
                hfov_deg = GOPRO_PRESETS[DEFAULT_CAMERA]
        self.hfov_deg = float(hfov_deg)
        self.preset = preset

        # Base intrinsics from horizontal FOV (square pixels: fy = fx).
        base_fx = (self.width / 2.0) / tan(radians(self.hfov_deg) / 2.0)
        self.fx = float(fx) if fx is not None else base_fx
        self.fy = float(fy) if fy is not None else self.fx
        self.cx = float(cx) if cx is not None else self.width / 2.0
        self.cy = float(cy) if cy is not None else self.height / 2.0

    @property
    def vfov_deg(self) -> float:
        return degrees(2.0 * atan((self.height / 2.0) / self.fy))

    def intrinsics(
        self, actual_width: int | None = None, actual_height: int | None = None
    ) -> tuple[float, float, float, float]:
        """Return (fx, fy, cx, cy), scaled if the actual frame size differs."""
        if actual_width is None or actual_height is None:
            return self.fx, self.fy, self.cx, self.cy
        sx = actual_width / self.width
        sy = actual_height / self.height
        return self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy

    def scaled_to(self, actual_width: int, actual_height: int) -> "CameraModel":
        """Return a copy whose intrinsics match ``actual_width x actual_height``."""
        fx, fy, cx, cy = self.intrinsics(actual_width, actual_height)
        return CameraModel(
            preset=self.preset,
            hfov_deg=self.hfov_deg,
            width=actual_width,
            height=actual_height,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
        )

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return (
            f"CameraModel(preset={self.preset!r}, hfov={self.hfov_deg:.1f}deg, "
            f"{self.width}x{self.height}, fx={self.fx:.1f}, fy={self.fy:.1f}, "
            f"cx={self.cx:.1f}, cy={self.cy:.1f})"
        )


def build_camera(
    camera: str = DEFAULT_CAMERA,
    hfov_deg: float | None = None,
    width: int = REF_WIDTH,
    height: int = REF_HEIGHT,
) -> CameraModel:
    """Convenience factory: pick a preset, optionally override HFOV."""
    return CameraModel(preset=camera, hfov_deg=hfov_deg, width=width, height=height)


# --------------------------------------------------------------------------- #
# Rotation helpers (right-handed, radians)
# --------------------------------------------------------------------------- #
def Rx(a: float) -> np.ndarray:
    c, s = cos(a), sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def Ry(a: float) -> np.ndarray:
    c, s = cos(a), sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def Rz(a: float) -> np.ndarray:
    c, s = cos(a), sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def R_body_cam(mount_pitch_deg: float) -> np.ndarray:
    """Rotation mapping camera-frame vectors into body frame.

    Columns are the camera axes expressed in body coordinates. The camera
    optical axis is tilted DOWN from body-forward by ``mount_pitch_deg``.

    a = 0   -> optical axis forward, image-down maps to world-down
    a = 90  -> optical axis straight down (true nadir)
    """
    a = radians(mount_pitch_deg)
    x_cam_body = np.array([0.0, 1.0, 0.0])          # camera +x (right)
    y_cam_body = np.array([-sin(a), 0.0, cos(a)])   # camera +y (down)
    z_cam_body = np.array([cos(a), 0.0, sin(a)])    # camera +z (optical)
    return np.column_stack([x_cam_body, y_cam_body, z_cam_body])


def R_ned_body(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Rotation mapping body-frame vectors into the world NED frame.

    Aerospace ZYX (yaw-pitch-roll). ``yaw`` is heading from true north,
    clockwise positive (yaw=0 -> +North, yaw=90deg -> +East).
    """
    return Rz(yaw) @ Ry(pitch) @ Rx(roll)


# --------------------------------------------------------------------------- #
# Projection
# --------------------------------------------------------------------------- #
def pixel_to_local(
    u: float,
    v: float,
    roll: float,
    pitch: float,
    yaw: float,
    height_agl: float,
    camera: CameraModel,
    mount_pitch_deg: float = 45.0,
) -> tuple[float, float, float] | None:
    """Project pixel (u, v) to a local NED ground offset.

    Returns (north_m, east_m, slant_range_m) or None if the ray points at or
    above the horizon. ``roll/pitch/yaw`` are radians; ``height_agl`` metres.
    """
    fx, fy, cx, cy = camera.fx, camera.fy, camera.cx, camera.cy
    ray_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
    d = R_ned_body(roll, pitch, yaw) @ R_body_cam(mount_pitch_deg) @ ray_cam
    if d[2] <= 1e-6:  # at or above the horizon -> no ground intersection
        return None
    t = height_agl / d[2]
    north = t * d[0]
    east = t * d[1]
    slant = t * float(np.linalg.norm(ray_cam))
    return north, east, slant


def local_to_gps(
    lat0: float, lon0: float, north_m: float, east_m: float
) -> tuple[float, float]:
    """Equirectangular flat-earth offset -> (lat, lon) in degrees."""
    dlat = degrees(north_m / EARTH_RADIUS_M)
    dlon = degrees(east_m / (EARTH_RADIUS_M * cos(radians(lat0))))
    return lat0 + dlat, lon0 + dlon


def decimal_to_dms(deg: float, *, is_latitude: bool = True) -> str:
    """Format decimal degrees as DMS, e.g. ``23°56'38.5\" N``."""
    hemi = ("N" if deg >= 0 else "S") if is_latitude else ("E" if deg >= 0 else "W")
    ad = abs(float(deg))
    d = int(ad)
    m_float = (ad - d) * 60.0
    m = int(m_float)
    s = (m_float - m) * 60.0
    return f"{d}\u00b0{m}'{s:.1f}\" {hemi}"


def enrich_gps(gps: dict | None) -> dict | None:
    """Add ``lat_dms`` / ``lon_dms`` string fields to a GPS result dict."""
    if not gps or gps.get("lat") is None or gps.get("lon") is None:
        return gps
    out = dict(gps)
    out["lat_dms"] = decimal_to_dms(gps["lat"], is_latitude=True)
    out["lon_dms"] = decimal_to_dms(gps["lon"], is_latitude=False)
    return out


@dataclass
class _TelemLike:
    """Minimal telemetry shape used by :func:`marker_gps` (duck-typed)."""

    lat: float
    lon: float
    alt_agl: float
    roll: float
    pitch: float
    yaw: float


def marker_gps(
    u: float,
    v: float,
    telem,
    camera: CameraModel,
    mount_pitch_deg: float = 45.0,
    target_height_m: float = 0.0,
) -> dict | None:
    """Estimate the GPS of the ground point seen at pixel (u, v).

    ``telem`` needs attributes lat, lon, alt_agl, roll, pitch, yaw (yaw in rad,
    from true north). ``target_height_m`` lifts the ground plane (e.g. a car
    roof) so effective height = alt_agl - target_height_m (clamped to > 0.5 m).

    Returns {lat, lon, ground_range_m, slant_range_m} or None.
    """
    eff_height = max(0.5, float(telem.alt_agl) - float(target_height_m))
    local = pixel_to_local(
        u, v, telem.roll, telem.pitch, telem.yaw, eff_height, camera, mount_pitch_deg
    )
    if local is None:
        return None
    north, east, slant = local
    lat, lon = local_to_gps(telem.lat, telem.lon, north, east)
    return enrich_gps({
        "lat": lat,
        "lon": lon,
        "ground_range_m": hypot(north, east),
        "slant_range_m": slant,
    })


# --------------------------------------------------------------------------- #
# Self-test
# --------------------------------------------------------------------------- #
def _self_test() -> None:
    print("=== geolocation self-test ===")
    cam = build_camera("gopro_linear", width=REF_WIDTH, height=REF_HEIGHT)
    print(cam, f"(VFOV {cam.vfov_deg:.1f} deg)")

    lat0, lon0, alt = 25.0330, 121.5654, 40.0
    telem = _TelemLike(lat=lat0, lon=lon0, alt_agl=alt, roll=0.0, pitch=0.0, yaw=0.0)
    cu, cv = cam.cx, cam.cy

    # --- Case 1: true nadir (mount = 90), level attitude, centre pixel ---
    local = pixel_to_local(cu, cv, 0, 0, 0, alt, cam, mount_pitch_deg=90.0)
    assert local is not None
    n, e, _ = local
    print(f"[nadir/mount=90] north={n:+.2f} east={e:+.2f} (expect ~0, ~0)")
    assert abs(n) < 1e-6 and abs(e) < 1e-6, "nadir centre should land directly below"

    # --- Case 2: mount = 45, level attitude, centre pixel ---
    res = marker_gps(cu, cv, telem, cam, mount_pitch_deg=45.0)
    assert res is not None
    gr = res["ground_range_m"]
    print(f"[mount=45 centre] ground_range={gr:.2f} m (expect ~alt={alt:.1f})")
    assert abs(gr - alt) < 0.5, "at 45 deg + level, centre range should equal height"

    # centre pixel with yaw=0 should project due NORTH (forward tilt)
    loc45 = pixel_to_local(cu, cv, 0, 0, 0, alt, cam, mount_pitch_deg=45.0)
    n45, e45, _ = loc45
    print(f"[mount=45 yaw=0] north={n45:+.2f} east={e45:+.2f} (expect +north, ~0 east)")
    assert n45 > 0 and abs(e45) < 0.5, "yaw=0 forward tilt should look north"

    # --- Case 3: yaw = 90 deg should rotate the forward look to the EAST ---
    loc_e = pixel_to_local(cu, cv, 0, 0, radians(90), alt, cam, mount_pitch_deg=45.0)
    ne, ee, _ = loc_e
    print(f"[mount=45 yaw=90] north={ne:+.2f} east={ee:+.2f} (expect ~0 north, +east)")
    assert ee > 0 and abs(ne) < 0.5, "yaw=90 should rotate N->E (clockwise)"

    # --- Case 4: GPS sanity, offsets in the right hemisphere ---
    g = marker_gps(cu, cv, telem, cam, mount_pitch_deg=45.0)
    print(f"[gps] lat={g['lat']:.6f} lon={g['lon']:.6f} "
          f"(drone {lat0:.6f},{lon0:.6f})")
    assert g["lat"] > lat0, "forward/north projection should increase latitude"
    assert abs(g["lat"] - lat0) < 0.01 and abs(g["lon"] - lon0) < 0.01

    # A pixel to the right of centre should push the point eastward (yaw=0).
    right = pixel_to_local(cu + 400, cv, 0, 0, 0, alt, cam, mount_pitch_deg=45.0)
    print(f"[right pixel] east={right[1]:+.2f} (expect +east)")
    assert right[1] > 0, "pixels right of centre should map east at yaw=0"

    print("All geolocation self-tests passed.\n")


if __name__ == "__main__":
    _self_test()

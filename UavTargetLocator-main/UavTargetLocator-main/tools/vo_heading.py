"""Offline heading recovery: visual odometry + GPS track alignment.

DJI SRT telemetry has no heading. For a nadir video the heading is still observable:

- Frame-to-frame image registration gives the content's in-plane rotation (yaw rate)
  and translation (drone motion direction in the image/body frame).
- The SRT GPS track gives the same motion's compass bearing in the world frame.
- While the drone translates, ``heading = world bearing - body-frame motion angle``
  anchors the absolute value; between anchors the integrated image rotation carries it
  (including through hovers).

Conventions (matching the vendored geolocate geometry at nadir, image up = nose):
a ground feature at world offset (E, N) from the drone appears at image position
``u ∝ E·cosH − N·sinH``, ``v ∝ −(E·sinH + N·cosH)`` — so when the heading increases by
dH the image content rotates by −dH, and content translation (du, dv) maps to drone
body motion ``(right, forward) = (−du, +dv)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, degrees, hypot, radians, sin
from typing import Sequence

import numpy as np

_M_PER_DEG_LAT = 111_320.0


@dataclass(frozen=True)
class PairMotion:
    """Image content motion from processed frame i-1 to i (downscaled pixels)."""

    index: int              # video frame index of the LATER frame
    dtheta_deg: float       # content rotation (image convention, +ccw in u/v axes)
    du_px: float            # content translation along image x (right)
    dv_px: float            # content translation along image y (down)
    n_inliers: int


def estimate_pair_motion(prev_gray: np.ndarray, gray: np.ndarray, index: int,
                         max_corners: int = 400) -> PairMotion | None:
    """KLT-track corners between two grayscale frames and fit a similarity transform."""
    import cv2

    p0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=max_corners, qualityLevel=0.01,
                                 minDistance=12)
    if p0 is None or len(p0) < 24:
        return None
    p1, st, _err = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None,
                                            winSize=(21, 21), maxLevel=3)
    if p1 is None:
        return None
    good = st.reshape(-1) == 1
    if good.sum() < 24:
        return None
    matrix, inliers = cv2.estimateAffinePartial2D(p0[good], p1[good],
                                                  method=cv2.RANSAC,
                                                  ransacReprojThreshold=2.0)
    if matrix is None or inliers is None or inliers.sum() < 24:
        return None
    dtheta = degrees(atan2(matrix[1, 0], matrix[0, 0]))
    # Translation measured at the image centre (the nadir point) so it is independent
    # of where the fitted rotation pivots — the raw matrix translation is origin-referenced.
    h, w = prev_gray.shape[:2]
    centre = np.array([w / 2.0, h / 2.0])
    moved = matrix[:, :2] @ centre + matrix[:, 2]
    du, dv = moved - centre
    return PairMotion(index=index, dtheta_deg=dtheta,
                      du_px=float(du), dv_px=float(dv),
                      n_inliers=int(inliers.sum()))


def _bearing_deg(dn_m: float, de_m: float) -> float:
    return degrees(atan2(de_m, dn_m)) % 360.0


def solve_headings(
    pairs: Sequence[PairMotion],
    latlon_by_index: dict[int, tuple[float, float]],
    *,
    fps: float,
    window_s: float = 1.0,
    min_speed_mps: float = 1.0,
) -> tuple[dict[int, float], dict]:
    """Fuse per-pair image motion with the GPS track into per-frame headings.

    Returns ({frame_index: heading_deg}, stats). Relative yaw comes from integrating
    -dtheta (see module docstring); the absolute offset (plus a linear drift term) is
    fit on anchor samples taken wherever the drone moves faster than min_speed_mps.
    """
    if not pairs:
        return {}, {"anchors": 0}

    indices = [p.index for p in pairs]
    rel = {}
    acc = 0.0
    for p in pairs:
        acc += -p.dtheta_deg
        rel[p.index] = acc

    # Anchor wherever the GPS track moves: compare the windowed image-motion direction
    # (body frame) with the windowed GPS bearing (world frame).
    half = max(1, int(round(window_s * fps / max(1, indices[1] - indices[0]))))
    anchors: list[tuple[float, float, float]] = []      # (t_s, offset_deg, speed)
    for k in range(len(pairs)):
        lo, hi = max(0, k - half), min(len(pairs) - 1, k + half)
        if lo == hi:
            continue
        i0, i1 = pairs[lo].index, pairs[hi].index
        if i0 not in latlon_by_index or i1 not in latlon_by_index:
            continue
        (lat0, lon0), (lat1, lon1) = latlon_by_index[i0], latlon_by_index[i1]
        dn = (lat1 - lat0) * _M_PER_DEG_LAT
        de = (lon1 - lon0) * _M_PER_DEG_LAT * cos(radians(lat0))
        dt = (i1 - i0) / fps
        speed = hypot(dn, de) / dt if dt > 0 else 0.0
        if speed < min_speed_mps:
            continue
        du = sum(p.du_px for p in pairs[lo + 1:hi + 1])
        dv = sum(p.dv_px for p in pairs[lo + 1:hi + 1])
        if hypot(du, dv) < 2.0:
            continue                                   # no reliable image motion
        phi_world = _bearing_deg(dn, de)
        phi_body = degrees(atan2(-du, dv))             # body (right, fwd) = (-du, +dv)
        offset = (phi_world - phi_body - rel[pairs[k].index]) % 360.0
        anchors.append((pairs[k].index / fps, offset, speed))

    if not anchors:
        return {}, {"anchors": 0}

    # The offset (heading minus integrated yaw) should be constant, but KLT gaps and
    # slow drift make it wander over minutes. Treat it as slowly varying instead of
    # fitting one global line: sequentially unwrap the anchor offsets (±360 jumps are
    # wrap artifacts), smooth with a moving median, and interpolate per frame.
    anchors.sort()
    ts = np.array([t for t, _, _ in anchors])
    raw = [o for _, o, _ in anchors]
    unwrapped = [raw[0]]
    for o in raw[1:]:
        unwrapped.append(o + 360.0 * round((unwrapped[-1] - o) / 360.0))
    unwrapped = np.array(unwrapped)

    smooth_s = 5.0
    smoothed = np.array([
        float(np.median(unwrapped[(ts >= t - smooth_s) & (ts <= t + smooth_s)]))
        for t in ts
    ])
    frame_ts = np.array([p.index / fps for p in pairs])
    offsets = np.interp(frame_ts, ts, smoothed)

    headings = {p.index: (offsets[i] + rel[p.index]) % 360.0
                for i, p in enumerate(pairs)}
    residuals = unwrapped - smoothed
    stats = {"anchors": len(anchors), "pairs": len(pairs),
             "offset_span_deg": round(float(smoothed.max() - smoothed.min()), 1),
             "residual_std_deg": round(float(np.std(residuals)), 1)}
    return headings, stats


def collect_pairs(video_path: str, *, stride: int,
                  scale_width: int = 960) -> tuple[list[PairMotion], float]:
    """Decode the video once (downscaled, grayscale) and measure all pair motions."""
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or scale_width
    scale = scale_width / width

    pairs: list[PairMotion] = []
    prev_gray = None
    idx = -1
    while True:
        if not cap.grab():
            break
        idx += 1
        if idx % stride:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (scale_width, int(gray.shape[0] * scale)))
        if prev_gray is not None:
            pm = estimate_pair_motion(prev_gray, gray, idx)
            if pm is not None:
                pairs.append(pm)
        prev_gray = gray
    cap.release()
    return pairs, fps


def vo_pass(video_path: str, latlon_by_index: dict[int, tuple[float, float]],
            *, stride: int, fps_hint: float | None = None,
            scale_width: int = 960) -> tuple[dict[int, float], dict]:
    """Decode the video once and recover per-frame headings."""
    pairs, fps = collect_pairs(video_path, stride=stride, scale_width=scale_width)
    return solve_headings(pairs, latlon_by_index, fps=fps_hint or fps)

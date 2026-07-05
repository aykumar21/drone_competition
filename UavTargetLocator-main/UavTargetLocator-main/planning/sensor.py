"""Sensor-geometry constants for planning: footprint, GSD, altitude band.

Single responsibility: the camera-side numbers of
docs/report/path-planning-*.tex section 2 (Proposition "detection altitude
ceiling"). Nominal GoPro Linear HFOV; the calibrated intrinsics govern the
onboard pipeline, these only size the search lanes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

MARKER_SIZE_M = 0.8  # rulebook: 80x80 cm red-X sign
CAR_LENGTH_M = 4.6

ALT_FLOOR_M = 61.0  # rulebook: 200 ft AGL
ALT_CEIL_M = 121.9  # rulebook: 400 ft AGL


@dataclass(frozen=True)
class CameraModel:
    hfov_deg: float = 87.0  # GoPro Linear 16:9 nominal
    capture_width_px: int = 1920
    capture_height_px: int = 1080
    detector_input_px: int = 1280

    @property
    def _tan_half_hfov(self) -> float:
        return math.tan(math.radians(self.hfov_deg) / 2.0)

    def footprint_width_m(self, alt_m: float) -> float:
        return 2.0 * alt_m * self._tan_half_hfov

    def footprint_length_m(self, alt_m: float) -> float:
        tan_half_vfov = self._tan_half_hfov * self.capture_height_px / self.capture_width_px
        return 2.0 * alt_m * tan_half_vfov

    def gsd_m_per_px(self, alt_m: float) -> float:
        return self.footprint_width_m(alt_m) / self.capture_width_px

    def object_px(self, alt_m: float, object_size_m: float) -> float:
        """Pixel span of a ground object in the detector input, at nadir."""
        return object_size_m * self.detector_input_px / self.footprint_width_m(alt_m)

    def alt_ceiling_m(self, object_size_m: float, min_px: float) -> float:
        """Max altitude keeping an object >= min_px in the detector input."""
        return object_size_m * self.detector_input_px / (2.0 * min_px * self._tan_half_hfov)

    def effective_swath_m(self, alt_m: float, usable_frac: float = 0.7) -> float:
        """Lane spacing: central usable fraction of the footprint (edge
        distortion + the marker-in-car containment rule)."""
        return usable_frac * self.footprint_width_m(alt_m)

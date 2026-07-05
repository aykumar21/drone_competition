"""Stateful target tracker. Single responsibility: turn per-frame ConfirmedTarget
candidates into persistent Tracks so a target must appear in N consecutive frames
before it is trusted (rejects single-frame false positives), and expose stable
track ids across frames. Deterministic: no clock, no I/O."""

from __future__ import annotations

from dataclasses import dataclass

from .confirm import ConfirmedTarget
from .detector import Detection


@dataclass
class Track:
    track_id: int
    car: Detection
    marker: Detection
    containment: float
    hits: int = 1
    misses: int = 0
    confirmed: bool = False


def _iou(a: Detection, b: Detection) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
    area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class TargetTracker:
    def __init__(self, *, n_frames: int = 3, max_misses: int = 5, match_iou: float = 0.3):
        self._n_frames = n_frames
        self._max_misses = max_misses
        self._match_iou = match_iou
        self._tracks: list[Track] = []
        self._next_id = 1

    def update(self, candidates: list[ConfirmedTarget]) -> list[Track]:
        used = [False] * len(candidates)

        # Match existing tracks to this frame's candidates by car-box IoU.
        for tr in self._tracks:
            best_i, best_iou = -1, self._match_iou
            for i, cand in enumerate(candidates):
                if used[i]:
                    continue
                v = _iou(tr.car, cand.car)
                if v >= best_iou:
                    best_iou, best_i = v, i
            if best_i >= 0:
                cand = candidates[best_i]
                used[best_i] = True
                tr.car, tr.marker, tr.containment = cand.car, cand.marker, cand.containment
                # hits is the CURRENT consecutive-match streak (reset after any gap),
                # so confirmation requires N truly consecutive frames.
                tr.hits = tr.hits + 1 if tr.misses == 0 else 1
                tr.misses = 0
            else:
                tr.misses += 1

        # Unmatched candidates spawn new tracks.
        for i, cand in enumerate(candidates):
            if not used[i]:
                self._tracks.append(Track(self._next_id, cand.car, cand.marker, cand.containment))
                self._next_id += 1

        # Age out stale tracks, then refresh confirmation flags.
        self._tracks = [t for t in self._tracks if t.misses <= self._max_misses]
        for t in self._tracks:
            # Sticky confirmation: once a track strings together N consecutive hits it
            # stays confirmed (and keeps being reported) through short detection gaps,
            # until it ages out at misses > max_misses. Keeps the MAVLink lock stable
            # instead of flapping ACTIVE<->IDLE on detector jitter. Aged-out tracks were
            # already removed above, so all remaining confirmed tracks are within max_misses.
            if t.hits >= self._n_frames:
                t.confirmed = True

        return [t for t in self._tracks if t.confirmed]


def pick_best(tracks: list[Track], frame_w: int, frame_h: int) -> Track | None:
    """Best single target: highest car confidence, tie-broken by proximity of the
    car-box centre to the image centre."""
    if not tracks:
        return None
    cx, cy = frame_w / 2.0, frame_h / 2.0

    def key(t: Track) -> tuple[float, float]:
        bx = (t.car.x1 + t.car.x2) / 2.0
        by = (t.car.y1 + t.car.y2) / 2.0
        return (-t.car.conf, (bx - cx) ** 2 + (by - cy) ** 2)

    return min(tracks, key=key)

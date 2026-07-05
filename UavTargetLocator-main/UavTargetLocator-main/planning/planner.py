"""PRIORITY-SWEEP planner (Algorithm 1 of docs/report/path-planning-*.tex).

Single responsibility: turn coverage lanes + a prior density into (a) a
priority-ordered, RTH-guarded sweep route and (b) a deterministic flight
simulation against hypothesised target positions (for the mission GIF and
for time-budget sanity checks). No clock, no I/O.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from .coverage import Lane, Point


@dataclass(frozen=True)
class PlanConfig:
    speed_ms: float = 10.0        # cruise ground speed
    alt_m: float = 61.0           # 200 ft regulatory floor = detection sweet spot
    swath_m: float = 81.0         # effective swath = lane spacing
    t_service_s: float = 5.0      # hover for the median geolocation fix
    margin_s: float = 30.0        # RTH guard margin (Delta)
    budget_s: float = 600.0       # preliminary flight-display window


@dataclass
class Cell:
    lane: Lane
    prior: float                  # normalised P(target in this lane)

    def sweep_time_s(self, v: float) -> float:
        return self.lane.length / v


@dataclass(frozen=True)
class SimEvent:
    t: float
    kind: str                     # takeoff | enter_lane | detect | lock | rth | home
    pos: Point
    note: str = ""


@dataclass
class SimResult:
    samples: list[tuple[float, float, float, str]]  # (t, x, y, phase)
    events: list[SimEvent]
    found: Point | None
    mission_time_s: float
    planned_path: list[Point]
    covered: list[tuple[Point, Point]] = field(default_factory=list)


def _dist(a: Point, b: Point) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _project_on_segment(p: Point, a: Point, b: Point) -> tuple[float, float]:
    """Return (along-track s in [0, len], lateral distance) of p vs segment."""
    ax, ay = a
    vx, vy = b[0] - ax, b[1] - ay
    seg_len = math.hypot(vx, vy)
    if seg_len == 0.0:
        return 0.0, _dist(p, a)
    s = ((p[0] - ax) * vx + (p[1] - ay) * vy) / seg_len
    s = max(0.0, min(seg_len, s))
    foot = (ax + vx * s / seg_len, ay + vy * s / seg_len)
    return s, _dist(p, foot)


class PrioritySweepPlanner:
    """Greedy p/(tau+t) lane ordering with the L0 return guard."""

    def __init__(
        self,
        lanes: list[Lane],
        prior_density: Callable[[float, float], float],
        home: Point,
        cfg: PlanConfig,
    ) -> None:
        self.home = home
        self.cfg = cfg
        self.cells = [
            Cell(lane, self._integrate_prior(lane, prior_density)) for lane in lanes
        ]
        total = sum(c.prior for c in self.cells)
        if total > 0.0:
            for c in self.cells:
                c.prior /= total

    @staticmethod
    def _integrate_prior(
        lane: Lane, density: Callable[[float, float], float], step_m: float = 10.0
    ) -> float:
        n = max(2, int(lane.length / step_m))
        acc = 0.0
        for i in range(n + 1):
            t = i / n
            x = lane.a[0] + t * (lane.b[0] - lane.a[0])
            y = lane.a[1] + t * (lane.b[1] - lane.a[1])
            acc += density(x, y)
        return acc * lane.length / (n + 1)

    # -- planning ----------------------------------------------------------

    def order(self, start: Point) -> list[tuple[Cell, Point, Point]]:
        """Greedy visit order under the return guard.

        Returns (cell, entry, exit) triples; the route may cover only a
        prefix of all lanes when the budget cannot fit a full sweep — that
        is the guard working, not a bug.
        """
        v = self.cfg.speed_ms
        remaining = list(self.cells)
        route: list[tuple[Cell, Point, Point]] = []
        pos, t_now = start, 0.0
        while remaining:
            best: tuple[float, Cell, Point, Point] | None = None
            for c in remaining:
                for entry, exit_ in ((c.lane.a, c.lane.b), (c.lane.b, c.lane.a)):
                    tau = _dist(pos, entry) / v
                    idx = c.prior / (tau + c.sweep_time_s(v))
                    if best is None or idx > best[0]:
                        candidate = (idx, c, entry, exit_)
                        # L0 return guard: reachable, sweepable, and home
                        # again with margin inside the budget.
                        t_end = t_now + tau + c.sweep_time_s(v)
                        if t_end + _dist(exit_, self.home) / v + self.cfg.margin_s <= self.cfg.budget_s:
                            best = candidate
            if best is None:
                break
            _, c, entry, exit_ = best
            t_now += _dist(pos, entry) / v + c.sweep_time_s(v)
            route.append((c, entry, exit_))
            pos = exit_
            remaining.remove(c)
        return route

    def planned_path(self, start: Point | None = None) -> list[Point]:
        start = start or self.home
        pts: list[Point] = [start]
        for _, entry, exit_ in self.order(start):
            pts.extend((entry, exit_))
        pts.append(self.home)
        return pts

    # -- simulation --------------------------------------------------------

    def simulate(
        self, targets: list[Point], sample_dt_s: float = 1.0
    ) -> SimResult:
        """Fly the plan; first confirmed target => lock, report, straight home.

        Detection model: a target is seen when the aircraft passes abeam of
        it inside the effective swath (lateral distance <= swath/2 from the
        lane line). Matches the preliminary round: one target ends the hunt.
        """
        v = self.cfg.speed_ms
        half_swath = self.cfg.swath_m / 2.0
        route = self.order(self.home)

        samples: list[tuple[float, float, float, str]] = []
        events: list[SimEvent] = [SimEvent(0.0, "takeoff", self.home)]
        covered: list[tuple[Point, Point]] = []
        t, pos = 0.0, self.home
        found: Point | None = None

        def fly(dst: Point, phase: str) -> None:
            nonlocal t, pos
            d = _dist(pos, dst)
            n = max(1, int(d / (v * sample_dt_s)))
            for i in range(1, n + 1):
                f = i / n
                samples.append(
                    (
                        t + d * f / v,
                        pos[0] + (dst[0] - pos[0]) * f,
                        pos[1] + (dst[1] - pos[1]) * f,
                        phase,
                    )
                )
            t += d / v
            pos = dst

        for k, (cell, entry, exit_) in enumerate(route):
            fly(entry, "transit")
            events.append(SimEvent(t, "enter_lane", entry, f"lane {k + 1}"))
            # Earliest in-swath target along this lane, in travel direction.
            hits: list[tuple[float, Point]] = []
            for tgt in targets:
                s, lateral = _project_on_segment(tgt, entry, exit_)
                if lateral <= half_swath:
                    hits.append((s, tgt))
            if hits:
                s_hit, tgt = min(hits)
                seg_len = _dist(entry, exit_)
                abeam = (
                    entry[0] + (exit_[0] - entry[0]) * s_hit / seg_len,
                    entry[1] + (exit_[1] - entry[1]) * s_hit / seg_len,
                )
                fly(abeam, "sweep")
                covered.append((entry, abeam))
                found = tgt
                events.append(SimEvent(t, "detect", abeam, "marker-on-car"))
                for i in range(int(self.cfg.t_service_s / sample_dt_s) + 1):
                    samples.append((t + i * sample_dt_s, abeam[0], abeam[1], "lock"))
                t += self.cfg.t_service_s
                events.append(SimEvent(t, "lock", abeam, "median fix reported"))
                break
            fly(exit_, "sweep")
            covered.append((entry, exit_))

        fly(self.home, "rth")
        events.append(SimEvent(t, "home", self.home))
        return SimResult(
            samples=samples,
            events=events,
            found=found,
            mission_time_s=t,
            planned_path=self.planned_path(),
            covered=covered,
        )

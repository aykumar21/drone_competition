"""planning.planner: priority ordering, the return guard and the simulation."""

import math

from planning.coverage import Lane
from planning.planner import PlanConfig, PrioritySweepPlanner
from planning.waypoints import export_qgc_wpl

HOME = (0.0, 0.0)


def _parallel_lanes(n=4, length=800.0, spacing=81.0, x0=-400.0, y0=200.0):
    return [
        Lane((x0 - length / 2.0, y0 + i * spacing), (x0 + length / 2.0, y0 + i * spacing))
        for i in range(n)
    ]


def test_high_prior_lane_goes_first():
    lanes = _parallel_lanes()
    hot_y = lanes[2].a[1]

    def density(x, y):
        return 10.0 if abs(y - hot_y) < 1.0 else 1.0

    planner = PrioritySweepPlanner(lanes, density, HOME, PlanConfig())
    route = planner.order(HOME)
    assert route, "route must not be empty"
    first_cell = route[0][0]
    assert abs(first_cell.lane.a[1] - hot_y) < 1.0


def test_return_guard_always_home_within_budget():
    cfg = PlanConfig(budget_s=300.0)  # too small for a full sweep
    lanes = _parallel_lanes(n=8)
    planner = PrioritySweepPlanner(lanes, lambda x, y: 1.0, HOME, cfg)
    sim = planner.simulate(targets=[])
    # Invariant of the guard proposition: home strictly before the budget.
    assert sim.mission_time_s <= cfg.budget_s
    assert sim.found is None
    # The guard must have trimmed the sweep, not emptied it.
    assert 0 < len(sim.covered) < len(lanes)


def test_simulation_locks_target_and_returns_early():
    lanes = _parallel_lanes()
    target = (lanes[1].a[0] + 200.0, lanes[1].a[1] + 10.0)  # inside swath of lane 2
    planner = PrioritySweepPlanner(lanes, lambda x, y: 1.0, HOME, PlanConfig())
    sim = planner.simulate([target])
    assert sim.found == target
    kinds = [e.kind for e in sim.events]
    assert kinds[:2] == ["takeoff", "enter_lane"]
    assert "detect" in kinds and "lock" in kinds and kinds[-1] == "home"
    full_sweep_time = sum(l.length for l in lanes) / planner.cfg.speed_ms
    assert sim.mission_time_s < full_sweep_time  # early return, not full sweep


def test_sim_samples_are_time_monotonic():
    lanes = _parallel_lanes(n=3)
    planner = PrioritySweepPlanner(lanes, lambda x, y: 1.0, HOME, PlanConfig())
    sim = planner.simulate([])
    ts = [s[0] for s in sim.samples]
    assert all(b >= a for a, b in zip(ts, ts[1:]))
    assert math.isclose(ts[-1], sim.mission_time_s, rel_tol=1e-6)


def test_waypoint_export_format(tmp_path):
    out = tmp_path / "m.waypoints"
    export_qgc_wpl(
        [(23.4507, 120.2861), (23.4517, 120.2790)],
        home_wgs84=(23.450831, 120.285909),
        alt_m=61.0,
        speed_ms=10.0,
        out_path=out,
    )
    lines = out.read_text().splitlines()
    assert lines[0] == "QGC WPL 110"
    # home + takeoff + speed + 2 waypoints + RTL
    assert len(lines) == 1 + 6
    home = lines[1].split("\t")
    assert home[1] == "1" and home[3] == "16"
    assert lines[-1].split("\t")[3] == "20"  # RTL
    for row in lines[1:]:
        assert len(row.split("\t")) == 12

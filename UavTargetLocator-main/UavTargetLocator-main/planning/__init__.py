"""Ground-side mission planning toolkit (dev box / GCS laptop, NOT the Orin).

Turns the rulebook venue coordinates into a priority-aware search plan:
geodesy (WGS84 <-> TWD97 <-> local metres), sensor-geometry constants,
boustrophedon coverage lanes, the PRIORITY-SWEEP planner from
docs/report/path-planning-zh.pdf, a QGC WPL 110 waypoint export for
Mission Planner, and a satellite-basemap GIF renderer.

Like the top-level calibrate/ package this is importable in tests via the
"." entry in [tool.pytest.ini_options] pythonpath and is never installed
on the aircraft; the onboard uav_target_locator runtime is untouched.
"""

# Configurable Gimbal Scan Yaw/Roll — Design

**Date:** 2026-07-04
**Project:** `uav-target-locator`
**Status:** Approved design, pending spec review

## Goal

Expose the gimbal scan **yaw** and **roll** as config parameters alongside the existing
`gimbal.scan_pitch_deg`, preserving the project's single-source-of-truth invariant: the same
configured orientation is fed to **both** the MAVLink gimbal command and the geolocation
geometry (`GimbalController.commanded_orientation()` → `locate()`), so command and geometry can
never disagree.

Today `commanded_orientation()` hard-codes `yaw_deg=0.0, roll_deg=0.0` (`gimbal.py:69`) even
though the vendored geolocation core fully supports 3-axis `GimbalOrientation` ray casting.

Non-goals: closed-loop feedback (the Tarot reports no angles); per-axis runtime control
endpoints; changing the vendored `geolocate/` package (no changes needed — it already supports
yaw/roll).

## Key Decisions (settled during brainstorming)

1. **Symmetric wiring + fail-fast** (user-selected): yaw and roll get the same treatment as
   pitch — configured once, sent in the scan command, returned by `commanded_orientation()`.
2. **Protocol reality**: `DO_GIMBAL_MANAGER_PITCHYAW` has pitch+yaw fields but **no roll field**;
   legacy `DO_MOUNT_CONTROL` has pitch, roll, and yaw. Therefore
   `protocol: manager` + `scan_roll_deg != 0` → **`ValueError` at construction** (fail fast at
   `app.build()`), same style as the existing unknown-protocol check. The error message points to
   `protocol: mount` or `scan_roll_deg: 0`.
3. **Yaw frame**: the manager command is sent with flags 0 (follow mode), so its yaw is relative
   to the vehicle nose — exactly `GimbalOrientation.yaw_deg`'s convention ("relative to the drone
   nose; positive right"). No conversion needed.
4. **Defaults 0.0** — behaviour is bit-identical to today unless a user opts in.
5. **Open-loop caveat stands**: on the current rig only the Tarot's tilt input is wired to a
   servo output, so commanded yaw/roll may not physically move the camera. Same trust model as
   pitch (commanded = assumed); documented in `docs/gimbal.md`.

## Changes

### Config (`config.example.yaml` + `config.py`)

```yaml
gimbal:
  scan_pitch_deg: -90.0
  scan_yaw_deg: 0.0    # relative to drone nose, positive right; fed to BOTH command and geometry
  scan_roll_deg: 0.0   # only commandable with protocol: mount; manager + non-zero -> startup error
```

New `Settings` fields: `gimbal_scan_yaw_deg: float`, `gimbal_scan_roll_deg: float` (defaults 0.0).

### `gimbal.py`

- `pitchyaw_kwargs(pitch_deg, yaw_deg=0.0)` — signature already has yaw; `point_scan()` starts
  passing it (param2).
- `mount_control_kwargs(pitch_deg, roll_deg=0.0, yaw_deg=0.0)` — fill param2 (roll) and
  param3 (yaw), currently hard-coded 0.0.
- `GimbalController.__init__(..., scan_yaw_deg=0.0, scan_roll_deg=0.0)`; raises `ValueError`
  when `protocol == "manager" and scan_roll_deg != 0.0`.
- `commanded_orientation()` returns
  `GimbalOrientation(pitch_deg=..., yaw_deg=self._scan_yaw_deg, roll_deg=self._scan_roll_deg)` —
  the geometry side picks the values up with no pipeline/locate changes.
- `point_scan()` passes yaw (manager) or roll+yaw (mount).

### `app.py`

Pass `scan_yaw_deg=s.gimbal_scan_yaw_deg, scan_roll_deg=s.gimbal_scan_roll_deg` to
`GimbalController`; include the three axes in the startup log line.

### Docs

`config.example.yaml` comments (above) and a short note in `docs/gimbal.md` (yaw/roll config,
manager-roll restriction, tilt-only wiring caveat).

## Error Handling

The only new failure mode is the manager+roll `ValueError`, raised during `app.build()` before
any thread starts. All other paths degrade exactly as today (defaults 0.0).

## Testing (TDD — tests first)

- `test_config.py`: new keys load from YAML; defaults are 0.0 when absent.
- `test_gimbal.py`:
  - `mount_control_kwargs` places roll in param2 and yaw in param3.
  - `point_scan()` under `manager` sends configured yaw; under `mount` sends configured roll+yaw
    (fake link records the command params).
  - `GimbalController(protocol="manager", scan_roll_deg=5.0)` raises `ValueError`.
  - `commanded_orientation()` returns the configured yaw/roll (not 0).
- Geometry side needs no new tests — `test_locate_gimbal.py` already covers 3-axis
  `GimbalOrientation` handling in the vendored core.

## Rollout

1. Tests (config + gimbal) — red.
2. `config.py` + `gimbal.py` + `app.py` — green.
3. `config.example.yaml` + `docs/gimbal.md`.
4. Full test suite.

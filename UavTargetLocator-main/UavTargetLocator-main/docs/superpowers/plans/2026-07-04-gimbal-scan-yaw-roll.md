# Configurable Gimbal Scan Yaw/Roll Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Expose gimbal scan yaw and roll as config parameters (like `scan_pitch_deg`), feeding the same values to both the MAVLink scan command and the geolocation geometry.

**Architecture:** Thread two new floats from `config.yaml` → `Settings` → `GimbalController` → (a) the `point_scan()` MAVLink command and (b) `commanded_orientation()`, which the pipeline already passes to `locate()`. The vendored geolocation core needs no changes — it already supports 3-axis `GimbalOrientation`. Fail fast at construction when `protocol: manager` is combined with non-zero roll (that command has no roll field).

**Tech Stack:** Python 3, pymavlink (`common` dialect), pytest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-07-04-gimbal-scan-yaw-roll-design.md`

## Global Constraints

- Test command: `PY=/mnt/8tb_hdd2/johnson/uav-yolo-detection/.venv/bin/python` then `$PY -m pytest tests/ -q` (no local venv; fully offline).
- Defaults for both new keys are `0.0` — behaviour must be bit-identical to today when unset.
- `GimbalOrientation.yaw_deg` is relative to the drone nose, positive right; manager command is sent with flags 0 (follow mode), same frame — no conversion anywhere.
- Commit style: conventional commits (`feat(gimbal): ...`); end commit messages with `Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>`.

---

### Task 1: Config settings `gimbal_scan_yaw_deg` / `gimbal_scan_roll_deg`

**Files:**
- Modify: `src/uav_target_locator/config.py` (Settings dataclass ~line 44; loader ~line 111)
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: existing `_get(data, path, default)` loader helper and `_write(tmp_path, text)` test helper.
- Produces: `Settings.gimbal_scan_yaw_deg: float` and `Settings.gimbal_scan_roll_deg: float`, loaded from `gimbal.scan_yaw_deg` / `gimbal.scan_roll_deg`, both defaulting to `0.0`. Task 3 relies on these exact names.

- [ ] **Step 1: Write the failing tests** — append to `tests/test_config.py`:

```python
def test_gimbal_scan_yaw_roll_defaults(tmp_path):
    s = load_settings(_write(tmp_path, YAML))
    assert s.gimbal_scan_yaw_deg == 0.0
    assert s.gimbal_scan_roll_deg == 0.0


def test_gimbal_scan_yaw_roll_from_yaml(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("gimbal:\n  scan_yaw_deg: 15.0\n  scan_roll_deg: -2.5\n")
    s = load_settings(str(p))
    assert s.gimbal_scan_yaw_deg == 15.0
    assert s.gimbal_scan_roll_deg == -2.5
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `$PY -m pytest tests/test_config.py -k "yaw_roll" -q`
Expected: 2 FAIL — `AttributeError: 'Settings' object has no attribute 'gimbal_scan_yaw_deg'`

- [ ] **Step 3: Implement** — in `src/uav_target_locator/config.py`, add two fields right after `gimbal_scan_pitch_deg: float` in the `Settings` dataclass:

```python
    gimbal_scan_yaw_deg: float
    gimbal_scan_roll_deg: float
```

and in `load_settings`, right after the `gimbal_scan_pitch_deg=...` entry:

```python
        gimbal_scan_yaw_deg=float(_get(data, ["gimbal", "scan_yaw_deg"], 0.0)),
        gimbal_scan_roll_deg=float(_get(data, ["gimbal", "scan_roll_deg"], 0.0)),
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `$PY -m pytest tests/test_config.py -q`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_config.py src/uav_target_locator/config.py
git commit -m "feat(config): gimbal scan_yaw_deg / scan_roll_deg settings"
```

---

### Task 2: `GimbalController` commands and reports scan yaw/roll

**Files:**
- Modify: `src/uav_target_locator/gimbal.py` (`mount_control_kwargs` line 35-38; `__init__` line 52-59; `commanded_orientation` line 66-69; `point_scan` line 84-89)
- Test: `tests/test_gimbal.py`

**Interfaces:**
- Consumes: nothing new (keyword defaults keep this task independent of Task 1).
- Produces: `GimbalController(link, *, protocol="manager", scan_pitch_deg=-90.0, scan_yaw_deg=0.0, scan_roll_deg=0.0)`; `mount_control_kwargs(pitch_deg, roll_deg=0.0, yaw_deg=0.0)`; `commanded_orientation()` returning the configured three axes; `ValueError` on `protocol="manager"` + `scan_roll_deg != 0.0`. Task 3 relies on the constructor keywords.

- [ ] **Step 1: Write the failing tests** — append to `tests/test_gimbal.py` (after the `_linked()` helper):

```python
def test_pitchyaw_kwargs_passes_yaw():
    k = pitchyaw_kwargs(-60.0, yaw_deg=15.0)
    assert k["params"][0] == -60.0 and k["params"][1] == 15.0


def test_mount_control_kwargs_roll_and_yaw():
    k = mount_control_kwargs(-60.0, roll_deg=-2.5, yaw_deg=15.0)
    assert k["params"][0] == -60.0     # param1 = pitch
    assert k["params"][1] == -2.5      # param2 = roll
    assert k["params"][2] == 15.0      # param3 = yaw


def test_manager_with_nonzero_roll_raises():
    with pytest.raises(ValueError):
        GimbalController(_linked(), protocol="manager", scan_roll_deg=5.0)


def test_point_scan_manager_sends_configured_yaw():
    link = _linked()
    GimbalController(link, protocol="manager", scan_pitch_deg=-60.0,
                     scan_yaw_deg=15.0).point_scan()
    cmd, params = link._conn.long[0]
    assert cmd == m.MAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW
    assert params[0] == -60.0 and params[1] == 15.0


def test_point_scan_mount_sends_configured_roll_yaw():
    link = _linked()
    GimbalController(link, protocol="mount", scan_pitch_deg=-60.0,
                     scan_yaw_deg=15.0, scan_roll_deg=-2.5).point_scan()
    cmd, params = link._conn.long[0]
    assert cmd == m.MAV_CMD_DO_MOUNT_CONTROL
    assert params[0] == -60.0 and params[1] == -2.5 and params[2] == 15.0


def test_commanded_orientation_reports_yaw_roll():
    gc = GimbalController(_linked(), protocol="mount", scan_pitch_deg=-60.0,
                          scan_yaw_deg=15.0, scan_roll_deg=-2.5)
    o = gc.commanded_orientation()
    assert o.pitch_deg == -60.0
    assert o.yaw_deg == 15.0
    assert o.roll_deg == -2.5
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `$PY -m pytest tests/test_gimbal.py -q`
Expected: the 5 new tests FAIL (`TypeError: mount_control_kwargs() got an unexpected keyword argument 'roll_deg'`, `__init__() got an unexpected keyword argument ...`, `DID NOT RAISE`); `test_pitchyaw_kwargs_passes_yaw` may already pass (the signature exists); all pre-existing tests PASS.

- [ ] **Step 3: Implement** — in `src/uav_target_locator/gimbal.py`:

Replace `mount_control_kwargs`:

```python
def mount_control_kwargs(pitch_deg: float, roll_deg: float = 0.0, yaw_deg: float = 0.0) -> dict:
    """DO_MOUNT_CONTROL (legacy) as a COMMAND_LONG param tuple (param1=pitch, param2=roll,
    param3=yaw; param7 selects MAVLink targeting)."""
    return {"command": _CMD_MOUNT_CONTROL,
            "params": (pitch_deg, roll_deg, yaw_deg, 0.0, 0.0, 0.0, float(_MOUNT_MODE_MAVLINK))}
```

Replace `GimbalController.__init__`:

```python
    def __init__(self, link: MavlinkLink, *, protocol: str = "manager",
                 scan_pitch_deg: float = -90.0, scan_yaw_deg: float = 0.0,
                 scan_roll_deg: float = 0.0):
        if protocol not in ("manager", "mount"):
            raise ValueError(f"unknown gimbal protocol: {protocol}")
        if protocol == "manager" and scan_roll_deg != 0.0:
            raise ValueError(
                "gimbal protocol 'manager' (DO_GIMBAL_MANAGER_PITCHYAW) cannot command roll; "
                "use protocol: mount or set scan_roll_deg: 0")
        self._link = link
        self._protocol = protocol
        self._scan_pitch_deg = scan_pitch_deg
        self._scan_yaw_deg = scan_yaw_deg
        self._scan_roll_deg = scan_roll_deg
        self._locked = False   # True while pointed at an ROI (geolocation invalid)
```

Replace `commanded_orientation`:

```python
    def commanded_orientation(self) -> GimbalOrientation:
        """Last commanded scan orientation (open loop: trusted, not measured). Only
        meaningful while not ROI-locked; the pipeline gates output on is_locked()."""
        return GimbalOrientation(pitch_deg=self._scan_pitch_deg,
                                 yaw_deg=self._scan_yaw_deg,
                                 roll_deg=self._scan_roll_deg)
```

Replace `point_scan`:

```python
    def point_scan(self) -> None:
        """Command the configured scan orientation (default -90 = nadir)."""
        k = pitchyaw_kwargs(self._scan_pitch_deg, self._scan_yaw_deg) \
            if self._protocol == "manager" \
            else mount_control_kwargs(self._scan_pitch_deg,
                                      roll_deg=self._scan_roll_deg,
                                      yaw_deg=self._scan_yaw_deg)
        self._send_long(k["command"], k["params"])
        self._locked = False
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `$PY -m pytest tests/test_gimbal.py tests/test_web_gimbal.py -q`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_gimbal.py src/uav_target_locator/gimbal.py
git commit -m "feat(gimbal): command and report configurable scan yaw/roll"
```

---

### Task 3: App wiring, example config, and docs

**Files:**
- Modify: `src/uav_target_locator/app.py:58-62`
- Modify: `config.example.yaml` (gimbal block, lines 32-37)
- Modify: `docs/gimbal.md` (yaml block ~line 62 and the `scan_pitch_deg` prose ~line 79)

**Interfaces:**
- Consumes: `Settings.gimbal_scan_yaw_deg` / `Settings.gimbal_scan_roll_deg` (Task 1); `GimbalController(..., scan_yaw_deg=, scan_roll_deg=)` (Task 2).
- Produces: nothing consumed by later tasks (final task).

- [ ] **Step 1: Wire settings in `app.py`** — replace the construction and log line:

```python
        gimbal = GimbalController(
            link, protocol=s.gimbal_protocol, scan_pitch_deg=s.gimbal_scan_pitch_deg,
            scan_yaw_deg=s.gimbal_scan_yaw_deg, scan_roll_deg=s.gimbal_scan_roll_deg,
        )
        gimbal.point_scan()
        print(f"[locator] gimbal enabled (protocol={s.gimbal_protocol}) -> commanded scan "
              f"pitch={s.gimbal_scan_pitch_deg} yaw={s.gimbal_scan_yaw_deg} "
              f"roll={s.gimbal_scan_roll_deg}")
```

- [ ] **Step 2: Update `config.example.yaml`** — extend the gimbal block (keep existing lines):

```yaml
  scan_yaw_deg: 0.0        # scan yaw relative to the drone nose (positive = right); fed to BOTH
                           # the gimbal command and the geolocation geometry.
  scan_roll_deg: 0.0       # only commandable with protocol: mount (manager has no roll field;
                           # manager + non-zero roll fails at startup). Open loop, like pitch/yaw.
```

- [ ] **Step 3: Update `docs/gimbal.md`** — add the same two keys (with the same comments) to the yaml block in "## `config.yaml` — the `gimbal:` block", and append this paragraph after the existing `scan_pitch_deg` prose paragraph:

```markdown
`scan_yaw_deg` / `scan_roll_deg` (both default `0.0`) extend the same single-source-of-truth
rule to the other two axes: the configured values are sent in the scan command **and** fed to
the geolocation geometry via `commanded_orientation()`. Yaw is relative to the drone nose
(positive right; the manager command is sent in follow mode, so no frame conversion is needed).
Roll can only be *commanded* through the legacy `mount` protocol — `DO_GIMBAL_MANAGER_PITCHYAW`
has no roll field, so `protocol: manager` with a non-zero `scan_roll_deg` fails at startup.
Note the current rig wires only the Tarot's tilt input to a servo output, so commanded yaw/roll
may not physically move the camera; as with pitch, the commanded value is trusted open-loop.
```

- [ ] **Step 4: Run the full test suite**

Run: `$PY -m pytest tests/ -q`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add src/uav_target_locator/app.py config.example.yaml docs/gimbal.md
git commit -m "feat(gimbal): wire scan yaw/roll through app config and docs"
```

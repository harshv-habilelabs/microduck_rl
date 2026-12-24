"""Every physical number in the code has an entry in the one facts file.

robot/robot_facts_nobatt.json lists each number with status, source and date. This test
walks the numeric constants of robot/microduck_constants.py, robot/servo_specs.py and
motors/ and fails when one is missing from the file's "constants" section, has another
value there, or lacks a source / date / known status. A number that is not a property of
the robot (a unit conversion, a tolerance) goes in NOT_PHYSICAL below, with the reason.
"""

import dataclasses
import json
import numbers
import re
from pathlib import Path

import pytest

import mjlab_microduck.tasks  # noqa: F401  (tasks first: mjlab loads the task package on import)
from mjlab_microduck import motors
from mjlab_microduck.robot import microduck_constants as mc
from mjlab_microduck.robot import servo_specs as ss

FACTS_PATH = Path(mc.__file__).parent / "robot_facts_nobatt.json"
FACTS = json.loads(FACTS_PATH.read_text())
STATUSES = {"MEASURED", "UNMEASURED", "CAD", "SETTING", "FITTED"}   # FITTED: fitted to named robot measurements
NOT_PHYSICAL = {
    "servo_specs.KGCM_TO_NM": "unit conversion",
    "servo_specs.MEASURED_MASS_TOLERANCE": "test tolerance",
}


def _is_number(v):
    if isinstance(v, bool):
        return False
    if isinstance(v, numbers.Real):
        return True
    return isinstance(v, (tuple, list)) and len(v) > 0 and all(
        isinstance(x, numbers.Real) and not isinstance(x, bool) for x in v)


def code_constants():
    out = {}
    for mod, name in ((motors, "motors"), (mc, "microduck_constants"), (ss, "servo_specs")):
        for k, v in vars(mod).items():
            if k.upper() == k and not k.startswith("__") and _is_number(v):
                out[f"{name}.{k}"] = v
    for spec in (ss.ST3215_HS, ss.SCS0009):
        for f in dataclasses.fields(spec):
            if _is_number(getattr(spec, f.name)):
                out[f"servo_specs.{spec.name}.{f.name}"] = getattr(spec, f.name)
    return out


def _entries():
    """Every {status, source, date} entry of the file, by path."""
    out = {}
    for key, e in FACTS.items():
        if key == "constants":
            out.update({f"constants/{k}": v for k, v in e.items()})
        elif key == "joint_limits_status":
            out.update({f"{key}/{k}": v for k, v in e.items()})
        elif isinstance(e, dict) and key != "joint_limits_deg":
            out[key] = e
    return out


def test_every_physical_constant_in_the_code_is_in_the_facts_file():
    listed = FACTS["constants"]
    code = {k: v for k, v in code_constants().items() if k not in NOT_PHYSICAL}
    missing = sorted(set(code) - set(listed))
    assert not missing, f"physical constants with no entry in {FACTS_PATH.name}: {missing}"
    stale = sorted(set(listed) - set(code))
    assert not stale, f"facts entries for constants that no longer exist: {stale}"
    for k, v in code.items():
        want = list(v) if isinstance(v, (tuple, list)) else v
        assert listed[k]["value"] == pytest.approx(want), (k, listed[k]["value"], want)


def test_the_old_robots_are_not_in_the_code():
    """No battery or XL330 constant may come back under a new name."""
    for k in code_constants():
        assert not re.search(r"xl330|plastic|metal_gear|battery(?!holder)", k, re.I), k
    assert not hasattr(mc, "HOME_FRAME") and not hasattr(ss, "XL330_M288T")


@pytest.mark.parametrize("path", sorted(_entries()))
def test_entry_has_status_source_and_date(path):
    e = _entries()[path]
    assert e.get("status") in STATUSES, (path, e.get("status"))
    assert e.get("source"), f"{path}: a number without a source is a guess"
    assert re.fullmatch(r"20\d\d-\d\d-\d\d", e.get("date", "")), f"{path}: date must be YYYY-MM-DD"
    if e["status"] == "UNMEASURED":
        assert e.get("placeholder"), f"{path}: UNMEASURED needs the placeholder the code uses meanwhile"


def test_the_agreed_unmeasured_list_is_marked_unmeasured():
    for key in ("backlash_deg", "joint_friction", "mass_split"):
        assert FACTS[key]["status"] == "UNMEASURED" and FACTS[key]["value"] is None, key
    # measured on 2026-12-20
    assert FACTS["supply_voltage_v"]["status"] == "MEASURED" and FACTS["supply_voltage_v"]["value"] == 12.1
    assert FACTS["head_mass_g"]["status"] == "MEASURED" and FACTS["head_mass_g"]["value"] == 210
    # the trunk CoM shift is provisional: the total is measured, where it sits is assumed, and it
    # must stay labelled so until the mass split is measured
    shift = FACTS["total_com_shift_mm"]
    assert shift["status"] == "UNMEASURED" and shift["value"] == 14.0
    assert shift["source"] == "total CoM measured by tip windows 2026-12-20; attribution to trunk assumed"
    assert "NON-PHYSICAL" in shift["placeholder"]
    # leg stops: the friend's powered sweep (2026-12-24); hip pitch has no stop
    assert FACTS["joint_limits_status"]["hip_yaw, hip_roll, knee, ankle (both sides)"]["status"] == "MEASURED"
    assert FACTS["joint_limits_status"]["hip_pitch"]["status"] == "UNMEASURED"
    for side in ("left", "right"):
        assert FACTS["joint_limits_deg"][f"{side}_hip_pitch"] is None
        for j in ("hip_yaw", "hip_roll", "knee", "ankle"):
            assert FACTS["joint_limits_deg"][f"{side}_{j}"] is not None, (side, j)


def test_measured_joint_limits_match_the_robot_log():
    logged = json.loads((Path(__file__).parent.parent / "cad" / "joint_limits_measured.json").read_text())["joint_limits_deg"]
    for joint, lim in FACTS["joint_limits_deg"].items():
        if joint != "_doc" and lim is not None:
            assert lim == logged[joint], joint

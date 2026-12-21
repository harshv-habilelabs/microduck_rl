"""Leg joint ranges use the stops measured on the robot (cad/joint_limits_measured.json,
2026-12-20) minus MEASURED_GUARD_DEG, except hip_pitch (no stop in reach). The knee uses the measured stops of the sides
in MEASURED_KNEE_SIDES (knee zero confirmed on the robot); the other side mirrors them.
"""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cad"))
import build_mjcf as bm  # noqa: E402

XML = ROOT / "src/mjlab_microduck/robot/microduck/robot_walk_nobatt.xml"


def test_xml_ranges_are_the_generator_ranges():
    m = mujoco.MjModel.from_xml_path(str(XML))
    for jn, (lo, hi) in bm.leg_joint_ranges().items():
        r = m.jnt_range[m.joint(jn).id]
        assert abs(r[0] - lo) < 1e-5 and abs(r[1] - hi) < 1e-5, (jn, r, (lo, hi))


def test_measured_stops_bound_the_ranges_with_guard():
    meas = json.loads(bm.MEASURED_LIMIT_SOURCE.read_text())["joint_limits_deg"]
    rng = bm.leg_joint_ranges()
    g = bm.MEASURED_GUARD_DEG
    for jn, (mlo, mhi) in meas.items():
        lo, hi = np.degrees(rng[jn])
        side, j = jn.split("_", 1)
        if j in bm.MEASURED_SKIP or (j == "knee" and side not in bm.MEASURED_KNEE_SIDES):
            continue
        # inside the measured stops by at least the guard (symmetrisation can only tighten)
        assert lo >= mlo + g - 1e-6 and hi <= mhi - g + 1e-6, (jn, (lo, hi), (mlo, mhi))
    # per-side joints ARE their own measured stops minus the guard
    for j in bm.MEASURED_PER_SIDE:
        for s in ("left", "right"):
            lo, hi = np.degrees(rng[f"{s}_{j}"]); mlo, mhi = meas[f"{s}_{j}"]
            assert abs(lo - (mlo + g)) < 1e-4 and abs(hi - (mhi - g)) < 1e-4, (s, j)
    # the other used joints: at least one side IS the measured stop minus the guard
    for j in ("hip_yaw",):
        lo, hi = np.degrees(rng[f"left_{j}"])
        (llo, lhi), (rlo, rhi) = meas[f"left_{j}"], meas[f"right_{j}"]
        assert abs(lo - (max(llo, -rhi) + g)) < 1e-4 and abs(hi - (min(lhi, -rlo) - g)) < 1e-4, j


def test_knee_is_the_confirmed_measured_side():
    meas = json.loads(bm.MEASURED_LIMIT_SOURCE.read_text())["joint_limits_deg"]
    rng = bm.leg_joint_ranges(); g = bm.MEASURED_GUARD_DEG
    assert "right" in bm.MEASURED_KNEE_SIDES
    lo, hi = np.degrees(rng["right_knee"]); mlo, mhi = meas["right_knee"]
    if bm.MEASURED_KNEE_SIDES == ("right",):
        assert abs(lo - (mlo + g)) < 1e-4 and abs(hi - (mhi - g)) < 1e-4
    assert np.allclose(rng["left_knee"], (-rng["right_knee"][1], -rng["right_knee"][0]))


def test_skipped_joints_keep_the_cad_sweep():
    saved = bm.MEASURED_LIMIT_SOURCE
    try:
        bm.MEASURED_LIMIT_SOURCE = ROOT / "cad/__no_such_file__.json"
        cad = bm.leg_joint_ranges()
    finally:
        bm.MEASURED_LIMIT_SOURCE = saved
    rng = bm.leg_joint_ranges()
    for s in ("left", "right"):
        for j in bm.MEASURED_SKIP:
            assert np.allclose(rng[f"{s}_{j}"], cad[f"{s}_{j}"]), (s, j)


def test_home_inside_every_leg_range():
    from mjlab_microduck.robot import microduck_constants as mc
    rng = bm.leg_joint_ranges()
    for name, (lo, hi) in rng.items():
        assert lo < mc.STAND_POSE_RAD[name] < hi, (name, mc.STAND_POSE_RAD[name], (lo, hi))

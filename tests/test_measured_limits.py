"""Leg joint ranges are the stops measured on the robot (cad/joint_limits_measured.json: the friend's
powered sweep, 2026-12-24), as is: no guard, each side its own value, no mirroring; hip_pitch (no stop)
keeps the CAD sweep.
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
    for name in ("robot_walk_nobatt.xml", "robot_walk_backlash_nobatt.xml",
                 "robot_allcollisions_nobatt.xml", "robot_allcollisions_backlash_nobatt.xml"):
        m = mujoco.MjModel.from_xml_path(str(XML.parent / name))
        for jn, (lo, hi) in bm.leg_joint_ranges().items():
            r = m.jnt_range[m.joint(jn).id]
            assert abs(r[0] - lo) < 1e-5 and abs(r[1] - hi) < 1e-5, (name, jn, r, (lo, hi))


def test_ranges_are_the_measured_stops_per_side_no_guard():
    assert bm.MEASURED_GUARD_DEG == 0.0
    assert set(bm.MEASURED_KNEE_SIDES) == {"left", "right"}
    assert set(bm.MEASURED_PER_SIDE) == {"hip_yaw", "hip_roll", "knee", "ankle"}
    meas = json.loads(bm.MEASURED_LIMIT_SOURCE.read_text())["joint_limits_deg"]
    rng = bm.leg_joint_ranges()
    for s in ("left", "right"):
        for j in bm.MEASURED_PER_SIDE:
            lo, hi = np.degrees(rng[f"{s}_{j}"]); mlo, mhi = meas[f"{s}_{j}"]
            assert abs(lo - mlo) < 1e-4 and abs(hi - mhi) < 1e-4, (s, j, (lo, hi), (mlo, mhi))


def test_knee_bend_side_reaches_his_crouch():
    # both knees reach 147.5-147.6 deg under command on the robot (his crouch target 147.8)
    rng = bm.leg_joint_ranges()
    assert np.degrees(rng["left_knee"][1]) >= 148.0 - 1e-6
    assert np.degrees(rng["right_knee"][0]) <= -148.0 + 1e-6
    # the two knees are not mirrored onto each other
    assert not np.allclose(rng["left_knee"], (-rng["right_knee"][1], -rng["right_knee"][0]))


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


def test_trunk_electronics_are_the_users_facts():
    """No 300 W buck on the robot; the two UBECs sit at the back of the torso, in the old battery bay
    (user, 2026-12-21 and 2026-12-22). Bay: trunk x -55.6..-34.6 mm (cad_battery.stl)."""
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1]
    src = (root / "cad" / "build_mjcf.py").read_text()
    ns = {}
    start = src.index("BODY_ELEC = {"); end = src.index("\n}\n", start) + 3
    exec(src[start:end], ns)
    elec = ns["BODY_ELEC"]
    assert "elec_buck_300w" not in elec
    for k in ("elec_ubec_l", "elec_ubec_r"):
        g, lo, size, _ = elec[k]
        cx = lo[0] + size[0] / 2
        assert g == 18.0 and -55.6 <= cx <= -34.6, (k, cx)

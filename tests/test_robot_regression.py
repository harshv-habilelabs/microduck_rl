"""THE GATE FOR ANY TRAINING RUN: the sim must reproduce what was measured on the robot.

Measurements of 2026-12-20 (robot_facts_nobatt.json, docs/handoff_v5_model_20261220.md),
each repeated the same way in the deployment sim (scripts/robot_regression.py):

  - six tip points (neck -15 / 0 / +15 deg, back and forward) within 1.5 deg;
  - still pose: IMU pitch and roll within 1.5 deg;
  - trunk roll per degree of hip roll: 0.70, within 1.5 deg at 10 deg of hip roll;
  - servo model against the held-out blocks of the characterisation run: under 2 deg
    RMS for every ST3215 joint.

If one fails, the model, the servo model or a constant has drifted from the robot: do
not train. `train` runs the same comparison (pretrain_gate.check_robot_regression).
A point in KNOWN_GAPS is a strict xfail: it is reported, and it turns into a failure
the day it starts passing, so the entry cannot outlive the gap.
"""

import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "cad"))

import robot_regression as rr  # noqa: E402

import measured_model as mm  # noqa: E402
from mjlab_microduck import motors, pretrain_gate as pg  # noqa: E402
from mjlab_microduck.robot import microduck_constants as mc  # noqa: E402

FACTS = json.loads(Path(rr.FACTS).read_text())
ROBOT_DIR = REPO / "src" / "mjlab_microduck" / "robot" / "microduck"
TIP_POINTS = [f"tip {k} {d}" for k in ("neck_-15", "neck_0", "neck_+15") for d in ("back", "forward")]
SERVO_JOINTS = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle", "neck_pitch",
                "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"]
TIP_WIDTHS = [f"tip window width {k}" for k in ("neck_-15", "neck_0", "neck_+15")]
G_POINTS = [f"G {n}" for n in TIP_POINTS + TIP_WIDTHS + ["still pitch", "still roll", "neck tip forward"]]
NAMES = (TIP_POINTS + TIP_WIDTHS + ["still pitch", "still roll", "roll per hip roll"] + G_POINTS
         + [f"servo held-out RMS {j}" for j in SERVO_JOINTS])


@pytest.fixture(scope="module")
def rows():
    return {r["name"]: r for r in rr.cached_compare()}


def test_every_measurement_is_compared(rows):
    assert set(NAMES) <= set(rows)
    assert rr.TIP_TOL_DEG == rr.STILL_TOL_DEG == 1.5 and rr.SERVO_RMS_MAX_DEG == 2.0
    assert set(rr.KNOWN_GAPS) <= set(NAMES)


@pytest.mark.parametrize("name", NAMES)
def test_sim_reproduces_the_robot(rows, name, request):
    r = rows[name]
    if name in rr.KNOWN_GAPS:
        request.node.add_marker(pytest.mark.xfail(strict=True, reason=rr.KNOWN_GAPS[name]["why"]))
        # a known gap may not get worse than it was when it was recorded
        assert r["ok"] or r["known_gap"], f"{name}: sim {r['sim']} moved away from the recorded {rr.KNOWN_GAPS[name]['sim']}"
        if not r["ok"]:
            pytest.xfail(f"{name}: sim {r['sim']} vs robot {r['robot']}")
    assert r["ok"], f"{name}: sim {r['sim']} vs robot {r['robot']} (tolerance {r['tol']})"


def test_the_gate_runs_the_regression_for_every_task():
    assert pg.check_robot_regression in pg.MODEL_CHECKS
    for task in ("Mjlab-Velocity-Flat-Backlash-MicroDuck-NoBatt", "Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-NoBatt"):
        assert pg.gated_robot(task) == "nobatt"
        assert pg.check_robot_regression in pg.checks_for_task(task), task


def test_the_gate_fails_on_an_unexplained_miss(monkeypatch):
    inp = pg.load_inputs("nobatt")
    ok = [dict(name="still pitch", sim=-3.0, robot=-3.39, tol=1.5, ok=True, known_gap=False)]
    monkeypatch.setattr(rr, "cached_compare", lambda: ok)
    assert pg.check_robot_regression(inp).status == pg.PASS
    monkeypatch.setattr(rr, "cached_compare", lambda: ok + [dict(name="x", sim=1.0, robot=5.0, tol=1.5, ok=False, known_gap=True)])
    assert pg.check_robot_regression(inp).status == pg.WARN
    monkeypatch.setattr(rr, "cached_compare", lambda: ok + [dict(name="x", sim=1.0, robot=5.0, tol=1.5, ok=False, known_gap=False)])
    assert pg.check_robot_regression(inp).status == pg.FAIL


# --- the model is what the note says ----------------------------------------------------

def _model(name="robot_walk_backlash_nobatt.xml"):
    return mujoco.MjModel.from_xml_path(str(ROBOT_DIR / name))


@pytest.mark.parametrize("xml", mm.VARIANTS)
def test_measured_model_masses_and_label(xml):
    m = _model(xml)
    assert m.body_mass[1:].sum() == pytest.approx(1.120, abs=1e-4)
    head = sum(m.body(b).mass[0] for b in ("neck_pitch", "yaw_roll_motion", "jaw_soft"))
    # the head: bottom-up parts 193.0 g + one head wiring/fasteners line = the user's 200-220 g taken at 210
    assert head == pytest.approx(0.2100, abs=1e-4) and not hasattr(mm, "HEAD_G")
    assert m.body("neck").mass[0] == pytest.approx(0.07368, abs=1e-4)
    assert m.body("trunk_base").mass[0] == pytest.approx(0.24217, abs=1e-4)   # 190.8 g with the old forced head (57.9 g moved to it)
    # PROVISIONAL and non-physical: the trunk CoM carries the whole total-CoM shift
    assert m.body("trunk_base").ipos[0] == pytest.approx(0.05178, abs=1e-4)   # + the head-lever compensation
    # and the measured CoM height (2026-12-22): 25 mm of total CoM lower, on the trunk (also non-physical)
    assert mm.TOTAL_COM_DROP_MM == FACTS["com_height_drop_mm"]["value"] == 25.0
    assert m.body("trunk_base").ipos[2] == pytest.approx(-0.08355, abs=1e-4)
    text = (ROBOT_DIR / xml).read_text()
    assert mm.MARK in text and mm.TRUNK_SHIFT_LABEL in text and "non-physical" in text
    assert mm.TRUNK_SHIFT_LABEL == FACTS["total_com_shift_mm"]["source"] == "total CoM measured by tip windows 2026-12-20; attribution to trunk assumed"
    assert mm.TOTAL_COM_SHIFT_MM == FACTS["total_com_shift_mm"]["value"] == 14.0


def test_head_lever_is_the_measured_moment():
    """The head's lever about neck pitch, in the friend's pose: the bottom-up 103.8 mm x HEAD_LEVER_SCALE 0.85 = 88.2 mm
    (18.5 g.m at 210 g; the robot's neck load register ~17 g.m, 2026-12-22)."""
    m = _model()
    d = mujoco.MjData(m)
    for n, v in mc.STAND_POSE_RAD.items():
        d.joint(n).qpos[0] = v
    mujoco.mj_forward(m, d)
    j = m.joint("neck_pitch").id
    ax, anc = d.xaxis[j], d.xanchor[j]
    ids = [m.body(b).id for b in ("neck_pitch", "yaw_roll_motion", "jaw_soft")]
    com = (m.body_mass[ids, None] * d.xipos[ids]).sum(0) / m.body_mass[ids].sum()
    r = com - anc
    assert mm.HEAD_LEVER_SCALE == FACTS["head_lever_scale"]["value"] == 0.85
    assert np.linalg.norm(r - ax * (r @ ax)) * 1000 == pytest.approx(103.8 * 0.85, abs=0.5)


@pytest.mark.parametrize("side", ("left", "right"))
def test_sole_is_the_cad_footprint_with_the_small_relief_flattened(side):
    m = _model()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)                      # joint zero: the CAD pose, feet flat
    g = m.geom(f"{side}_foot_collision").id
    assert m.geom_contype[g] and m.mesh(m.geom_dataid[g]).name == f"cad_foot_{side}_hull"
    mid = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    w = (d.geom_xmat[g].reshape(3, 3) @ v.T).T + d.geom_xpos[g] - d.xanchor[m.joint(f"{side}_ankle").id]
    h = (w[:, 2] - w[:, 2].min()) * 1000
    flat = w[h < 0.5]
    lo, hi = FACTS["sole"]["value"]["flat_span_foot_x_mm"]
    ins = FACTS["sole_contact_inset_mm"]["value"]          # fitted 2026-12-22: contact edges in from the CAD ends
    assert (mm.SOLE_TOE_INSET_MM, mm.SOLE_HEEL_INSET_MM) == (ins["toe"], ins["heel"]) == (7.0, 12.0)
    lo, hi = lo + ins["heel"], hi - ins["toe"]
    # the part within 0.5 mm of the floor spans the note's flat span less the fitted insets (-18.9 to +32.1 mm; measured
    # on the mesh 2026-12-20: -17.6 to +31.9, and exactly flat from -17.0 to +31.2) ...
    assert flat[:, 0].min() * 1000 == pytest.approx(lo, abs=1.5) and flat[:, 0].max() * 1000 == pytest.approx(hi, abs=1.5)
    # ... and the lateral shape is kept: one side edge stays about 2 mm above the rail the foot
    # stands on (2.05 mm on the mesh)
    y = w[:, 1]
    edges = [w[y < y.min() + 0.002][:, 2].min(), w[y > y.max() - 0.002][:, 2].min()]
    assert (min(edges) - w[:, 2].min()) * 1000 < 0.05
    assert 1.5 < (max(edges) - w[:, 2].min()) * 1000 < 3.0
    assert h.max() <= FACTS["sole"]["value"]["band_mm"] + 1.0 + 1e-6


def test_default_pose_is_the_friends_standing_pose_and_spawns_on_flat_feet():
    pose = FACTS["standing_pose_rad"]["value"]
    deg = {k: round(math.degrees(v), 2) for k, v in mc.STAND_POSE_RAD.items()}
    # the joint angles of the note (deg)
    assert deg["left_hip_pitch"] == pytest.approx(36.93, abs=0.01) and deg["right_hip_pitch"] == pytest.approx(-39.04, abs=0.01)
    assert deg["left_knee"] == pytest.approx(54.68, abs=0.01) and deg["right_knee"] == pytest.approx(-55.75, abs=0.01)
    assert deg["left_ankle"] == pytest.approx(20.99, abs=0.01) and deg["right_ankle"] == pytest.approx(-20.97, abs=0.01)
    assert deg["left_hip_roll"] == pytest.approx(-2.37, abs=0.01) and deg["right_hip_roll"] == pytest.approx(-1.41, abs=0.01)
    assert deg["left_hip_yaw"] == pytest.approx(-0.70, abs=0.01) and deg["right_hip_yaw"] == pytest.approx(0.09, abs=0.01)   # negated 2026-12-22 (map servos 3/4 sign)
    assert deg["neck_pitch"] == deg["head_pitch"] == pytest.approx(20.0, abs=0.01)
    for k, v in mc.STAND_POSE_RAD.items():
        assert pose[k] == v
    assert pose["base_pitch"] == mc.NOBATT_HOME_BASE_PITCH and pose["trunk_z_m"] == mc.NOBATT_HOME_TRUNK_Z
    assert math.degrees(mc.NOBATT_HOME_BASE_PITCH) == pytest.approx(-3.3, abs=0.01)
    # spawned as the cfg says, the soles are on the floor (within 0.3 mm) and the IMU reads the trunk pitch
    sim = rr.StandSim()
    assert abs(sim.spawn_gap_mm) < 0.3
    assert sim.pitch_roll()[0] == pytest.approx(-3.3, abs=0.05)
    # and it stays there: 5 s, no fall, within 2 mm and 1.5 deg of the spawn
    sim.hold(5.0)
    p, r = sim.pitch_roll()
    assert abs(p + 3.3) < 1.5 and abs(r) < 2.0 and abs(sim.d.qpos[2] - mc.NOBATT_HOME_TRUNK_Z) < 0.003


def test_speed_cap_is_half_the_refitted_no_load_speed():
    inp = pg.load_inputs("nobatt")
    no_load = motors.ST3215_VIN / json.loads(Path(motors.ST3215HS_JSON).read_text())["kt"]
    assert inp.servo_speed_rad_s == FACTS["st3215_no_load_speed_rad_s"]["value"] == pytest.approx(no_load, abs=0.01)
    assert pg.SPEED_FRACTION * inp.servo_speed_rad_s == pytest.approx(3.64, abs=0.01)
    assert inp.servo_speed_rad_s < motors.ST3215_TOP_SPEED_MEASURED_RAD_S   # the lower of model and robot

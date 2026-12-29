"""The Feetech motor models: datasheet anchors, the two supplies, and that the
CPU viewer can stand the robot on them."""

import importlib.util
import json
import math
import re
from pathlib import Path

import mujoco
import numpy as np
import pytest
from bam.model import load_model

from mjlab_microduck import motors
from mjlab_microduck.robot import servo_specs as ss

REPO = Path(__file__).resolve().parents[1]


def test_scs0009_stall_torque_and_speed_match_datasheet():
    m = load_model(motors.SCS0009_JSON)
    servo = ss.SCS0009
    assert 6.0 * m.kt.value / m.R.value == pytest.approx(servo.stall_torque_nm, rel=1e-3)
    assert 6.0 / m.kt.value == pytest.approx(servo.no_load_rpm * 2 * math.pi / 60, rel=1e-3)


# the 2026-12-20 air fit with the load-friction refit of 2026-12-21 (external load friction x0.6)
FIT = REPO / "bench_params" / "st3215hs" / "m6_robot_set_20261222_torque_scale.json"


def test_st3215hs_holds_the_values_measured_on_the_robot():
    """2026-12-28: kt = ke 0.95, R 4.5, static gain 0.008 duty per count at P32, rate limit 7.3 per s (AUDIT.md 4, 15, 16).
    Written when the motor file was replaced; NOT RUN at the time (no pytest in the venv)."""
    d = json.loads(Path(motors.ST3215HS_JSON).read_text())
    assert d["kt"] == 0.95 and d["R"] == 4.5 and d["actuator"] == "st3215hs_v0"
    fw = d["firmware"]
    assert fw["gain_per_count"] == 0.008 and fw["p_ref"] == 32.0 and fw["duty_slew_per_s"] == 7.3
    assert fw["kd"][0] == 0.0 and 0.09 <= fw["kd"][-1] <= 0.115



def test_command_delay_covers_the_measured_latency():
    """15-45 ms: servo dead time 12.8 ms (2026-12-20 refit) + harness 12.5 ms today (worst 29 ms on
    2026-12-19), and ~13-18 ms once the harness delay is cut."""
    assert (motors.DELAY_MIN_LAG, motors.DELAY_MAX_LAG) == (3, 9)
    step_ms = 5.0
    assert motors.DELAY_MIN_LAG * step_ms < 12.8 + 5 and 12.8 + 29 < motors.DELAY_MAX_LAG * step_ms
    from mjlab_microduck.robot import microduck_constants as c
    for cfg in c.nobatt_actuator_groups + c.nobatt_backlash_actuator_groups:
        assert (cfg.delay_min_lag, cfg.delay_max_lag) == (3, 9)


def test_every_joint_has_exactly_one_motor():
    for joint in (*ss.BIG_JOINTS, *ss.SMALL_JOINTS):
        leg = bool(re.fullmatch(motors.LEG_JOINTS_EXPR, joint))
        head = bool(re.fullmatch(motors.HEAD_JOINTS_EXPR, joint))
        assert leg == (joint in ss.BIG_JOINTS) and head == (joint in ss.SMALL_JOINTS)
    assert not re.fullmatch(motors.LEG_JOINTS_EXPR, "passive_left_knee_backlash")


def test_training_uses_feetech_by_default():
    from mjlab_microduck.robot import microduck_constants as c
    for cfg in (c.MICRODUCK_WALK_NOBATT_ROBOT_CFG, c.MICRODUCK_WALK_BACKLASH_NOBATT_ROBOT_CFG):
        assert [a.json_path for a in cfg.articulation.actuators] == [
            motors.ST3215HS_JSON, motors.SCS0009_JSON]


def test_viewer_holds_the_home_pose_on_feetech_motors():
    spec = importlib.util.spec_from_file_location(
        "infer_policy", REPO / "scripts" / "infer_policy.py")
    ip = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ip)
    model, data, ctrl, names = ip.load_mujoco_with_feetech(str(REPO / ip.MICRODUCK_XML), 0.005)
    assert len(names) == 14
    qa = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT,
                                             "trunk_base_freejoint")]
    joints = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    # pose G, the pose the robot stands and trains in, spawned as training does (2026-12-22: the viewer's
    # DEFAULT_POSE, knees straight, is not a pose the robot stands in; it tips forward in under 1 s)
    from mjlab_microduck.robot import microduck_constants as mc
    pose = np.array([mc.POSE_G_RAD[n] for n in names])
    th = mc.NOBATT_G_BASE_PITCH
    data.qpos[qa + 2] = mc.NOBATT_G_TRUNK_Z
    data.qpos[qa + 3:qa + 7] = [np.cos(th / 2), 0, np.sin(th / 2), 0]
    data.qpos[joints] = pose
    ctrl.reset(data.qpos)
    ctrl.q_target[:] = pose
    mujoco.mj_forward(model, data)
    for _ in range(400):  # 2 s
        ctrl.update()
        mujoco.mj_step(model, data)
    assert not np.isnan(data.qpos).any()
    assert data.qpos[qa + 2] > 0.135
    assert np.abs(data.qpos[joints] - pose).max() < 0.05

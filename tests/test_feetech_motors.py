"""The Feetech motor models: datasheet anchors, the two supplies, and that the
CPU viewer can stand the robot on them."""

import importlib.util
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


@pytest.mark.parametrize("path, servo, vin", [
    (motors.ST3215HS_JSON, ss.ST3215_HS, 12.0),
    (motors.SCS0009_JSON, ss.SCS0009, 6.0),
])
def test_stall_torque_and_speed_match_datasheet(path, servo, vin):
    m = load_model(path)
    assert vin * m.kt.value / m.R.value == pytest.approx(servo.stall_torque_nm, rel=1e-3)
    assert vin / m.kt.value == pytest.approx(servo.no_load_rpm * 2 * math.pi / 60, rel=1e-3)


def test_every_joint_has_exactly_one_motor():
    for joint in (*ss.BIG_JOINTS, *ss.SMALL_JOINTS):
        leg = bool(re.fullmatch(motors.LEG_JOINTS_EXPR, joint))
        head = bool(re.fullmatch(motors.HEAD_JOINTS_EXPR, joint))
        assert leg == (joint in ss.BIG_JOINTS) and head == (joint in ss.SMALL_JOINTS)
    assert not re.fullmatch(motors.LEG_JOINTS_EXPR, "passive_left_knee_backlash")


def test_training_uses_feetech_by_default():
    from mjlab_microduck.robot import microduck_constants as c
    for cfg in (c.MICRODUCK_WALK_ROBOT_CFG, c.MICRODUCK_WALK_BACKLASH_ROBOT_CFG):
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
    data.qpos[qa + 2] = 0.1433
    data.qpos[qa + 3:qa + 7] = [1, 0, 0, 0]
    data.qpos[joints] = ip.DEFAULT_POSE
    ctrl.reset(data.qpos)
    mujoco.mj_forward(model, data)
    for _ in range(100):  # 0.5 s: long enough to sag, short of a slow tip-over
        ctrl.update()
        mujoco.mj_step(model, data)
    assert not np.isnan(data.qpos).any()
    assert data.qpos[qa + 2] > 0.12
    assert np.abs(data.qpos[joints] - ip.DEFAULT_POSE).max() < 0.15

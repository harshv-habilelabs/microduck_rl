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


def test_st3215hs_is_the_robot_fit():
    """st3215hs.json and the motors constants = the 2026-12-20 robot refit (scripts/servo_char_fit.py) with the
    2026-12-21 load-friction refit on loaded robot logs (only the two external load-friction terms, x0.6)."""
    fit = json.loads(FIT.read_text())
    m = load_model(motors.ST3215HS_JSON)
    for k, v in fit["bam"].items():
        if k in ("model", "actuator", "q_offset"):
            continue
        assert getattr(m, k).value == pytest.approx(v, rel=1e-9), k
    assert fit["delay_ms"] == pytest.approx(12.79, abs=0.05)
    assert motors.ST3215_DUTY_SLEW == pytest.approx(fit["duty_slew_per_s"], abs=0.01)
    # A/B branch model-rev-kp1: the 2026-12-19 measured duty per error as is, not the refit 0.842
    assert motors.ST3215_KP_SCALE == 1.0
    assert motors.ST3215_VIN == fit["vin"] == 12.1
    a = m.actuator
    assert a.vin == motors.ST3215_VIN
    assert a.max_current == motors.ST3215_CURRENT_LIMIT_A == fit["max_current_a"] == 1.5  # register 28 = 230
    assert a.duty_slew == motors.ST3215_DUTY_SLEW
    # the model's gain = P register x kp_scale x the duty-per-error measured at P16 (2.15 / 16)
    assert a.kp == motors.ST3215_KP_FW == 32.0
    assert 16.0 * a.error_gain == pytest.approx(2.15 * motors.ST3215_KP_SCALE, rel=0.01)
    # full duty gives the measured torque: 337 load counts (0.1 % duty) per N.m (robot 321-343, 2026-12-22)
    assert 1000.0 * m.R.value / (m.kt.value * motors.ST3215_VIN) == pytest.approx(337.0, abs=0.5)
    # the model's no-load speed is 5 % under the robot's measured top speed (440 deg/s)
    assert motors.ST3215_VIN / m.kt.value == pytest.approx(7.28, abs=0.01)
    assert motors.ST3215_VIN / m.kt.value < motors.ST3215_TOP_SPEED_MEASURED_RAD_S == pytest.approx(math.radians(440), abs=0.01)
    # no battery: the supply range is the tether's, measured, and brackets 12.1 V tightly
    lo, hi = motors.ST3215_VIN_RANGE
    assert 11.7 < lo < motors.ST3215_VIN < hi < 12.3


def test_st3215hs_current_limit_caps_holding_torque():
    m = load_model(motors.ST3215HS_JSON)
    a = m.actuator
    a.reset_slew()
    v = a.compute_control(np.array([1.0]), np.array([0.0]), np.array([0.0]), 0.0)
    tau = a.compute_torque(v, True, np.array([0.0]), np.array([0.0]))
    assert tau[0] == pytest.approx(1.5 * m.kt.value, rel=1e-6)  # 1.5 A x kt ~ 1.6 N.m


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_st3215hs_pwm_slew_limit(backend):
    """Duty moves at most duty_slew x dt per step; a reset (or dt <= 0) lifts the limit."""
    m = load_model(motors.ST3215HS_JSON)
    a = m.actuator
    a.max_current = None
    if backend == "torch":
        torch = pytest.importorskip("torch")
        from bam.actuator import TorchBackend
        a.backend = TorchBackend()
        arr = lambda x: torch.tensor([[x], [x]], dtype=torch.float64)  # 2 envs x 1 joint
        val = lambda t: t.numpy()
    else:
        arr = lambda x: np.array([x, x])
        val = lambda t: np.asarray(t)
    dt = 0.005
    a.reset_slew()
    d0 = val(a.compute_control(arr(0.0), arr(0.0), arr(0.0), dt) / a.vin)
    assert np.allclose(d0, 0.0)
    d1 = val(a.compute_control(arr(0.1), arr(0.0), arr(0.0), dt) / a.vin)
    assert np.allclose(d1, motors.ST3215_DUTY_SLEW * dt)
    d2 = val(a.compute_control(arr(0.1), arr(0.0), arr(0.0), dt) / a.vin)
    assert np.allclose(d2, 2 * motors.ST3215_DUTY_SLEW * dt)
    if backend == "torch":
        a.reset_slew(torch.tensor([0]))  # one env reset: only its row jumps
        d3 = val(a.compute_control(arr(0.1), arr(0.0), arr(0.0), dt) / a.vin)
        full = 0.1 * a.kp * a.error_gain
        assert np.allclose(d3[0], full) and np.allclose(d3[1], 3 * motors.ST3215_DUTY_SLEW * dt)
    d4 = val(a.compute_control(arr(0.1), arr(0.0), arr(0.0), 0.0) / a.vin)  # dt 0: after mj_resetData
    assert np.allclose(d4, 0.1 * a.kp * a.error_gain)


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

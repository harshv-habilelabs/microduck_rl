"""Hardware-reality invariants for the Waveshare ST3215-HS / Feetech SCS0009 build.

Every assertion here encodes a failure that is invisible in the viewer and
expensive on the real robot:

  * a joint commanded past the servo's mechanical stop (it stalls and cooks),
  * a sim servo stronger than the one actually bought (the gait is impossible),
  * a body lighter than the servo inside it (a mass-budget regression),
  * a policy trained on joint positions finer than the encoder can report,
  * a policy shipped while the actuator model still describes a different motor.

CPU only: compiles models and builds cfgs, never steps an env.
"""

import math
from pathlib import Path

import mujoco
import pytest

from mjlab_microduck.robot import servo_specs as ss

_ROBOT_DIR = Path(ss.__file__).resolve().parent / "microduck"
_SCENES = ("scene_walk.xml", "scene_backlash.xml", "scene_allcollisions.xml")

# Keep the commanded range this far inside the servo's mechanical travel. A
# bus servo driven onto its stop reports position error forever and heats up.
_TRAVEL_MARGIN_DEG = 5.0


def _models():
    for name in _SCENES:
        path = _ROBOT_DIR / name
        if path.exists():
            yield name, mujoco.MjModel.from_xml_path(str(path))


def _joint_id(model, name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)


@pytest.mark.parametrize("scene", _SCENES)
def test_joint_ranges_fit_servo_travel(scene):
    """No joint may be commanded outside its servo's mechanical travel.

    This is the bug the retarget found: head_yaw was +/-170 deg (340 deg of
    travel) on an SCS0009 that only turns 300 deg.
    """
    model = mujoco.MjModel.from_xml_path(str(_ROBOT_DIR / scene))
    checked = 0
    for joint, servo in ss.SERVO_FOR_JOINT.items():
        jid = _joint_id(model, joint)
        if jid < 0:
            continue
        lo, hi = model.jnt_range[jid]
        span_deg = math.degrees(hi - lo)
        budget = servo.travel_deg - _TRAVEL_MARGIN_DEG
        assert span_deg <= budget, (
            f"{scene}: {joint} spans {span_deg:.1f} deg but {servo.name} only "
            f"travels {servo.travel_deg:.0f} deg (budget {budget:.0f} with margin)"
        )
        checked += 1
    assert checked >= 14, f"{scene}: only matched {checked} servo joints"


@pytest.mark.parametrize("scene", _SCENES)
def test_forcerange_matches_servo_stall_torque(scene):
    """The sim must not be able to pull harder than the real servo.

    If forcerange exceeds the datasheet stall torque, PPO happily discovers a
    gait the hardware cannot produce, and it fails on the first step.
    """
    model = mujoco.MjModel.from_xml_path(str(_ROBOT_DIR / scene))
    for aid in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid)
        servo = ss.SERVO_FOR_JOINT.get(name)
        if servo is None:
            continue
        lo, hi = model.actuator_forcerange[aid]
        expected = servo.torque_at_nominal_nm
        assert hi == pytest.approx(expected, rel=0.02), (
            f"{scene}: {name} forcerange +{hi:.3f} N.m but {servo.name} stalls at "
            f"{expected:.3f} N.m on its {servo.voltage_nominal} V rail"
        )
        assert lo == pytest.approx(-expected, rel=0.02)


# A servo's case bolts to one link and its horn drives the next, so the CAD
# splits each servo's mass across the joint -- `hip_l` is only 6.2 g in the
# stock model and plainly never held a whole 18 g XL330. Per-BODY floors are
# therefore wrong; per-LIMB ones hold however the CAD distributes the mass.
_LIMBS = {
    "left leg": ("yaw2roll", "hip_l", "upper_leg_left", "leg", "ankle_left"),
    "right leg": ("bearing_roll", "hip_l_2", "upper_leg_right", "leg_2", "ankle_right"),
    "head+neck": ("neck", "neck_pitch", "yaw_roll_motion", "jaw_soft"),
}


@pytest.mark.parametrize("scene", _SCENES)
@pytest.mark.parametrize("limb", sorted(_LIMBS))
def test_limb_mass_covers_its_servos(scene, limb):
    """A limb cannot weigh less than the servos inside it.

    Survives CAD revisions, unlike a hard-coded total: whatever the geometry
    becomes this stays true, or the mass budget has silently regressed.
    """
    model = mujoco.MjModel.from_xml_path(str(_ROBOT_DIR / scene))
    total = 0.0
    floor = 0.0
    present = 0
    for body in _LIMBS[limb]:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
        if bid < 0:
            continue
        present += 1
        total += model.body_mass[bid]
        servo, count = ss.BODY_SERVO_COUNT[body]
        floor += servo.mass_kg * count
    if present == 0:
        pytest.skip(f"{limb} not present in {scene}")
    assert total >= floor, (
        f"{scene}: {limb} is {total*1000:.1f} g but contains "
        f"{floor*1000:.1f} g of servo alone")


@pytest.mark.skipif(ss.MEASURED_ROBOT_MASS_KG is None,
                    reason="weigh the assembled robot and set MEASURED_ROBOT_MASS_KG")
@pytest.mark.parametrize("scene", _SCENES)
def test_model_mass_matches_the_real_robot(scene):
    """The cheapest sim2real check there is: does the model weigh what the
    robot weighs? A light sim robot trains a policy that is too weak."""
    model = mujoco.MjModel.from_xml_path(str(_ROBOT_DIR / scene))
    total = float(model.body_mass.sum())
    measured = ss.MEASURED_ROBOT_MASS_KG
    assert total == pytest.approx(measured, rel=ss.MEASURED_MASS_TOLERANCE), (
        f"{scene}: model is {total*1000:.0f} g but the robot weighs "
        f"{measured*1000:.0f} g ({abs(total-measured)/measured*100:.1f}% off)")


@pytest.mark.parametrize("scene", _SCENES)
def test_total_mass_is_physically_plausible(scene):
    """Catches a retarget that silently half-applied."""
    model = mujoco.MjModel.from_xml_path(str(_ROBOT_DIR / scene))
    total = model.body_mass.sum()
    servo_total = sum(s.mass_kg * n for s, n in ss.BODY_SERVO_COUNT.values())
    assert total > servo_total, (
        f"{scene}: total {total*1000:.0f} g <= servo mass {servo_total*1000:.0f} g")
    assert 1.0 < total < 2.0, (
        f"{scene}: total mass {total*1000:.0f} g is outside the plausible band for "
        "this build (expected ~1.29 kg); either the retarget regressed or the CAD "
        "changed enough that the torque analysis needs redoing")


@pytest.mark.parametrize("scene", _SCENES)
def test_inertia_tensors_physically_valid(scene):
    """Principal moments must satisfy the triangle inequality.

    MuJoCo checks positive-definiteness but not this. A tensor that violates it
    describes no real rigid body, and the usual cause is a bad CAD export or a
    hand-scaled inertia -- both live risks while geometry is in flux.
    """
    model = mujoco.MjModel.from_xml_path(str(_ROBOT_DIR / scene))
    for bid in range(1, model.nbody):
        if model.body_mass[bid] <= 0:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
        i1, i2, i3 = sorted(model.body_inertia[bid])
        assert i1 > 0, f"{scene}: body '{name}' has a non-positive principal moment"
        assert i1 + i2 >= i3 * (1 - 1e-6), (
            f"{scene}: body '{name}' violates the inertia triangle inequality "
            f"({i1:.3e} + {i2:.3e} < {i3:.3e}) -- not a physical rigid body")


@pytest.mark.parametrize("scene", _SCENES)
def test_jaw_is_not_an_rl_joint(scene):
    """The jaw servo must stay out of the action space.

    It is the 15th servo but the runtime drives it. Promoting it to an RL joint
    would make the action space 15-wide and break the 61D observation contract
    that lets walk / stand / trick policies hot-swap.
    """
    model = mujoco.MjModel.from_xml_path(str(_ROBOT_DIR / scene))
    assert model.nu == 14, f"{scene}: {model.nu} actuators, expected 14"
    names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
             for a in range(model.nu)}
    assert not any("jaw" in n for n in names), f"{scene}: jaw is actuated: {names}"
    assert names == set(ss.BIG_JOINTS) | set(ss.SMALL_JOINTS)


def test_deployment_is_gated_while_retarget_incomplete():
    """`assert_deployable()` is the thing standing between an unfitted actuator
    model and the real robot. It must actually raise."""
    if ss.RETARGET_COMPLETE:
        ss.assert_deployable()  # must not raise
    else:
        with pytest.raises(RuntimeError, match="retarget is incomplete"):
            ss.assert_deployable()
        assert ss.RETARGET_BLOCKERS, "incomplete retarget must list its blockers"


@pytest.mark.skipif(not ss.RETARGET_COMPLETE,
                    reason="BAM still models XL330; see RETARGET_BLOCKERS")
def test_bam_motors_match_the_servo_table():
    """Once the retarget is declared done, the actuator model must really be
    the servos in the table -- not XL330 with a flag flipped."""
    from mjlab_microduck.robot import microduck_constants as c

    motor = c._BAM_ACTUATOR_KWARGS["motor_name"]
    assert "xl330" not in motor, (
        f"RETARGET_COMPLETE is True but BAM still uses '{motor}'")
    lo, hi = c._BAM_ACTUATOR_KWARGS["vin_range"]
    big = ss.ST3215_HS
    assert big.voltage_min <= lo and hi <= big.voltage_max, (
        f"vin_range ({lo}, {hi}) outside the ST3215-HS rail "
        f"({big.voltage_min}, {big.voltage_max})")


@pytest.mark.xfail(
    not ss.RETARGET_COMPLETE, strict=True,
    reason="Known gap: joint_pos obs noise (+/-0.001 rad) is ~5x finer than the "
           "SCS0009's 0.0051 rad encoder step, so head joints train on position "
           "data the robot cannot produce. Needs per-joint noise.")
def test_joint_pos_noise_is_at_least_encoder_quantization():
    """Observation noise must not be finer than the encoder's step.

    AGENTS.md's rule about tracking stds has a hardware twin: if training shows
    the policy joint angles cleaner than the servo can report, it learns to
    depend on precision that does not exist on the robot.
    """
    from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
        make_microduck_velocity_env_cfg,
    )

    cfg = make_microduck_velocity_env_cfg()
    noise = cfg.observations["actor"].terms["joint_pos"].noise
    amplitude = max(abs(noise.n_min), abs(noise.n_max))
    worst = max(s.step_rad for s in ss.SERVO_FOR_JOINT.values())
    assert amplitude >= worst / 2, (
        f"joint_pos noise is +/-{amplitude:.5f} rad but the coarsest servo "
        f"quantizes at {worst:.5f} rad (half-step {worst/2:.5f})")

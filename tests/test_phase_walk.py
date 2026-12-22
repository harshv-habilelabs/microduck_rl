"""Phase-walk task (docs/phase_walk.md): cfg invariants, the phase rule, the baked
reference table and the reward functions."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from mjlab_microduck import motors
import torch

from mjlab_microduck.phase_walk import reference as ref
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks import microduck_phase_walk_env_cfg as pw
from mjlab_microduck.tasks import microduck_velocity_env_cfg as vel

DT = 0.02
PERIOD = ref.GAIT_PERIOD_S
TICKS = 35 * 20  # 40 gait cycles
SPEED_TOP = (0.025, 0.05)  # speed key of the fastest row, m/s: kinematic, stride 20 mm / 0.6 s stance (1.0 s pose-G waddle, 2026-12-22)


# --------------------------------------------------------------------------- cfg

def test_actor_obs_is_base_layout_plus_phase():
    base, cfg = vel.make_microduck_velocity_env_cfg(), pw.make_microduck_phase_walk_env_cfg()
    for group in ("actor", "critic"):
        b, p = base.observations[group].terms, cfg.observations[group].terms
        assert list(p)[:-1] == list(b) and list(p)[-1] == "gait_phase"
        for name in b:
            assert p[name].func is b[name].func, name
            assert getattr(p[name], "noise", None) == getattr(b[name], "noise", None), name
        assert p["gait_phase"].func is mdp.phase_walk_obs
    assert list(base.observations["actor"].terms) == ["base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions", "command"]


def test_reward_set_and_signs():
    cfg = pw.make_microduck_phase_walk_env_cfg()
    assert set(cfg.rewards) == set(pw.REWARD_WEIGHTS) == {
        "track_linear_velocity", "track_angular_velocity", "alive", "imitation", "contact_match",
        "head_home", "neck_span", "action_rate_l2", "dof_pos_limits", "foot_slip", "self_collisions"}
    for removed in ("air_time", "foot_clearance", "foot_swing_height", "single_support", "swing_peak",
                    "angular_momentum", "pose"):
        assert removed not in cfg.rewards
    positive = ("track_linear_velocity", "track_angular_velocity", "alive", "imitation", "contact_match", "head_home")
    for name, term in cfg.rewards.items():
        assert term.weight == pw.REWARD_WEIGHTS[name]
        assert (term.weight > 0) == (name in positive), name  # costs here all return >= 0
    # every positive term is bounded by 1 x weight, and none can out-earn linear velocity tracking
    lin = cfg.rewards["track_linear_velocity"].weight
    assert all(cfg.rewards[n].weight < lin for n in positive if n != "track_linear_velocity")
    assert cfg.rewards["track_linear_velocity"].func is mdp.track_lin_vel_xy_ema
    assert cfg.rewards["track_angular_velocity"].func is mdp.track_yaw_vel_ema
    assert cfg.rewards["imitation"].func is mdp.phase_walk_imitation
    assert cfg.rewards["contact_match"].func is mdp.phase_walk_contact
    assert cfg.rewards["contact_match"].params["sensor_name"] == "feet_ground_contact"
    # the neck is free for balance: no HOME pull on it, only a wall outside HOME +-15 deg
    assert cfg.rewards["head_home"].func is mdp.head_servos_home
    assert not any("neck" in p for p in cfg.rewards["head_home"].params.get("joint_patterns", ()))
    assert cfg.rewards["neck_span"].func is mdp.joint_outside_band_l1
    assert cfg.rewards["neck_span"].params["half_width"] == pytest.approx(0.26)
    assert cfg.rewards["neck_span"].params["asset_cfg"].joint_names == ("neck_pitch",)
    # standing under a 0.2 m/s command keeps < 5 % of the speed term
    assert math.exp(-0.2**2 / cfg.rewards["track_linear_velocity"].params["std"] ** 2) < 0.05


def test_bringup_conditions():
    cfg = pw.make_microduck_phase_walk_env_cfg()
    assert "push_robot" not in cfg.events
    assert "phase_walk_reset_phase" in cfg.events and cfg.events["phase_walk_reset_phase"].mode == "reset"
    tw = cfg.commands["twist"]
    assert tw.ranges.lin_vel_x == (0.0, round(ref.load_reference().speeds[-1], 4))  # up to the table's fastest row
    for r in (tw.ranges.lin_vel_y, tw.ranges.ang_vel_z):
        assert r[0] < 0 < r[1] and r[1] <= 0.05  # alive but tiny
    assert tw.rel_forward_envs == 0.0 and tw.rel_turn_in_place_envs == 0.0
    assert tw.rel_standing_envs == pw.STANDING_FRACTION > 0  # exact-zero command is sampled
    assert not cfg.curriculum, "bring-up has no clock-driven curriculum"
    assert set(cfg.commands) == {"twist"}  # no head / body pose command: the head holds HOME
    assert cfg.events["randomize_com"].params["ranges"] == (-pw.BRINGUP_COM_RANGE, pw.BRINGUP_COM_RANGE)
    assert not any((pw.ENABLE_PUSHES, pw.ENABLE_LATERAL_YAW_COMMANDS, pw.ENABLE_BACKWARD_COMMANDS,
                    pw.ENABLE_FULL_COM_DR))
    assert cfg.rewards["action_rate_l2"].weight == -0.5


def test_runner_cfg_is_its_own_experiment():
    assert pw.MicroduckPhaseWalkRlCfg.experiment_name == "phase_walk"
    assert vel.MicroduckRlCfg.experiment_name == "velocity"


def test_tasks_registered_and_base_task_unchanged():
    import mjlab_microduck.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    bl = load_env_cfg(_PHASE_AB[0][0])
    assert list(bl.observations["actor"].terms)[-1] == "gait_phase"
    assert load_rl_cfg(_PHASE_AB[0][0]).experiment_name == "phase_walk_nobatt"
    assert bl.observations["actor"].terms["joint_pos"].func is mdp.joint_pos_rel_backlash
    base = vel.make_microduck_velocity_env_cfg()  # the shared walking base
    assert "gait_phase" not in base.observations["actor"].terms
    assert "push_robot" in base.events and "action_rate_weight" in base.curriculum
    assert {"air_time", "pose", "single_support", "swing_peak"} <= set(base.rewards)
    assert not {"imitation", "contact_match", "alive"} & set(base.rewards)
    assert base.commands["twist"].ranges.lin_vel_x == (-0.4, 0.4)


# ------------------------------------------------------------------- LightDR A/B

_PHASE_AB = (
    ("Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-NoBatt", "Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-NoBatt-LightDR"),
)
# What the A/B is about; the baseline numbers are pinned so a change to either side shows up here.
_BASELINE_EVENT_RANGES = {
    ("foot_friction", "ranges"): (0.6, 1.3),
    ("randomize_com", "ranges"): (-0.005, 0.005),
    ("randomize_head_com", "ranges"): (-0.005, 0.005),
    ("randomize_motor_gains", "kp_range"): (0.85, 1.15),
    ("randomize_mass_inertia", "alpha_range"): (math.log(0.9) / 2, math.log(1.2) / 2),
    ("randomize_head_mass", "alpha_range"): (math.log(0.8) / 2, math.log(1.3) / 2),
    ("randomize_leg_mass", "alpha_range"): (math.log(0.95) / 2, math.log(1.08) / 2),
    ("randomize_joint_friction", "scale_range"): (0.8, 1.25),
    ("randomize_armature", "ranges"): (0.85, 1.2),
}
_BASELINE_VIN = [((11.8, 12.2), (0.0, 0.2)), ((5.8, 6.2), None)]  # legs + neck_pitch, head


def _is_half(light, base):
    """Same centre, exactly half the width."""
    return (light[0] + light[1] == pytest.approx(base[0] + base[1], abs=1e-12)
            and light[1] - light[0] == pytest.approx(0.5 * (base[1] - base[0]), rel=1e-12)
            and base[1] > base[0])


def _load_ab(pair):
    import mjlab_microduck.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg

    return load_env_cfg(pair[0]), load_env_cfg(pair[1])


def test_light_dr_tasks_registered_with_their_own_experiment():
    import dataclasses

    import mjlab_microduck.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks, load_rl_cfg

    for base_id, light_id in _PHASE_AB:
        assert light_id in list_tasks()
        base, light = load_rl_cfg(base_id), load_rl_cfg(light_id)
        assert (base.experiment_name, light.experiment_name) == ("phase_walk_nobatt", "phase_walk_nobatt_lightdr")
        differing = {f.name for f in dataclasses.fields(base) if getattr(base, f.name) != getattr(light, f.name)}
        assert differing == {"experiment_name", "run_name"}  # same PPO, networks, schedule
    assert pw.LIGHT_DR_SCALE == 0.5


@pytest.mark.parametrize("pair", _PHASE_AB, ids=("backlash",))
def test_light_dr_differs_from_phase_only_in_the_listed_dr_ranges(pair):
    import dataclasses
    from copy import deepcopy

    base, light = _load_ab(pair)

    # Untouched sections, compared whole.
    for section in ("rewards", "commands", "curriculum", "terminations", "actions", "sim", "decimation",
                    "episode_length_s", "metrics", "seed", "scale_rewards_by_dt"):
        assert getattr(light, section) == getattr(base, section), section
    assert light.observations["critic"] == base.observations["critic"]

    # Events: same terms in the same order; only the listed (event, param) pairs differ.
    assert list(light.events) == list(base.events)
    changed = {ev for ev in base.events if light.events[ev] != base.events[ev]}
    assert changed == {ev for ev, _ in pw.LIGHT_DR_EVENT_RANGES} | {"reset_base"}
    assert set(pw.LIGHT_DR_EVENT_RANGES) == set(_BASELINE_EVENT_RANGES)
    for (ev, key), expected in _BASELINE_EVENT_RANGES.items():
        b, l = base.events[ev], light.events[ev]
        assert b.params[key] == pytest.approx(expected, abs=1e-12), (ev, key)
        assert _is_half(l.params[key], b.params[key]), (ev, key, l.params[key])
        assert dataclasses.replace(l, params={**l.params, key: b.params[key]}) == b, ev  # nothing else in the term
    # Spawn height: the drop above HOME is halved from the nominal (lower) end; x / y / yaw untouched.
    bz, lz = base.events["reset_base"].params["pose_range"]["z"], light.events["reset_base"].params["pose_range"]["z"]
    assert lz[0] == bz[0] and lz[1] - lz[0] == pytest.approx(0.5 * (bz[1] - bz[0]), rel=1e-9) and bz[1] > bz[0]
    restored = deepcopy(light.events["reset_base"])
    restored.params["pose_range"]["z"] = bz
    assert restored == base.events["reset_base"]

    # Actor obs: only the IMU mounting-error maximum; noise and delays are the real sensing path.
    bt, lt = base.observations["actor"].terms, light.observations["actor"].terms
    assert list(lt) == list(bt)
    assert {n for n in bt if lt[n] != bt[n]} == set(pw.LIGHT_DR_IMU_TERMS)
    for name in bt:
        assert lt[name].noise == bt[name].noise, name
        for attr in ("delay_min_lag", "delay_max_lag", "delay_update_period"):
            assert getattr(lt[name], attr) == getattr(bt[name], attr), (name, attr)
    for name in pw.LIGHT_DR_IMU_TERMS:
        assert bt[name].params["max_angle_deg"] == 6.0 and lt[name].params["max_angle_deg"] == 3.0
        assert dataclasses.replace(lt[name], params=bt[name].params) == bt[name]
    assert bt["joint_pos"].noise.n_max == 0.0026 and bt["base_ang_vel"].noise.n_max == 0.03

    # Robot: only the supply-voltage ranges of the two servo groups. Command delay unchanged.
    b_robot, l_robot = base.scene.entities["robot"], light.scene.entities["robot"]
    b_acts, l_acts = b_robot.articulation.actuators, l_robot.articulation.actuators
    assert len(b_acts) == len(l_acts) == len(_BASELINE_VIN)
    for b, l, (vin, drop) in zip(b_acts, l_acts, _BASELINE_VIN):
        assert type(l) is type(b)
        assert (b.vin_range, b.vin_drop_gain_range) == (vin, drop)
        assert _is_half(l.vin_range, vin)
        assert (l.vin_drop_gain_range is None) if drop is None else _is_half(l.vin_drop_gain_range, drop)
        assert (l.delay_min_lag, l.delay_max_lag) == (b.delay_min_lag, b.delay_max_lag) == (motors.DELAY_MIN_LAG, motors.DELAY_MAX_LAG)
        differing = {k for k, v in vars(b).items() if vars(l)[k] != v}
        assert differing <= set(pw.LIGHT_DR_ACTUATOR_RANGES), differing
    restored = deepcopy(l_robot)
    for r, b in zip(restored.articulation.actuators, b_acts):
        r.vin_range, r.vin_drop_gain_range = b.vin_range, b.vin_drop_gain_range
    assert restored == b_robot
    assert set(light.scene.entities) == set(base.scene.entities) == {"robot"}
    for f in dataclasses.fields(base.scene):  # terrain.spec_fn is a fresh lambda per build
        if f.name not in ("entities", "terrain"):
            assert getattr(light.scene, f.name) == getattr(base.scene, f.name), f.name
    assert dataclasses.replace(light.scene.terrain, spec_fn=None) == dataclasses.replace(base.scene.terrain, spec_fn=None)


def test_light_dr_leaves_the_shared_robot_cfgs_and_the_phase_cfg_alone():
    from mjlab_microduck.robot import microduck_constants as mc

    for robot in (mc.MICRODUCK_WALK_NOBATT_ROBOT_CFG, mc.MICRODUCK_WALK_BACKLASH_NOBATT_ROBOT_CFG):
        assert [(a.vin_range, a.vin_drop_gain_range) for a in robot.articulation.actuators] == _BASELINE_VIN
    light = pw.make_microduck_phase_walk_env_cfg(light_dr=True)
    again = pw.make_microduck_phase_walk_env_cfg()
    assert again.events["foot_friction"].params["ranges"] == (0.6, 1.3)
    assert light.events["foot_friction"].params["ranges"] == pytest.approx((0.775, 1.125))
    assert again.observations["actor"].terms["projected_gravity"].params["max_angle_deg"] == 6.0
    assert vel.make_microduck_velocity_env_cfg().events["encoder_bias"].params["bias_range"] == (-0.015, 0.015)
    assert again.events["encoder_bias"].params["bias_range"] == light.events["encoder_bias"].params["bias_range"] == (-0.04, 0.04)


# ------------------------------------------------------------------ phase rule

def _env(cmd, n=None, ticks=0, phase0=None):
    cmd = torch.tensor(cmd, dtype=torch.float32)
    n = cmd.shape[0]
    env = SimpleNamespace(
        scene={}, command_manager=SimpleNamespace(get_command=lambda name: cmd),
        num_envs=n, device="cpu", step_dt=DT, episode_length_buf=torch.full((n,), ticks, dtype=torch.long),
    )
    if phase0 is not None:
        mdp._pw_state(env)["phase0"][:] = torch.as_tensor(phase0, dtype=torch.float32)
    return env


def test_phase_rule_constants():
    assert ref.GAIT_PERIOD_S == 1.00 and ref.CONTROL_DT == DT  # 50 control ticks per cycle (user's ~1 s rhythm)
    assert ref.phase_at(0) == 0.0
    assert abs(float(ref.phase_at(1)) - DT / 1.00) < 1e-12
    assert abs(float(ref.phase_at(50))) < 1e-9 or abs(float(ref.phase_at(50)) - 1) < 1e-9  # 50 ticks = 1 cycle
    assert pw.VEL_TAU_S == ref.GAIT_PERIOD_S  # the velocity terms average over one gait cycle


def test_phase_obs_numpy_rule():
    o = ref.phase_obs([0.2, 0.0, 0.0], 0.25)
    assert np.allclose(o, [1.0, 0.0], atol=1e-6)
    assert np.all(ref.phase_obs([0.0, 0.0, 0.0], 0.25) == 0.0)  # exact-zero command
    assert np.any(ref.phase_obs([0.0, 0.0, 0.01], 0.25) != 0.0)  # any non-zero component walks


def test_torch_phase_matches_numpy_rule():
    cmd = [[0.2, 0, 0], [0.0, 0, 0], [0.0, 0.02, 0], [0.1, 0, 0.05]]
    phase0 = [0.0, 0.3, 0.6, 0.9]
    for ticks in (0, 1, 7, 123):
        env = _env(cmd, ticks=ticks, phase0=phase0)
        want_phase = ref.phase_at(ticks, np.array(phase0))
        assert np.allclose(mdp.phase_walk_phase(env).numpy(), want_phase, atol=1e-5)
        assert np.allclose(mdp.phase_walk_obs(env).numpy(), ref.phase_obs(np.array(cmd), want_phase), atol=1e-5)
    assert torch.all(mdp.phase_walk_obs(env)[1] == 0)


def test_reset_draws_a_new_random_phase_per_env():
    env = _env([[0.2, 0, 0]] * 64, phase0=[0.0] * 64)
    mdp.phase_walk_reset_phase(env, torch.arange(0, 32))
    p = mdp._pw_state(env)["phase0"]
    assert torch.all(p[32:] == 0) and p[:32].std() > 0.15 and 0 <= p.min() and p.max() < 1


# ------------------------------------------------------------- reference table

ROBOTS = ("nobatt",)


def _cfg_home(robot):
    """14 joint angles (canonical order) of the robot cfg's HOME."""
    import re

    from mjlab_microduck.robot import microduck_constants as mc

    frame = {"nobatt": mc.NOBATT_G_FRAME}[robot]   # the phase task's default pose: pose G (2026-12-21)
    names = [f"left_{j}" for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]
    names += ["neck_pitch", "head_pitch", "head_yaw", "head_roll"]
    names += [f"right_{j}" for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]
    out = []
    for n in names:
        (v,) = [v for k, v in frame.joint_pos.items() if re.fullmatch(k, n)]
        out.append(v)
    return np.array(out)


def _walk_model():
    import mujoco

    from mjlab_microduck.phase_walk.scripted_gait import ROBOT_XML

    return mujoco.MjModel.from_xml_path(str(ROBOT_XML))


@pytest.mark.parametrize("robot", ROBOTS)
def test_reference_is_baked_about_the_robots_own_home(robot):
    t = ref.load_reference(robot)
    assert t.meta["robot"] == robot
    np.testing.assert_allclose(t.home, _cfg_home(robot), atol=1e-6)
    assert ref.REFERENCE_PATHS == {"nobatt": ref.REFERENCE_PATH}


@pytest.mark.parametrize("robot", ROBOTS)
def test_reference_is_mirror_symmetric_half_a_cycle_apart(robot):
    t = ref.load_reference(robot)
    K = t.num_bins
    assert K % 2 == 0 and t.joint_pos.shape == (len(t.speeds), K, 10)
    for arr in (t.joint_pos, t.action):
        mirrored = np.roll(ref.mirror_legs(arr), K // 2, axis=1)
        assert np.allclose(arr, mirrored, atol=2e-5)
    assert np.array_equal(t.stance, np.roll(t.stance[..., ::-1], K // 2, axis=1))


@pytest.mark.parametrize("robot", ROBOTS)
def test_reference_is_a_stepping_gait(robot):
    t = ref.load_reference(robot)
    assert t.speeds[0] == 0.0 and SPEED_TOP[0] < t.speeds[-1] < SPEED_TOP[1]
    swing = 1.0 - t.stance  # [S, K, 2]
    assert np.all((swing.mean(1) > 0.35) & (swing.mean(1) < 0.55))  # each foot swings ~45 % of the cycle
    assert np.all(swing.sum(-1) <= 1.0), "never both feet in the air"
    assert np.all(np.abs(t.joint_pos).max(axis=(1, 2)) > 0.2)  # real leg motion (0.33 rad on the 1.0 s pose-G waddle table)
    hip_roll = t.joint_pos[:, :, 1]  # the waddle: both hip rolls swing ~5 deg (the robot's own sway test amplitude)
    assert np.all((np.ptp(hip_roll, axis=1) / 2 > np.radians(4)) & (np.ptp(hip_roll, axis=1) / 2 < np.radians(6)))


@pytest.mark.parametrize("robot", ROBOTS)
def test_reference_stays_inside_the_joint_ranges_with_the_knee_bent_backward(robot):
    """Absolute reference (HOME + offsets) inside every leg joint's XML range with
    margin, and the knee never at or past straight: the knee point stays behind the
    hip-ankle line all along the cycle (backward knees, as HOME)."""
    from mjlab_microduck.phase_walk.scripted_gait import KNEE_MARGIN, ScriptedGait

    t = ref.load_reference(robot)
    m = _walk_model()
    legs = [f"{s}_{j}" for s in ("left", "right") for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]
    rng = np.array([m.jnt_range[m.joint(n).id] for n in legs])  # [10, 2]
    home = t.home[list(ref.LEG_IDS)]
    # targets: the IK's margin; joints reached (measured): overshoot the capped targets by < 0.02 rad
    for arr, margin in ((t.action, KNEE_MARGIN), (t.joint_pos, 0.03)):
        q = home + arr
        assert np.all(q >= rng[:, 0] + margin - 1e-6) and np.all(q <= rng[:, 1] - margin + 1e-6)
    straight = home[3] - ScriptedGait.from_model(t.home).bend0  # left knee angle of the straight leg
    for arr in (t.joint_pos, t.action):
        # bent backward all along (>= 1.1 deg; late stance is near straight), right knee mirrored
        assert np.all(home[3] + arr[..., 3] > straight + 0.02)  # left knee + = back
        assert np.all(home[8] + arr[..., 8] < -(straight + 0.02))


@pytest.mark.parametrize("robot", ROBOTS)
def test_gait_ik_is_the_backward_knee_branch_about_home(robot):
    """ScriptedGait.ik (the source of the reference): zero offsets at HOME; an exact
    inverse (FK of its joint offsets puts the ankle where asked, sole still flat);
    knee point behind the hip-ankle line; knee never past its upper limit - KNEE_MARGIN."""
    import mujoco

    from mjlab_microduck.phase_walk.scripted_gait import KNEE_MARGIN, ScriptedGait

    home = _cfg_home(robot)
    g = ScriptedGait.from_model(home)
    assert np.allclose(g.ik(0.0, 0.0), 0.0, atol=1e-9)
    assert g.bend0 == pytest.approx(0.9227, abs=np.radians(0.5))  # pose G: 52.9 deg backward bend (the friend pose's was 30)
    m = _walk_model()
    d = mujoco.MjData(m)
    adr = {n: m.jnt_qposadr[m.joint(n).id] for n in ("left_hip_pitch", "left_knee", "left_ankle")}
    knee_hi = m.jnt_range[m.joint("left_knee").id][1]

    def fk(dal, dab):
        d.qpos[:] = 0
        d.qpos[3] = 1
        for n, q in zip(("left_hip_pitch", "left_knee", "left_ankle"), (home[2] + dal, home[3] - (dab - dal), home[4] - dab)):
            d.qpos[adr[n]] = q
        mujoco.mj_kinematics(m, d)
        an = lambda n: d.xanchor[m.joint(n).id][[0, 2]].copy()  # noqa: E731
        return an("left_hip_pitch"), an("left_knee"), an("left_ankle"), d.xmat[m.body("ankle_left").id].reshape(3, 3).copy(), d.qpos[adr["left_knee"]]

    hip0, _, ank0, R0, _ = fk(0.0, 0.0)
    for dx in (-0.03, -0.015, 0.0, 0.015, 0.03):
        for dz in (-0.002, 0.0, 0.004, 0.008):
            hip, knee, ank, R, qk = fk(*g.ik(dx, dz))
            reach = np.linalg.norm(ank0 + [dx, dz] - hip0)
            if g.r_min + 1e-4 < reach < g.r_max - 1e-4:  # reachable: exact
                np.testing.assert_allclose(ank - ank0, [dx, dz], atol=1e-6)
            np.testing.assert_allclose(R, R0, atol=1e-6)  # foot orientation unchanged (flat)
            u, v = ank - hip, knee - hip
            assert u[0] * v[1] - u[1] * v[0] < 0, (dx, dz)  # knee point behind (-x, +x = forward) the hip-ankle line
            assert qk <= knee_hi - KNEE_MARGIN + 1e-6
    # a lift the knee cannot make is cut at the cap, not passed through it (60 mm:
    # with the measured knee stop, 2026-12-20, 30 mm is reachable)
    _, _, _, _, qk = fk(*g.ik(0.0, 0.06))
    assert qk == pytest.approx(knee_hi - KNEE_MARGIN, abs=1e-6)


def test_reference_lookup_zero_command_is_home_and_both_feet_down():
    t = ref.load_reference()
    q, st, a = t.lookup(np.array([[0.0, 0, 0], [0.2, 0, 0]]), np.array([0.3, 0.3]))
    assert np.all(q[0] == 0) and np.all(a[0] == 0) and np.all(st[0])
    assert np.abs(q[1]).max() > 0.1
    env = _env([[0.0, 0, 0], [0.2, 0, 0]], ticks=5, phase0=[0.1, 0.1])
    tq, tst, ta = mdp.phase_walk_reference(env)
    nq, nst, na = t.lookup(np.array([[0.0, 0, 0], [0.2, 0, 0]]), mdp.phase_walk_phase(env).numpy())
    assert np.allclose(tq.numpy(), nq, atol=1e-4) and np.allclose(ta.numpy(), na, atol=1e-4)
    assert np.array_equal(tst.numpy(), nst)


# --------------------------------------------------------------- contact match

def _contact_rate(found_fn, cmd=(0.2, 0.0, 0.0), phase0=0.0):
    """Mean phase_walk_contact over 40 cycles; found_fn(tick, ref_stance[2]) -> [L, R] contact."""
    env = _env([list(cmd)], phase0=[phase0])
    env.scene["feet"] = SimpleNamespace(data=SimpleNamespace(found=torch.ones(1, 2, dtype=torch.long)))
    tot = 0.0
    for k in range(1, TICKS + 1):
        env.episode_length_buf[:] = k
        _, stance, _ = mdp.phase_walk_reference(env)
        env.scene["feet"].data.found = torch.tensor([found_fn(k, stance[0].tolist())], dtype=torch.long)
        tot += mdp.phase_walk_contact(env, sensor_name="feet").item()
    return tot / TICKS


def test_contact_match_pays_the_reference_schedule():
    r = _contact_rate(lambda k, st: [int(st[0]), int(st[1])], phase0=0.37)
    assert 0.9 < r < 1.1


def test_contact_match_pays_nothing_for_cheap_behaviours():
    stand = _contact_rate(lambda k, st: [1, 1])
    # run-4 exploit: left foot planted, right foot flicked at 9 Hz (in the air 3 ticks of ~5.5)
    flick = _contact_rate(lambda k, st: [1, 0 if (k * DT * 9.0) % 1.0 < 0.5 else 1])
    # shuffle: both feet leave the ground together for one tick, 5 times a second
    shuffle = _contact_rate(lambda k, st: [0, 0] if k % 10 == 0 else [1, 1])
    # the right rhythm, half a cycle late
    late = _contact_rate(lambda k, st: [int(st[1]), int(st[0])])
    assert stand == 0.0
    assert abs(flick) < 0.1 and abs(shuffle) < 0.1
    assert late < -0.5
    # one foot stepping on schedule, the other planted: half pay (a learning gradient)
    assert 0.4 < _contact_rate(lambda k, st: [int(st[0]), 1]) < 0.6


def test_contact_match_charges_steps_under_the_zero_command():
    assert _contact_rate(lambda k, st: [1, 1], cmd=(0, 0, 0)) == 0.0
    assert _contact_rate(lambda k, st: [1, k % 2], cmd=(0, 0, 0)) < -0.4


# ------------------------------------------------------------------- imitation

def _robot(q_legs, home="nobatt", shift=0.0):
    names = [f"{s}_{j}" for s in ("left",) for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]
    names += ["neck_pitch", "head_pitch", "head_yaw", "head_roll"]
    names += [f"right_{j}" for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]
    q = torch.zeros(q_legs.shape[0], 14)
    q[:, [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]] = q_legs
    default = torch.as_tensor(_cfg_home(home), dtype=torch.float32).expand_as(q).clone() + shift
    return SimpleNamespace(joint_names=names, data=SimpleNamespace(joint_pos=q + default, default_joint_pos=default))


def test_imitation_is_one_on_the_reference_and_low_at_home_while_walking():
    env = _env([[0.2, 0, 0], [0.2, 0, 0], [0.0, 0, 0]], ticks=4, phase0=[0.2, 0.2, 0.2])
    q_ref, _, _ = mdp.phase_walk_reference(env)
    q = q_ref.clone()
    q[1] = 0.0  # HOME under a walk command
    env.scene["robot"] = _robot(q)
    r = mdp.phase_walk_imitation(env, std=pw.IMITATION_STD, std_coarse=pw.IMITATION_STD_COARSE)
    assert abs(r[0].item() - 1) < 1e-5 and abs(r[2].item() - 1) < 1e-5  # zero command: HOME is the target
    # Standing at HOME under a walk command still scores 0.62 at this phase with the coarse
    # kernel on the current (0.50 s, hand-searched) table: measured here 2026-12-20, pinned so
    # a change shows up. The reference is replaced in step 5 (after calibration).
    assert 0.02 < r[1].item() < 0.7
    assert mdp.phase_walk_imitation(env, std=pw.IMITATION_STD)[1].item() < r[1].item()


def test_imitation_refuses_a_table_baked_about_another_home():
    env = _env([[0.2, 0, 0]], ticks=4, phase0=[0.2])
    env.scene["robot"] = _robot(torch.zeros(1, 10), shift=0.05)  # a robot cfg whose HOME moved after the bake
    with pytest.raises(AssertionError, match="another HOME"):
        mdp.phase_walk_imitation(env, std=pw.IMITATION_STD)
    env = _env([[0.2, 0, 0]], ticks=4, phase0=[0.2])
    env.scene["robot"] = _robot(torch.zeros(1, 10), home="nobatt")
    q_ref, _, _ = mdp.phase_walk_reference(env, reference="nobatt")
    env.scene["robot"] = _robot(q_ref, home="nobatt")
    assert mdp.phase_walk_imitation(env, std=pw.IMITATION_STD, reference="nobatt").item() == pytest.approx(1.0, abs=1e-5)


# ------------------------------------------------------- averaged lin-vel term

def test_lin_vel_ema_lets_sway_cancel_and_resets():
    env = _env([[0.2, 0, 0], [0.2, 0, 0]])
    data = SimpleNamespace(root_link_lin_vel_b=torch.zeros(2, 3))
    env.scene["robot"] = SimpleNamespace(data=data)
    term = mdp.track_lin_vel_xy_ema(None, env)
    kw = dict(std=0.1, command_name="twist", tau_s=PERIOD)
    out = []
    for k in range(400):
        sway = 0.15 * math.sin(2 * math.pi * k * DT / PERIOD)
        bob = 0.1 * math.sin(4 * math.pi * k * DT / PERIOD)
        data.root_link_lin_vel_b = torch.tensor([[0.2, sway, bob], [0.0, 0.0, 0.0]])
        out.append(term(env, **kw))
    out = torch.stack(out)[100:].mean(0)
    stock = np.mean([math.exp(-((0.15 * math.sin(2 * math.pi * k * DT / PERIOD)) ** 2
                               + (0.1 * math.sin(4 * math.pi * k * DT / PERIOD)) ** 2) / 0.1**2) for k in range(400)])
    assert out[0] > 0.9 and stock < 0.55  # a perfect-on-average walk keeps the term; the stock form loses half
    assert out[1] < 0.03  # standing still under a 0.2 m/s command
    # reset: the average restarts from the current velocity, not from the old one
    term.reset(torch.tensor([0]))
    data.root_link_lin_vel_b = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    assert term(env, **kw)[0] < 0.03
    assert torch.all(term._ema[0] == 0)


# ------------------------------------------------------ built env (slow, CPU)

@pytest.mark.parametrize("task", ["Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-NoBatt",
                                  "Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-NoBatt-LightDR"])
def test_env_builds_53d_and_steps(task):
    import mjlab_microduck.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg(task)
    cfg.scene.num_envs = 4
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        obs, _ = env.reset(seed=1)
        om = env.observation_manager
        dims = dict(zip(om.active_terms["actor"], [d[0] for d in om.group_obs_term_dim["actor"]]))
        assert obs["actor"].shape == (4, 53) and sum(dims.values()) == 53
        assert list(dims.values())[:-1] == [3, 3, 14, 14, 14, 3] and dims["gait_phase"] == 2
        tw = env.command_manager.get_term("twist")
        for k in range(5):
            tw.vel_command_b[:] = torch.tensor([[0.2, 0, 0], [0.2, 0, 0], [0, 0, 0], [0, 0, 0]])
            obs, rew, *_ = env.step(torch.zeros(4, 14))
            assert torch.isfinite(obs["actor"]).all() and torch.isfinite(rew).all()
        tw.vel_command_b[:] = torch.tensor([[0.2, 0, 0], [0.2, 0, 0], [0, 0, 0], [0, 0, 0]])
        o = env.observation_manager.compute()["actor"]
        # a standing env (rel_standing_envs) reads the exact-zero twist in its observation, whatever
        # vel_command_b holds; the phase input follows the twist the policy sees
        walking = (o[:, 48:51].abs().amax(dim=1) > 1e-3).float()
        assert walking[0] == 1 and torch.all(walking[2:] == 0)
        assert torch.allclose(o[:, 51:].norm(dim=1), walking, atol=1e-5)
        assert torch.allclose(o[0, 48:51], tw.vel_command_b[0], atol=1e-6)  # first 51 keep their layout
        # The ranges the managers and actuators actually hold (they copy the cfg at construction).
        light = task.endswith("-LightDR")
        em = env.event_manager
        assert em.get_term_cfg("foot_friction").params["ranges"] == pytest.approx((0.775, 1.125) if light else (0.6, 1.3))
        # +-0.04 in both twins: servo zero calibration, not narrowed by LightDR.
        assert em.get_term_cfg("encoder_bias").params["bias_range"] == pytest.approx((-0.04, 0.04))
        legs = env.scene["robot"].actuators[0]
        lo, hi = motors.ST3215_VIN_RANGE   # the tether, measured (12.1 V); LightDR: half the width
        if light:
            c, w = (lo + hi) / 2, (hi - lo) / 4
            lo, hi = c - w, c + w
        assert legs.cfg.vin_range == pytest.approx((lo, hi)) and bool(((legs.vin_tensor >= lo) & (legs.vin_tensor <= hi)).all())
        assert (legs.cfg.delay_min_lag, legs.cfg.delay_max_lag) == (motors.DELAY_MIN_LAG, motors.DELAY_MAX_LAG)
    finally:
        env.close()


def test_yaw_ema_lets_gait_wobble_cancel_and_resets():
    env = _env([[0.2, 0, 0.0], [0.2, 0, 0.5]])
    data = SimpleNamespace(root_link_ang_vel_b=torch.zeros(2, 3))
    env.scene["robot"] = SimpleNamespace(data=data)
    term = mdp.track_yaw_vel_ema(None, env)
    kw = dict(std=pw.YAW_VEL_STD, command_name="twist", tau_s=PERIOD)
    out = []
    for k in range(400):
        data.root_link_ang_vel_b = torch.tensor([[0, 0, 0.8 * math.sin(2 * math.pi * k * DT / PERIOD)], [0.0, 0.0, 0.0]])
        out.append(term(env, **kw))
    out = torch.stack(out)[100:].mean(0)
    assert out[0] > 0.85  # zero-mean wobble at the gait frequency keeps the term
    assert out[1] < 0.15  # not turning under a 0.5 rad/s command does not
    data.root_link_ang_vel_b = torch.tensor([[0.0, 0.0, 0.5], [0.0, 0.0, 0.5]])
    term.reset(torch.tensor([1]))
    assert term(env, **kw)[1] > 0.99

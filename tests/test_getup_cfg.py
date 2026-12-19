"""Get-up task (tasks/microduck_getup_env_cfg.py): cfg invariants + a CPU build/step."""
import math

import mujoco
import pytest
import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg
from mjlab_microduck.robot import microduck_constants as mc
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks import microduck_getup_env_cfg as gu

TASKS = (
    "Mjlab-GetUp-Flat-MicroDuck",
    "Mjlab-GetUp-Flat-MicroDuck-LightDR",
    "Mjlab-GetUp-Flat-Backlash-MicroDuck",
    "Mjlab-GetUp-Flat-Backlash-MicroDuck-LightDR",
)
NOBATT_TASKS = (
    "Mjlab-GetUp-Flat-MicroDuck-NoBatt",
    "Mjlab-GetUp-Flat-MicroDuck-NoBatt-LightDR",
    "Mjlab-GetUp-Flat-Backlash-MicroDuck-NoBatt",
    "Mjlab-GetUp-Flat-Backlash-MicroDuck-NoBatt-LightDR",
)
# Measured spawn needs (docs/getup.md): face-down, face-up, side incl. joint + tilt
# noise; random joints on a lying start; random orientation + random joints.
NEEDS = {
    False: {"face_down": 0.074, "face_up": 0.117, "side": 0.086, "joint_random": 0.141},
    True: {"face_down": 0.134, "face_up": 0.128, "side": 0.134, "joint_random": 0.206, "random": 0.213,
           "standing": mc.NOBATT_HOME_TRUNK_Z + 0.0115},
}


def test_registered_with_own_experiments():
    for t in TASKS:
        assert t in list_tasks()
    assert load_rl_cfg(TASKS[0]).experiment_name == "getup"
    assert load_rl_cfg(TASKS[1]).experiment_name == "getup_lightdr"
    assert load_rl_cfg(TASKS[0]).actor.distribution_cfg["init_std"] == 0.3
    for t in NOBATT_TASKS:
        assert t in list_tasks()
        assert load_rl_cfg(t).experiment_name == ("getup_nobatt_lightdr" if t.endswith("LightDR") else "getup_nobatt")
        assert load_rl_cfg(t).actor.distribution_cfg["init_std"] == 0.3


@pytest.mark.parametrize("task", NOBATT_TASKS)
def test_nobatt_robot_and_home(task):
    """No-battery model, GETUP_COLLISION, NOBATT HOME (backward knee), no-battery supply."""
    robot = load_env_cfg(task).scene.entities["robot"]
    backlash = "-Backlash-" in task
    assert robot.spec_fn is (mc.get_allcollisions_backlash_nobatt_spec if backlash else mc.get_allcollisions_nobatt_spec)
    assert robot.collisions == (mc.GETUP_COLLISION,)
    home = mc.NOBATT_BACKLASH_HOME_FRAME if backlash else mc.NOBATT_HOME_FRAME
    assert robot.init_state.joint_pos == home.joint_pos
    assert robot.init_state.joint_pos[r".*left_knee.*"] == mc.HOME_KNEE > 0.548  # bent backward
    leg = [a for a in robot.articulation.actuators if a.target_names_expr == (mc.motors.LEG_JOINTS_EXPR,)][0]
    if not task.endswith("LightDR"):
        assert leg.vin_range == mc.NOBATT_VIN_RANGE


def test_every_hull_is_named_and_collides_with_friction():
    """The collision bug: unnamed hulls were switched off by CollisionCfg."""
    for xml in (mc.MICRODUCK_ALLCOLLISIONS_XML, mc.MICRODUCK_ALLCOLLISIONS_BACKLASH_XML):
        spec = mujoco.MjSpec.from_file(str(xml))
        hulls = [g for g in spec.geoms if g.classname.name == "collision" or g.meshname.endswith("_hull")]
        assert len(hulls) >= 45
        assert all(g.name.endswith("_collision") for g in hulls), [g.meshname for g in hulls if not g.name]
        names = [g.name for g in hulls]
        assert len(names) == len(set(names))
    spec = mc.get_allcollisions_spec()
    mc.GETUP_COLLISION.edit_spec(spec)
    m = spec.compile()
    on = [i for i in range(m.ngeom) if m.geom_contype[i] and m.geom(i).name.endswith("_collision")]
    assert len(on) >= 45
    for i in on:
        foot = m.geom(i).name in ("left_foot_collision", "right_foot_collision")
        assert m.geom_condim[i] == 3 and m.geom_priority[i] == 1
        assert m.geom_friction[i][0] == pytest.approx(1.0 if foot else mc.NON_FOOT_FRICTION)


def test_walk_model_unchanged_by_the_fix():
    """Phase-walk uses the walk model: feet only, nothing else named *_collision."""
    spec = mujoco.MjSpec.from_file(str(mc.MICRODUCK_WALK_XML))
    named = sorted(g.name for g in spec.geoms if g.name.endswith("_collision"))
    assert named == ["battery_collision", "left_foot_collision", "right_foot_collision"]


@pytest.mark.parametrize("task", TASKS + NOBATT_TASKS)
def test_cfg_invariants(task):
    cfg = load_env_cfg(task)
    assert cfg.sim.mujoco.timestep * cfg.decimation == pytest.approx(gu.STEP_DT)
    assert set(cfg.terminations) == {"time_out", "nan_state"}
    assert "push_robot" not in cfg.events
    assert cfg.events["encoder_bias"].params["bias_range"] == (-0.04, 0.04)
    assert cfg.episode_length_s == gu.EPISODE_LENGTH_S
    robot = cfg.scene.entities["robot"]
    assert robot.collisions == (mc.GETUP_COLLISION,)
    # Signs: goal terms and shaping positive; every cost negative at full weight.
    w = {k: v.weight for k, v in cfg.rewards.items()}
    assert w["stand_wide"] > 0 and w["stand_sharp"] > 0
    assert w["upright_progress"] > 0 and w["height_progress"] > 0
    assert w["action_rate_l2"] < 0 and w["dof_pos_limits"] < 0
    for name, final in gu.PROTECT_WEIGHTS.items():
        assert w[name] == 0.0 and final < 0  # off until discovery, then a cost
        stages = cfg.curriculum[f"{name}_weight"].params["weight_stages"]
        assert stages[0] == {"step": 0, "weight": 0.0} and stages[-1]["weight"] == final
    # Shaping sized so one full rise pays SHAPING_TOTAL per potential.
    assert w["upright_progress"] * gu.STEP_DT == pytest.approx(gu.SHAPING_TOTAL)
    nobatt = "NoBatt" in task
    home_z, lying_z = (mc.NOBATT_HOME_TRUNK_Z, gu.NOBATT_LYING_Z) if nobatt else (mc.HOME_TRUNK_Z, gu.FACE_UP_Z)
    assert w["height_progress"] * gu.STEP_DT * (home_z - lying_z) == pytest.approx(gu.SHAPING_TOTAL)
    # Every HOME-derived height is this robot's HOME.
    assert cfg.rewards["height_progress"].params["ceiling"] == home_z
    for name in ("stand_wide", "stand_sharp"):
        assert cfg.rewards[name].params["target_height"] == home_z
    for name, term in cfg.metrics.items():
        if "target_height" in term.params:
            assert term.params["target_height"] == home_z, name
    # Spawn heights at or above the measured need (docs/getup.md).
    ev = cfg.events["getup_reset_state"].params
    sz, need = ev["spawn_z"], NEEDS[nobatt]
    for kind in ("face_down", "face_up", "side", "random", "standing"):
        assert sz[kind][0] >= need.get(kind, 0.0), kind
        assert sz[kind][0] <= sz[kind][1]
    assert ev["joint_random_spawn_z"][0] >= need["joint_random"]
    assert sz["standing"][0] >= home_z and sz["standing"][1] <= home_z + 0.02
    # Random-joint range: 50 % on the no-battery robot (self-penetration, see the cfg).
    assert ev["joint_range_frac"] == (gu.NOBATT_JOINT_RANGE_FRAC if nobatt else gu.JOINT_RANGE_FRAC)
    if nobatt:
        assert ev["probs"] == gu.NOBATT_START_PROBS
        assert max(ev["probs"], key=ev["probs"].get) == "face_down"
        assert ev["probs"]["face_up"] > 0 and ev["probs"]["side"] > 0  # roll-over stays discoverable
    else:
        assert ev["probs"] == gu.START_PROBS and sz["standing"][0] == mc.HOME_TRUNK_Z


def _env(task, n=8, probs=None):
    from mjlab.envs import ManagerBasedRlEnv

    cfg = load_env_cfg(task)
    cfg.scene.num_envs = n
    if probs is not None:
        cfg.events["getup_reset_state"].params["probs"] = probs
    return ManagerBasedRlEnv(cfg, device="cpu")


@pytest.mark.parametrize("task", (TASKS[0], TASKS[3], NOBATT_TASKS[3]))
def test_env_builds_61d_and_steps(task):
    env = _env(task)
    try:
        obs, _ = env.reset(seed=0)
        assert obs["actor"].shape == (8, 61)
        if "NoBatt" in task:  # the HOME the actions offset from and the goal scores against
            robot = env.scene["robot"]
            q0 = mdp._servo_default_joint_pos(env, robot)[0]
            hp, k, a = mc.NOBATT_HOME_HIP_PITCH, mc.HOME_KNEE, mc.NOBATT_HOME_ANKLE
            want = torch.tensor([0, 0, hp, k, a, 0.3491, 0.3491, 0, 0, 0, 0, -hp, -k, -a])
            assert torch.allclose(q0.cpu(), want, atol=1e-6), q0
        for _ in range(10):
            obs, rew, *_ = env.step(torch.zeros(8, 14))
            assert torch.isfinite(obs["actor"]).all() and torch.isfinite(rew).all()
    finally:
        env.close()


@pytest.mark.parametrize("task", (TASKS[0], NOBATT_TASKS[0], NOBATT_TASKS[3]))
def test_lying_earns_nothing_standing_earns_the_goal(task):
    """Audit against flops: lying face-down / face-up at HOME joints scores ~0 on
    the goal terms; standing at HOME scores most of them."""
    env = _env(task, n=6, probs={"face_down": 1.0})
    try:
        env.reset(seed=0)
        ev = env.event_manager.get_term_cfg("getup_reset_state")
        ids = torch.arange(6)
        mdp.getup_reset_state(env, ids[:2], **{**ev.params, "probs": {"face_down": 1.0}, "joint_random_prob": 0.0})
        mdp.getup_reset_state(env, ids[2:4], **{**ev.params, "probs": {"face_up": 1.0}, "joint_random_prob": 0.0})
        mdp.getup_reset_state(env, ids[4:], **{**ev.params, "probs": {"standing": 1.0}, "home_joint_noise": 0.0})
        for act in env.scene["robot"].actuators:  # as an env reset does: forget the servo PWM slew state
            act.reset(ids)
        for _ in range(75):  # 1.5 s settle, HOME targets
            env.step(torch.zeros(6, 14))
        p = {k: env.reward_manager.get_term_cfg(k).params for k in ("stand_wide", "stand_sharp")}
        wide = mdp.getup_stand_score(env, **p["stand_wide"])
        sharp = mdp.getup_stand_score(env, **p["stand_sharp"])
        assert (wide[:4] < 1e-3).all() and (sharp[:4] < 1e-6).all(), (wide, sharp)
        assert (wide[4:] > 0.8).all() and (sharp[4:] > 0.3).all(), (wide, sharp)
        z = env.scene["robot"].data.root_link_pos_w[:, 2]
        assert (z[:2] < 0.06).all() and (z[2:4] < 0.07).all() and (z[4:] > 0.14).all()
    finally:
        env.close()


def test_potential_shaping_pays_nothing_for_holding():
    env = _env(TASKS[0], n=4)
    try:
        env.reset(seed=1)
        for _ in range(60):
            env.step(torch.zeros(4, 14))
        trunk = env.reward_manager.get_term_cfg("upright_progress").params["asset_cfg"]
        mdp.upright_progress(env, trunk)
        mdp.height_progress(env, trunk, ceiling=mc.HOME_TRUNK_Z)
        d_up = mdp.upright_progress(env, trunk)
        d_h = mdp.height_progress(env, trunk, ceiling=mc.HOME_TRUNK_Z)
        assert d_up.abs().max() < 1e-6 and d_h.abs().max() < 1e-6  # nothing moved between calls
    finally:
        env.close()


def test_safety_costs_are_nonnegative_and_effort_sees_saturation():
    env = _env(TASKS[0], n=4)
    try:
        env.reset(seed=2)
        for _ in range(30):
            env.step(torch.zeros(4, 14))
        for name in ("trunk_az_spike", "head_impact", "servo_impact", "servo_effort"):
            c = env.reward_manager.get_term_cfg(name)
            v = c.func(env, **c.params)
            assert (v >= 0).all() and torch.isfinite(v).all(), name
        # Fake a saturated head_pitch: effort cost counts it x3.
        robot = env.scene["robot"]
        head = [a for a in robot.actuators if "head_pitch" in a.target_names][0]
        j = head.target_names.index("head_pitch")
        limit = float(head.vin_tensor[0, 0]) * head._bam_model.kt.value / head._bam_model.R.value
        force = env.sim.data.actuator_force
        col = int(robot.indexing.ctrl_ids[head.ctrl_ids[j]])
        force[:, :] = 0.0
        force[:, col] = limit
        v = mdp.servo_effort_cost(env, frac_threshold=0.85, joint_weights=gu.EFFORT_JOINT_WEIGHTS)
        assert v[0] == pytest.approx(3.0, rel=0.02)
    finally:
        env.close()

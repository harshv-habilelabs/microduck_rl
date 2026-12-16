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


def test_registered_with_own_experiments():
    for t in TASKS:
        assert t in list_tasks()
    assert load_rl_cfg(TASKS[0]).experiment_name == "getup"
    assert load_rl_cfg(TASKS[1]).experiment_name == "getup_lightdr"
    assert load_rl_cfg(TASKS[0]).actor.distribution_cfg["init_std"] == 0.3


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


@pytest.mark.parametrize("task", TASKS)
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
    assert w["height_progress"] * gu.STEP_DT * (mc.HOME_TRUNK_Z - gu.FACE_UP_Z) == pytest.approx(gu.SHAPING_TOTAL)
    # Spawn heights at or above the measured need (docs/getup.md).
    sz = cfg.events["getup_reset_state"].params["spawn_z"]
    assert sz["face_down"][0] >= 0.074 and sz["face_up"][0] >= 0.117 and sz["side"][0] >= 0.086
    assert cfg.events["getup_reset_state"].params["joint_random_spawn_z"][0] >= 0.141
    assert sz["standing"][0] == mc.HOME_TRUNK_Z


def _env(task, n=8, probs=None):
    from mjlab.envs import ManagerBasedRlEnv

    cfg = load_env_cfg(task)
    cfg.scene.num_envs = n
    if probs is not None:
        cfg.events["getup_reset_state"].params["probs"] = probs
    return ManagerBasedRlEnv(cfg, device="cpu")


@pytest.mark.parametrize("task", (TASKS[0], TASKS[3]))
def test_env_builds_61d_and_steps(task):
    env = _env(task)
    try:
        obs, _ = env.reset(seed=0)
        assert obs["actor"].shape == (8, 61)
        for _ in range(10):
            obs, rew, *_ = env.step(torch.zeros(8, 14))
            assert torch.isfinite(obs["actor"]).all() and torch.isfinite(rew).all()
    finally:
        env.close()


def test_lying_earns_nothing_standing_earns_the_goal():
    """Audit against flops: lying face-down / face-up at HOME joints scores ~0 on
    the goal terms; standing at HOME scores most of them."""
    env = _env(TASKS[0], n=6, probs={"face_down": 1.0})
    try:
        env.reset(seed=0)
        ev = env.event_manager.get_term_cfg("getup_reset_state")
        ids = torch.arange(6)
        mdp.getup_reset_state(env, ids[:2], **{**ev.params, "probs": {"face_down": 1.0}, "joint_random_prob": 0.0})
        mdp.getup_reset_state(env, ids[2:4], **{**ev.params, "probs": {"face_up": 1.0}, "joint_random_prob": 0.0})
        mdp.getup_reset_state(env, ids[4:], **{**ev.params, "probs": {"standing": 1.0}, "home_joint_noise": 0.0})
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

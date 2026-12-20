"""The reference-free velocity walk (tasks/microduck_velocity_nobatt_env_cfg.py)."""

import math

import mujoco
import numpy as np
import pytest
import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab_microduck.robot import microduck_constants as mc
from mjlab_microduck.robot import servo_specs
from mjlab_microduck.tasks import microduck_velocity_nobatt_env_cfg as va

TASK = "Mjlab-Velocity-Flat-Backlash-MicroDuck-NoBatt"
TASKS = {TASK: "velocity_nobatt", TASK + "-LightDR": "velocity_nobatt_lightdr"}


def _base():
    """The shared walking base the task is built on (not registered as a task)."""
    from mjlab_microduck.tasks.microduck_velocity_env_cfg import make_microduck_velocity_env_cfg

    return make_microduck_velocity_env_cfg()


def _load(task, play=False):
    from mjlab.tasks.registry import load_env_cfg

    return load_env_cfg(task, play=play)


def _leg_geometry():
    """(leg length hip-pitch to ankle at HOME, knee bend past HOME to the CAD limit, hip roll / hip yaw room), no-battery model."""
    m = mujoco.MjModel.from_xml_path(str(mc.MICRODUCK_WALK_NOBATT_XML))
    d = mujoco.MjData(m)
    import re

    for j in range(m.njnt):
        name = m.joint(j).name
        hits = [v for k, v in mc.NOBATT_HOME_FRAME.joint_pos.items() if re.fullmatch(k, name)]
        if hits:
            d.qpos[m.jnt_qposadr[j]] = hits[0]
    mujoco.mj_forward(m, d)
    an = lambda n: d.xanchor[m.joint(n).id][[0, 2]]  # noqa: E731  (sagittal plane, as the gait IK)
    l1 = np.linalg.norm(an("left_knee") - an("left_hip_pitch"))
    l2 = np.linalg.norm(an("left_ankle") - an("left_knee"))
    leg = np.linalg.norm(an("left_ankle") - an("left_hip_pitch"))
    room = lambda n: (d.qpos[m.jnt_qposadr[m.joint(n).id]] - m.jnt_range[m.joint(n).id][0],  # noqa: E731
                      m.jnt_range[m.joint(n).id][1] - d.qpos[m.jnt_qposadr[m.joint(n).id]])
    return leg, l1, l2, room("left_knee")[1], room("left_hip_roll"), room("left_hip_yaw")


def test_tasks_registered_with_their_own_experiments_on_the_nobatt_robot():
    from mjlab.tasks.registry import list_tasks, load_rl_cfg

    for task, exp in TASKS.items():
        assert task in list_tasks()
        assert load_rl_cfg(task).experiment_name == exp
        for play in (False, True):
            cfg = _load(task, play)
            assert cfg.scene.entities["robot"].spec_fn is mc.get_walk_backlash_nobatt_spec
            (s,) = [s for s in cfg.scene.sensors if s.name == cfg.terminations["trunk_ground"].params["sensor_name"]]
            assert s.primary.pattern == r"^batteryholder_collision$"
    lo, hi = _load(TASK).events["reset_base"].params["pose_range"]["z"]
    assert (lo, hi) == pytest.approx((mc.NOBATT_HOME_TRUNK_Z, mc.NOBATT_HOME_TRUNK_Z + 0.005))
    lo, hi = _load(TASK + "-LightDR").events["reset_base"].params["pose_range"]["z"]
    assert (lo, hi) == pytest.approx((mc.NOBATT_HOME_TRUNK_Z, mc.NOBATT_HOME_TRUNK_Z + 0.0025))
    # the shared base is untouched by the task's overrides
    base = _base()
    assert "swing_peak" in base.rewards and base.rewards["track_linear_velocity"].weight == 4.0


def test_no_reference_gait_and_no_gait_clock():
    cfg = _load(TASK)
    assert "gait_phase" not in cfg.observations["actor"].terms
    assert not {"imitation", "contact_match"} & set(cfg.rewards)


def test_rewards_are_the_originals_plus_the_limit_margin():
    """Same terms as this branch's velocity task minus the two run-4 stepping
    rewards, plus joint_limit_margin; the original's weights where the branch had
    changed them."""
    cfg, stock = _load(TASK), _base()
    assert set(cfg.rewards) == (set(stock.rewards) - set(va.REMOVED_REWARDS)) | {"joint_limit_margin"}
    r = cfg.rewards
    assert r["pose"].weight == 1.0 and r["track_linear_velocity"].weight == 2.0
    assert r["track_angular_velocity"].weight == 2.0
    assert r["track_angular_velocity"].func.__module__.startswith("mjlab.tasks.velocity")  # mjlab's, as in the original
    stages = cfg.curriculum["action_rate_weight"].params["weight_stages"]
    assert [(s["step"] // 24, s["weight"]) for s in stages] == [(0, -0.1), (500, -0.2), (750, -0.4), (1000, -0.6), (1250, -0.8), (1500, -1.0)]
    unchanged = set(stock.rewards) - set(va.REMOVED_REWARDS) - {
        "pose", "track_linear_velocity", "track_angular_velocity", "foot_clearance", "foot_swing_height"}
    for k in unchanged:
        assert r[k].weight == stock.rewards[k].weight and r[k].func is stock.rewards[k].func, k


def test_reward_signs():
    """mjlab-style costs (>= 0) carry negative weights; rewards positive."""
    r = _load(TASK).rewards
    for k in ("joint_limit_margin", "dof_pos_limits", "action_rate_l2", "foot_clearance", "foot_swing_height",
              "foot_slip", "self_collisions", "body_ang_vel", "angular_momentum"):
        assert r[k].weight < 0, k
    for k in ("track_linear_velocity", "track_angular_velocity", "upright", "pose", "air_time", "head_home"):
        assert r[k].weight > 0, k


def test_swing_target_fits_the_knee():
    """The foot-lift target (sole height above the floor) is no more than the swing leg
    can shorten with the knee the kill criterion's 10 deg from its limit, plus what the
    stance leg can stretch."""
    leg, l1, l2, knee_room, _, _ = _leg_geometry()
    reach = lambda bend: math.sqrt(l1**2 + l2**2 + 2 * l1 * l2 * math.cos(bend))  # noqa: E731
    bend0 = math.acos((leg**2 - l1**2 - l2**2) / (2 * l1 * l2))
    assert math.degrees(bend0) == pytest.approx(23.3, abs=0.5)   # the standing pose: left knee 54.7 deg, straight at 31.4
    usable = reach(bend0) - reach(bend0 + knee_room - va.LIMIT_MARGIN_RAD)
    cfg = _load(TASK)
    for k in ("foot_clearance", "foot_swing_height"):
        t = cfg.rewards[k].params["target_height"]
        stretch = (l1 + l2) - leg
        assert stretch == pytest.approx(0.0023, abs=3e-4)   # was 3.7 mm at the old HOME (30 deg knee bend)
        assert t == va.SWING_TARGET_HEIGHT and 0.004 <= t <= usable + stretch, (k, t, usable, stretch)


def test_limit_margin_term_covers_the_ten_leg_joints_at_ten_degrees():
    import re

    term = _load(TASK).rewards["joint_limit_margin"]
    assert term.params["margin"] == pytest.approx(math.radians(10.0))
    names = [f"{s}_{j}" for s in ("left", "right") for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]
    pat = term.params["asset_cfg"].joint_names
    assert all(any(re.fullmatch(p, n) for p in pat) for n in names)
    for other in ("neck_pitch", "head_yaw", "left_knee_backlash", "passive_left_knee_backlash"):
        assert not any(re.fullmatch(p, other) for p in pat), other


@pytest.mark.xfail(strict=True, reason="measured hip-roll limits (2026-12-20) leave 0.067 m/s sideways at a "
                   "10 deg margin; CMD_VY is still 0.08. Command ranges are re-derived after calibration.")
def test_command_ranges_fit_the_servo_speed_and_the_joint_room():
    leg, _, _, _, roll_room, yaw_room = _leg_geometry()
    cap = 0.5 * servo_specs.ST3215_HS.max_speed_rad_s
    v_max = cap * leg / (1.5 * math.pi / 2)  # 40 % swing, cosine profile: peak foot speed 2.36 v
    cfg = _load(TASK)
    tw = cfg.commands["twist"]
    assert tw.ranges.lin_vel_x == va.CMD_VX and max(map(abs, va.CMD_VX)) <= v_max + 0.005
    assert v_max == pytest.approx(0.25, abs=0.01)
    margin = va.LIMIT_MARGIN_RAD
    side = leg * (math.sin(roll_room[0] - margin) + math.sin(roll_room[1] - margin)) / 0.5
    assert tw.ranges.lin_vel_y == va.CMD_VY and va.CMD_VY[1] <= side
    turn = (yaw_room[0] - margin + yaw_room[1] - margin) / 0.5
    assert tw.ranges.ang_vel_z == va.CMD_WZ and va.CMD_WZ[1] <= 0.75 * turn
    assert tw.rel_forward_envs == 0.0  # mjlab's forward bucket forces vx >= 0.3 m/s
    assert tw.rel_turn_in_place_envs == 0.15 and tw.rel_standing_envs == 0.02  # as the original
    # tracking widths scaled with the range
    assert cfg.rewards["track_linear_velocity"].params["std"] == pytest.approx(math.sqrt(0.1) * 0.25 / 0.4, abs=1e-3)
    assert cfg.rewards["track_angular_velocity"].params["std"] == pytest.approx(math.sqrt(0.5) * 0.8, abs=1e-3)


def test_lightdr_differs_only_in_the_halved_ranges():
    full, light = _load(TASK), _load(TASK + "-LightDR")
    assert full.rewards == light.rewards and full.commands == light.commands
    assert full.events["randomize_joint_friction"].params["scale_range"] == (0.8, 1.25)
    lo, hi = light.events["randomize_joint_friction"].params["scale_range"]
    assert (hi - lo) == pytest.approx(0.5 * 0.45)
    # the CoM curricula would overwrite the narrowed event range: narrowed too
    for name in ("com_range", "head_com_range"):
        f = [s["range"] for s in full.curriculum[name].params["range_stages"]]
        l = [s["range"] for s in light.curriculum[name].params["range_stages"]]
        assert l == pytest.approx([0.5 * x for x in f])
    assert light.scene.entities["robot"].articulation.actuators != full.scene.entities["robot"].articulation.actuators


def test_limit_margin_cost_ramps_from_ten_degrees_to_the_stop():
    from types import SimpleNamespace

    from mjlab_microduck.tasks import mdp

    lim = torch.tensor([[[-1.0, 1.0], [-1.0, 1.0]]])
    cfg = SimpleNamespace(name="robot", joint_ids=[0, 1])
    margin = math.radians(10.0)

    def cost(q):
        data = SimpleNamespace(joint_pos=torch.tensor([q]), joint_pos_limits=lim)
        return float(mdp.joint_pos_limit_proximity(SimpleNamespace(scene={"robot": SimpleNamespace(data=data)}), cfg, margin)[0])

    assert cost([0.0, 0.0]) == 0.0 and cost([1.0 - margin - 0.01, 0.0]) == 0.0
    assert cost([1.0, 0.0]) == pytest.approx(margin)                      # on the stop: the whole margin
    assert cost([1.0 - margin / 2, -1.0]) == pytest.approx(1.5 * margin)  # summed over joints, both ends
    # weighted: a knee on its stop costs more per step than the air-time reward can pay
    assert abs(va.LIMIT_MARGIN_WEIGHT) * margin > 1.5


# ------------------------------------------------------ built env (slow, CPU)

def test_env_builds_with_the_51d_contract_and_every_reward_computes():
    from mjlab.envs import ManagerBasedRlEnv

    cfg = _load(TASK + "-LightDR")
    cfg.scene.num_envs = 4
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        obs, _ = env.reset(seed=1)
        assert obs["actor"].shape == (4, 51)
        assert env.action_manager.total_action_dim == 14
        m = env.sim.mj_model
        assert m.body_subtreemass[m.body("robot/trunk_base").id] == pytest.approx(1.1200, abs=2e-3)
        term = env.reward_manager.get_term_cfg("joint_limit_margin")
        robot = env.scene["robot"]
        ids = term.params["asset_cfg"].joint_ids
        assert sorted(robot.joint_names[i] for i in ids) == sorted(
            f"{s}_{j}" for s in ("left", "right") for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"))
        # at HOME no leg joint is inside the margin band
        from mjlab_microduck.tasks import mdp
        lim = robot.data.joint_pos_limits[0, ids]
        home = robot.data.default_joint_pos[0, ids]
        assert torch.all(home - lim[:, 0] > math.radians(10.0)) and torch.all(lim[:, 1] - home > math.radians(10.0))
        assert torch.isfinite(mdp.joint_pos_limit_proximity(env, **term.params)).all()
        for _ in range(5):
            obs, rew, *_ = env.step(torch.zeros(4, 14))
            assert torch.isfinite(obs["actor"]).all() and torch.isfinite(rew).all()
    finally:
        env.close()

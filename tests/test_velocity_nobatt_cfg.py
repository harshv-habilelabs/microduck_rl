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
    """(leg length hip-pitch to ankle in pose G (the task's default pose), knee bend past HOME to the CAD limit, hip roll / hip yaw room), no-battery model."""
    m = mujoco.MjModel.from_xml_path(str(mc.MICRODUCK_WALK_NOBATT_XML))
    d = mujoco.MjData(m)
    import re

    for j in range(m.njnt):
        name = m.joint(j).name
        hits = [v for k, v in mc.NOBATT_G_FRAME.joint_pos.items() if re.fullmatch(k, name)]   # the task's pose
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
    assert (lo, hi) == pytest.approx((mc.NOBATT_G_TRUNK_Z, mc.NOBATT_G_TRUNK_Z + 0.005))
    lo, hi = _load(TASK + "-LightDR").events["reset_base"].params["pose_range"]["z"]
    assert (lo, hi) == pytest.approx((mc.NOBATT_G_TRUNK_Z, mc.NOBATT_G_TRUNK_Z + 0.0025))
    # the shared base is untouched by the task's overrides
    base = _base()
    assert "swing_peak" in base.rewards and base.rewards["track_linear_velocity"].weight == 4.0


@pytest.mark.parametrize("task", TASKS)
def test_default_pose_and_spawn_are_pose_g(task):
    """Train in pose G (2026-12-21): the action offset / pose reward / standing pose is
    the robot's deploy/pose_G.json, and every episode spawns in it with flat soles."""
    for play in (False, True):
        cfg = _load(task, play)
        jp = cfg.scene.entities["robot"].init_state.joint_pos
        for name, v in mc.POSE_G_RAD.items():
            assert jp[rf"^{name}$"] == v, name
        assert jp[r".*_backlash$"] == 0.0
        pr = cfg.events["reset_base"].params["pose_range"]
        assert pr["pitch"] == (mc.NOBATT_G_BASE_PITCH, mc.NOBATT_G_BASE_PITCH)
        assert pr["z"][0] == mc.NOBATT_G_TRUNK_Z


def test_pose_g_spawn_has_the_left_sole_flat_and_on_the_floor():
    """NOBATT_G_BASE_PITCH / _TRUNK_Z measured on the model, as for HOME."""
    m = mujoco.MjModel.from_xml_path(str(mc.MICRODUCK_WALK_NOBATT_XML))
    d = mujoco.MjData(m)

    def soles(th):
        d.qpos[:] = 0
        d.qpos[2] = mc.NOBATT_G_TRUNK_Z
        d.qpos[3:7] = [math.cos(th / 2), 0, math.sin(th / 2), 0]
        for n, v in mc.POSE_G_RAD.items():
            d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
        mujoco.mj_forward(m, d)
        out = []
        for s in ("left", "right"):
            g = m.geom(f"{s}_foot_collision").id
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            out.append((d.geom_xmat[g].reshape(3, 3) @ v.T).T + d.geom_xpos[g])
        return out

    def flat_span(th):
        w = soles(th)[0]
        low = w[w[:, 2] < w[:, 2].min() + 0.0015]
        return np.ptp(low[:, 0])

    th = mc.NOBATT_G_BASE_PITCH
    best = max(np.arange(th - 0.02, th + 0.02, 0.0005), key=flat_span)
    assert best == pytest.approx(th, abs=0.002)
    assert min(w[:, 2].min() for w in soles(th)) == pytest.approx(0.0, abs=5e-4)


def test_no_reference_gait_and_no_gait_clock():
    cfg = _load(TASK)
    assert "gait_phase" not in cfg.observations["actor"].terms
    assert not {"imitation", "contact_match"} & set(cfg.rewards)


def test_rewards_are_the_originals_plus_the_limit_margin():
    """Same terms as this branch's velocity task minus the two run-4 stepping
    rewards, plus joint_limit_margin; the original's weights where the branch had
    changed them."""
    cfg, stock = _load(TASK), _base()
    assert set(cfg.rewards) == ((set(stock.rewards) - set(va.REMOVED_REWARDS) - {"head_home"})
                                | {"joint_limit_margin", "head_pose_tracking", "head_pose_bias"})
    r = cfg.rewards
    assert r["pose"].weight == 1.0 and r["track_linear_velocity"].weight == 2.0
    assert r["track_angular_velocity"].weight == 2.0
    assert r["track_angular_velocity"].func.__module__.startswith("mjlab.tasks.velocity")  # mjlab's, as in the original
    stages = cfg.curriculum["action_rate_weight"].params["weight_stages"]
    assert [(s["step"] // 24, s["weight"]) for s in stages] == [(0, -0.1), (500, -0.2), (750, -0.4), (1000, -0.6), (1250, -0.8), (1500, -1.0)]
    unchanged = set(stock.rewards) - set(va.REMOVED_REWARDS) - {"head_home"} - {
        "pose", "track_linear_velocity", "track_angular_velocity", "foot_clearance", "foot_swing_height"}
    for k in unchanged:
        assert r[k].weight == stock.rewards[k].weight and r[k].func is stock.rewards[k].func, k


def test_reward_signs():
    """mjlab-style costs (>= 0) carry negative weights; rewards positive."""
    r = _load(TASK).rewards
    for k in ("joint_limit_margin", "dof_pos_limits", "action_rate_l2", "foot_clearance", "foot_swing_height",
              "foot_slip", "self_collisions", "body_ang_vel", "angular_momentum"):
        assert r[k].weight < 0, k
    for k in ("track_linear_velocity", "track_angular_velocity", "upright", "pose", "air_time", "head_pose_tracking"):
        assert r[k].weight > 0, k


def test_swing_target_fits_the_knee():
    """The foot-lift target (sole height above the floor) is no more than the swing leg
    can shorten with the knee the kill criterion's 10 deg from its limit, plus what the
    stance leg can stretch."""
    leg, l1, l2, knee_room, _, _ = _leg_geometry()
    reach = lambda bend: math.sqrt(l1**2 + l2**2 + 2 * l1 * l2 * math.cos(bend))  # noqa: E731
    bend0 = math.acos((leg**2 - l1**2 - l2**2) / (2 * l1 * l2))
    assert math.degrees(bend0) == pytest.approx(52.9, abs=0.5)   # pose G: left knee 84.7 deg, straight at 31.4 (friend pose: 23.3)
    usable = reach(bend0) - reach(bend0 + knee_room - va.LIMIT_MARGIN_RAD)
    cfg = _load(TASK)
    for k in ("foot_clearance", "foot_swing_height"):
        t = cfg.rewards[k].params["target_height"]
        stretch = (l1 + l2) - leg
        assert stretch == pytest.approx(0.0116, abs=5e-4)   # pose G; 2.3 mm in the friend pose, 3.7 at the old HOME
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


def test_command_ranges_fit_the_servo_speed_and_the_joint_room():
    """In pose G, at the gate's joint-speed cap (half the refit servo's no-load speed)
    and with the measured hip-roll stops (re-derived 2026-12-21)."""
    from mjlab_microduck import pretrain_gate as pg

    leg, _, _, _, roll_room, yaw_room = _leg_geometry()
    cap = pg.SPEED_FRACTION * pg.load_inputs("nobatt").servo_speed_rad_s
    assert cap == pytest.approx(3.64, abs=0.01)
    v_max = cap * leg / (1.5 * math.pi / 2)  # 40 % swing, cosine profile: peak foot speed 2.36 v
    cfg = _load(TASK)
    tw = cfg.commands["twist"]
    assert tw.ranges.lin_vel_x == va.CMD_VX and max(map(abs, va.CMD_VX)) <= v_max + 0.005
    assert v_max == pytest.approx(0.153, abs=0.005)
    margin = va.LIMIT_MARGIN_RAD
    side = leg * (math.sin(roll_room[0] - margin) + math.sin(roll_room[1] - margin)) / 0.5
    assert tw.ranges.lin_vel_y == va.CMD_VY and va.CMD_VY[1] <= side
    turn = (yaw_room[0] - margin + yaw_room[1] - margin) / 0.5
    assert tw.ranges.ang_vel_z == va.CMD_WZ and va.CMD_WZ[1] <= 0.75 * turn
    assert tw.rel_forward_envs == 0.0  # mjlab's forward bucket forces vx >= 0.3 m/s
    assert tw.rel_turn_in_place_envs == 0.15 and tw.rel_standing_envs == 0.02  # as the original
    # tracking widths scaled with the range
    assert cfg.rewards["track_linear_velocity"].params["std"] == pytest.approx(math.sqrt(0.1) * 0.15 / 0.4, abs=1e-3)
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

def test_env_builds_with_the_54d_contract_and_every_reward_computes():
    from mjlab.envs import ManagerBasedRlEnv

    cfg = _load(TASK + "-LightDR")
    cfg.scene.num_envs = 4
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        obs, _ = env.reset(seed=1)
        assert obs["actor"].shape == (4, 54)   # 51 + head look 3
        assert env.action_manager.total_action_dim == 14
        m = env.sim.mj_model
        assert m.body_subtreemass[m.body("robot/trunk_base").id] == pytest.approx(1.1200, abs=2e-3)
        term = env.reward_manager.get_term_cfg("joint_limit_margin")
        robot = env.scene["robot"]
        ids = term.params["asset_cfg"].joint_ids
        assert sorted(robot.joint_names[i] for i in ids) == sorted(
            f"{s}_{j}" for s in ("left", "right") for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"))
        # in pose G no leg joint is inside the margin band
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


# --- head look (2026-12-21) ---------------------------------------------------------------

@pytest.mark.parametrize("task", TASKS)
def test_head_look_command_is_the_originals_on_three_dims(task):
    """The original's head_pose command / reward / curricula; neck pitch capped at the
    +-15 deg measured on the robot; head_roll held (range 0, not observed)."""
    cfg = _load(task)
    c = cfg.commands["head_look"]
    assert c.zero_command_prob == va.HEAD_LOOK_ZERO_PROB > 0          # exact-zero samples
    assert c.resampling_time_range == (2.0, 5.0) and c.pair_map is not None
    lo0 = [hi for _, hi in c.ranges]
    assert all(x > 0 for x in lo0[:3]) and lo0[3] == 0.0               # small non-zero from step 0, roll held
    stages = cfg.curriculum["head_look_range"].params["range_stages"]
    assert [s["step"] // 24 for s in stages] == [0, 500, 1000, 1500, 2000]
    final = stages[-1]["ranges"]
    assert final[0] == pytest.approx((-0.26, 0.26)) and final[1] == pytest.approx((-1.10, 1.10))
    assert final[2] == pytest.approx((-1.40, 1.40)) and final[3] == (0.0, 0.0)
    assert stages[0]["ranges"] == c.ranges
    r = cfg.rewards
    assert "head_home" not in r
    assert r["head_pose_tracking"].weight == 2.0 and r["head_pose_tracking"].params == {"command_name": "head_look", "std": 0.5}
    assert r["head_pose_bias"].weight == 0.0          # ramped by the curriculum; self-negating: weights >= 0
    w = cfg.curriculum["head_pose_bias_weight"].params["weight_stages"]
    assert [(s["step"] // 24, s["weight"]) for s in w] == [(0, 0.0), (600, 1.0), (1000, 2.0), (1500, 3.0)]
    for g in ("actor", "critic"):
        term = cfg.observations[g].terms["head_look"]
        assert term.params == {"command_name": "head_look", "dims": (0, 1, 2)}
        assert list(cfg.observations[g].terms)[-1] == "head_look"     # appended after the twist command


def test_head_look_caps_fit_the_joint_ranges():
    m = mujoco.MjModel.from_xml_path(str(mc.MICRODUCK_WALK_NOBATT_XML))
    for name, cap in zip(("neck_pitch", "head_pitch", "head_yaw"), va.HEAD_LOOK_CAPS):
        lo, hi = m.jnt_range[m.joint(name).id]
        q0 = mc.POSE_G_RAD[name]
        assert q0 - cap >= lo or name == "neck_pitch", name   # neck: the collision map limits it further
        assert q0 + cap <= hi, (name, q0 + cap, hi)
    assert va.HEAD_LOOK_CAPS[0] == pytest.approx(math.radians(15), abs=0.003)   # the robot's measured neck range


def test_actor_obs_is_54_with_the_head_look_last():
    from mjlab.envs import ManagerBasedRlEnv

    cfg = _load(TASK)
    cfg.scene.num_envs = 4
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        obs, _ = env.reset(seed=0)
        assert obs["actor"].shape == (4, 54)
        cmd = env.command_manager.get_command("head_look")
        assert torch.equal(obs["actor"][:, -3:], cmd[:, :3])
        assert (cmd[:, 3] == 0).all()
        for _ in range(3):
            obs, rew, *_ = env.step(torch.zeros(4, 14))
            assert torch.isfinite(obs["actor"]).all() and torch.isfinite(rew).all()
    finally:
        env.close()


def test_stop_rules_follow_the_zero_action_baselines():
    base = {"standing_1000": dict(envs_fell=40, drift_mm=12.0), "standing_2000": dict(envs_fell=48, drift_mm=10.0),
            "moving_2000": dict(envs_fell=50, lin_err=0.075, head_err=0.4), "turning_2000": dict(envs_fell=1, yaw_err=0.6)}
    rules = va.stop_rules(base)
    assert {r["iteration"] for r in rules} == set(va.STOP_ITERATIONS)
    assert {n for n, _, _ in va.BASELINE_RUNS} == set(base)
    get = lambda it, s, m: [r["max"] for r in rules if (r["iteration"], r["split"], r["metric"]) == (it, s, m)]  # noqa: E731
    assert get(1000, "standing", "envs_fell") == [40] and get(3000, "standing", "envs_fell") == [12]
    assert get(2000, "standing", "drift_mm") == [50.0]                  # floor
    assert get(1500, "moving", "lin_err") == [0.06] and get(3000, "moving", "lin_err") == [0.0375]
    assert get(3000, "turning", "envs_fell") == [va.MIN_FELL_LINE]      # floor
    assert get(3000, "moving", "head_err") == [0.2] and not get(2000, "moving", "head_err")
    assert all(r["iteration"] % 250 == 0 for r in rules)               # every line has a checkpoint


@pytest.mark.parametrize("task", TASKS)
def test_turn_in_place_bucket_is_the_originals(task):
    """On a table the robot mostly turns on the spot: the original's explicit bucket (15 %) stays on."""
    from mjlab_microduck.tasks import microduck_velocity_env_cfg as base

    assert _load(task).commands["twist"].rel_turn_in_place_envs == base.TURN_IN_PLACE_FRACTION == 0.15

"""Standing-balance tasks (microduck_stand_nobatt_env_cfg.py): registration, the 53-input
runtime contract, reference-free, reward signs, delay, pushes, CoM randomisation, the
written kill criterion, and that the model holds the standing pose in the training sim."""

import inspect
import math

import pytest
import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab_microduck import motors
from mjlab_microduck.robot import microduck_constants as mc
from mjlab_microduck.tasks import microduck_stand_nobatt_env_cfg as st

TASKS = {
    "Mjlab-Stand-Flat-Backlash-MicroDuck-NoBatt": "stand_nobatt",
    "Mjlab-Stand-Flat-Backlash-MicroDuck-NoBatt-LightDR": "stand_nobatt_lightdr",
}
BASE_51 = ["base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions", "command"]
COSTS = {"feet_airborne", "action_rate_l2", "servo_speed_excess", "dof_pos_limits", "foot_slip", "self_collisions"}


def test_registered_with_own_experiments():
    from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg

    for task, exp in TASKS.items():
        assert task in list_tasks()
        assert load_rl_cfg(task).experiment_name == exp
        for play in (False, True):
            load_env_cfg(task, play=play)


@pytest.mark.parametrize("task", TASKS)
def test_obs_is_the_base_51_plus_two_zeros_and_the_action_is_the_bases(task):
    from mjlab.tasks.registry import load_env_cfg
    from mjlab_microduck.tasks.microduck_velocity_env_cfg import make_microduck_velocity_env_cfg

    stand, base = load_env_cfg(task), make_microduck_velocity_env_cfg()
    for group in ("actor", "critic"):
        s, b = stand.observations[group].terms, base.observations[group].terms
        assert list(s) == list(b) + ["gait_phase"], group       # the base's terms in order, the two zeros last
        assert s["gait_phase"].func is st.no_gait_phase
    assert list(stand.observations["actor"].terms)[:6] == BASE_51
    sa, ba = stand.actions["joint_pos"], base.actions["joint_pos"]
    assert sa.scale == ba.scale and sa.use_default_offset == ba.use_default_offset
    # default pose = pose G, the one the robot stands in
    assert stand.scene.entities["robot"].init_state.joint_pos == mc.NOBATT_BACKLASH_G_FRAME.joint_pos


@pytest.mark.parametrize("task", TASKS)
def test_reference_free(task):
    """No gait clock, no reference table, no imitation: nothing the task calls is a phase-walk term."""
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg(task)
    terms = [t for g in cfg.observations.values() for t in g.terms.values()]
    terms += list(cfg.rewards.values()) + list(cfg.events.values()) + list(cfg.curriculum.values()) + list(cfg.terminations.values())
    for t in terms:
        assert "phase_walk" not in t.func.__name__ and "imitation" not in t.func.__name__, t.func.__name__
    assert not {"imitation", "contact_match", "phase_walk_reset_phase"} & (set(cfg.rewards) | set(cfg.events))
    src = inspect.getsource(st)
    assert "make_microduck_phase_walk" not in src and "phase_walk_obs" not in src and "phase_walk_contact" not in src


def test_twist_is_always_exact_zero():
    from mjlab.tasks.registry import load_env_cfg

    for task in TASKS:
        tw = load_env_cfg(task).commands["twist"]
        assert tw.rel_standing_envs == 1.0
        for r in (tw.ranges.lin_vel_x, tw.ranges.lin_vel_y, tw.ranges.ang_vel_z):
            assert tuple(r) == (0.0, 0.0)


def test_reward_signs():
    from mjlab.tasks.registry import load_env_cfg

    for task in TASKS:
        rw = load_env_cfg(task).rewards
        assert set(rw) == set(st.REWARD_WEIGHTS)
        for name, term in rw.items():
            assert term.weight == st.REWARD_WEIGHTS[name]
            if name == "servo_speed_excess":  # attempt-tax: 0 at start, ramped negative
                ws = [s["weight"] for s in st.SERVO_SPEED_WEIGHT_STAGES]
                assert term.weight == ws[0] == 0.0 and all(w <= 0 for w in ws) and ws[-1] < 0
                assert load_env_cfg(task).curriculum["servo_speed_weight"].params["reward_name"] == name
                assert load_env_cfg(task, play=True).rewards[name].weight == ws[-1]
            elif name in COSTS:
                assert term.weight < 0, name
            else:
                assert term.weight > 0, name


def test_command_delay_is_the_global_measured_range():
    from mjlab.tasks.registry import load_env_cfg

    for task in TASKS:
        acts = load_env_cfg(task).scene.entities["robot"].articulation.actuators
        lags = {(a.delay_min_lag, a.delay_max_lag) for a in acts if hasattr(a, "delay_min_lag")}
        assert lags == {(motors.DELAY_MIN_LAG, motors.DELAY_MAX_LAG)} == {(3, 9)}, task   # 15-45 ms; robot 25 ms


def test_trunk_com_x_is_randomised_13mm_in_every_task():
    """Chief ruling 2026-12-20: the trunk CoM placement is provisional, so every task randomises
    trunk CoM x by at least +-13 mm, from the first step, LightDR included."""
    from mjlab.tasks.registry import list_tasks, load_env_cfg

    tasks = [t for t in list_tasks() if "MicroDuck" in t]
    assert len(tasks) == 6    # stand, velocity and phase walk, each with its LightDR twin
    for task in tasks:
        for play in (False, True):
            cfg = load_env_cfg(task, play=play)
            ev = cfg.events["randomize_trunk_com_x"]
            lo, hi = ev.params["ranges"]
            assert lo <= -0.013 and hi >= 0.013, task
            assert ev.params["axes"] == [0] and ev.params["operation"] == "add" and ev.mode == "reset"
            assert ev.params["asset_cfg"].body_names == ("trunk_base",)
            names = list(cfg.events)
            if "randomize_com" in names:      # it must run after the all-axes event, or that one overwrites x
                assert names.index("randomize_trunk_com_x") > names.index("randomize_com"), task
            assert not any(c.params.get("event_name") == "randomize_trunk_com_x" for c in cfg.curriculum.values())


def test_kill_criterion_is_written_down():
    """What episode length by which iteration, fixed before training (module docstring + table)."""
    assert st.KILL_CRITERIA == ((150, 250, 1), (500, 900, 2), (1500, 900, 4))
    assert st.EPISODE_STEPS == 1000
    doc = st.__doc__
    assert "KILL CRITERION" in doc and "iteration 150" in doc and "iteration 500" in doc and "iteration 1500" in doc
    for it, steps, stage in st.KILL_CRITERIA:
        assert steps <= st.EPISODE_STEPS and st.PUSH_STAGES[stage - 1]["step"] <= it * 24


def test_pushes_on_and_ramped():
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg("Mjlab-Stand-Flat-Backlash-MicroDuck-NoBatt-LightDR")
    assert "push_robot" in cfg.events and "push_range" in cfg.curriculum
    steps = [s["step"] for s in st.PUSH_STAGES]
    mags = [s["velocity_range"]["y"][1] for s in st.PUSH_STAGES]
    assert steps == sorted(steps) and mags == sorted(mags) and mags[0] > 0


def test_servo_speed_excess_is_zero_below_limit():
    class _D:
        joint_vel = torch.tensor([[1.0, -2.4, 3.0, -3.5]])

    class _A:
        data = _D()

    class _Env:
        scene = {"robot": _A()}

    from mjlab.managers.scene_entity_config import SceneEntityCfg

    cfg = SceneEntityCfg("robot")
    cfg.joint_ids = slice(None)
    out = st.servo_speed_excess(_Env(), limit=2.5, asset_cfg=cfg)
    assert out.item() == pytest.approx(0.5**2 + 1.0**2)
    assert st.SERVO_SPEED_LIMIT == pytest.approx(0.5 * 7.28, abs=0.05)   # the gate's cap: half the no-load speed


# ------------------------------------------------------ built env (slow, CPU)

def test_lightdr_env_builds_and_steps():
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg("Mjlab-Stand-Flat-Backlash-MicroDuck-NoBatt-LightDR")
    cfg.scene.num_envs = 4
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        obs, _ = env.reset(seed=1)
        assert obs["actor"].shape == (4, 53)
        assert env.action_manager.total_action_dim == 14
        for _ in range(10):
            obs, rew, term, *_ = env.step(torch.zeros(4, 14))
            assert torch.isfinite(obs["actor"]).all() and torch.isfinite(rew).all()
            # the last two inputs are exactly [0, 0]
            assert torch.equal(obs["actor"][:, -2:], torch.zeros(4, 2))
    finally:
        env.close()


def test_the_model_holds_the_standing_pose_with_zero_actions_in_the_training_sim():
    """Spawned on flat feet, no pushes, zero actions (= hold the standing pose), full randomisation:
    at least 14 of 16 envs are still up after 3 s (measured 2026-12-31 in pose G: 58 of 64 over 2 s)
    and the median trunk pitch of those is the robot's own in pose G, -2.7 deg, within 1.5.
    Guards two things found on 2026-12-20: the spawn pitch must not turn into a roll with the
    random yaw, and the servos must not be driven to joint zero for the length of the command
    delay after a reset (mdp.reset_joint_targets_to_default): with either, every env is on its
    face within 0.6 s."""
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg("Mjlab-Stand-Flat-Backlash-MicroDuck-NoBatt")
    cfg.scene.num_envs = 16
    cfg.events.pop("push_robot")
    cfg.curriculum.pop("push_range")
    p = cfg.events["reset_base"].params        # the plain spawn: no tilt, no base velocity, no joint offsets
    p["pose_range"] = {**p["pose_range"], "roll": (0.0, 0.0), "pitch": (mc.NOBATT_G_BASE_PITCH,) * 2}
    p["velocity_range"] = {}
    cfg.events["reset_leg_offsets"].params["position_range"] = (0.0, 0.0)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset(seed=0)
        robot = env.scene["robot"]
        assert torch.allclose(robot.data.joint_pos_target, robot.data.default_joint_pos, atol=1e-6)   # not zero
        g = robot.data.projected_gravity_b
        assert torch.allclose(torch.rad2deg(torch.atan2(g[:, 0], -g[:, 2])), torch.full((16,), -3.3), atol=0.05)
        done = torch.zeros(16, dtype=torch.bool)
        for _ in range(150):
            _, _, term, trunc, _ = env.step(torch.zeros(16, 14))
            done |= term | trunc
        assert int(done.sum()) <= 2, done
        g = robot.data.projected_gravity_b[~done]
        pitch = torch.rad2deg(torch.atan2(g[:, 0], -g[:, 2]))
        # each env has its own trunk CoM x (+-13 mm) and encoder offsets, so the pitch spreads
        # (measured -7.5 to +1.1 deg); its middle is the robot's
        # -2.71 deg: the robot's own still pitch in pose G (robot_facts_nobatt.json, still_pose_deg_G)
        assert abs(float(pitch.median()) - (-2.71)) < 1.5 and (pitch - (-2.71)).abs().max() < 6.0, pitch
    finally:
        env.close()

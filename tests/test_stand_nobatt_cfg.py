"""No-battery standing-balance tasks (microduck_stand_nobatt_env_cfg.py): registration,
runtime contract (= the deployed phase walk's), reward signs, delay, pushes."""

import pytest
import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab_microduck import motors
from mjlab_microduck.tasks import microduck_stand_nobatt_env_cfg as st

TASKS = {
    "Mjlab-Stand-Flat-Backlash-MicroDuck-NoBatt": "stand_nobatt",
    "Mjlab-Stand-Flat-Backlash-MicroDuck-NoBatt-LightDR": "stand_nobatt_lightdr",
}
WALK = "Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-NoBatt"
# Self-negating microduck terms that take a POSITIVE weight (AGENTS.md sign convention).
POSITIVE_WEIGHT_PENALTIES = {"contact_match"}
COSTS = {"action_rate_l2", "servo_speed_excess", "dof_pos_limits", "foot_slip", "self_collisions"}


def test_registered_with_own_experiments():
    from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg

    for task, exp in TASKS.items():
        assert task in list_tasks()
        assert load_rl_cfg(task).experiment_name == exp
        for play in (False, True):
            load_env_cfg(task, play=play)


@pytest.mark.parametrize("suffix", ["", "-LightDR"])
def test_obs_and_action_contract_matches_the_walk(suffix):
    from mjlab.tasks.registry import load_env_cfg

    stand = load_env_cfg("Mjlab-Stand-Flat-Backlash-MicroDuck-NoBatt" + suffix)
    walk = load_env_cfg(WALK + suffix)
    for group in ("actor", "critic"):
        s, w = stand.observations[group].terms, walk.observations[group].terms
        assert list(s) == list(w), group  # same terms, same order (gait_phase last)
        for name in s:
            assert s[name].func == w[name].func, (group, name)
    assert list(stand.observations["actor"].terms)[-1] == "gait_phase"
    sa, wa = stand.actions["joint_pos"], walk.actions["joint_pos"]
    assert sa.scale == wa.scale and sa.use_default_offset == wa.use_default_offset
    # Same HOME (default joint pos = init state of the robot entity).
    assert stand.scene.entities["robot"].init_state == walk.scene.entities["robot"].init_state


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
        assert POSITIVE_WEIGHT_PENALTIES <= set(rw)


def test_command_delay_widened_to_cover_the_measured_45ms():
    from mjlab.tasks.registry import load_env_cfg

    step_ms = 5.0
    assert st.STAND_DELAY_MIN_LAG * step_ms < 45.0 < st.STAND_DELAY_MAX_LAG * step_ms
    for task in TASKS:
        acts = load_env_cfg(task).scene.entities["robot"].articulation.actuators
        lags = {(a.delay_min_lag, a.delay_max_lag) for a in acts if hasattr(a, "delay_min_lag")}
        assert lags == {(st.STAND_DELAY_MIN_LAG, st.STAND_DELAY_MAX_LAG)}, task
    # the walk keeps the global constants (nothing shared was mutated)
    acts = load_env_cfg(WALK).scene.entities["robot"].articulation.actuators
    assert {(a.delay_min_lag, a.delay_max_lag) for a in acts} == {(motors.DELAY_MIN_LAG, motors.DELAY_MAX_LAG)}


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
            # zero twist -> the phase slot (last two) is exactly [0, 0]
            assert torch.equal(obs["actor"][:, -2:], torch.zeros(4, 2))
    finally:
        env.close()

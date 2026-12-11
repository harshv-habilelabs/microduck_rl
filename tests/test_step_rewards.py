"""Unit tests for the two run-4 walking rewards (mdp.track_yaw_velocity, mdp.single_support)."""

from types import SimpleNamespace

import torch

from mjlab_microduck.tasks import mdp


def _env(cmd, ang_vel_b=None, found=None, heights=None):
    cmd = torch.tensor(cmd, dtype=torch.float32)
    scene = {}
    if ang_vel_b is not None:
        scene["robot"] = SimpleNamespace(data=SimpleNamespace(root_link_ang_vel_b=torch.tensor(ang_vel_b, dtype=torch.float32)))
    if found is not None:
        scene["feet"] = SimpleNamespace(data=SimpleNamespace(found=torch.tensor(found)))
        h = heights if heights is not None else [[0.0 if f else 0.02 for f in row] for row in found]
        scene["h"] = SimpleNamespace(data=SimpleNamespace(heights=torch.tensor(h, dtype=torch.float32)))
    return SimpleNamespace(
        scene=scene,
        command_manager=SimpleNamespace(get_command=lambda name: cmd),
        num_envs=cmd.shape[0], device="cpu", step_dt=0.02,
    )


def test_yaw_tracking_ignores_roll_and_pitch_rate():
    still = _env([[0.2, 0.0, 0.5]], ang_vel_b=[[0.0, 0.0, 0.5]])
    rocking = _env([[0.2, 0.0, 0.5]], ang_vel_b=[[1.5, -1.0, 0.5]])
    a = mdp.track_yaw_velocity(still, std=0.7, command_name="twist")
    b = mdp.track_yaw_velocity(rocking, std=0.7, command_name="twist")
    assert torch.allclose(a, torch.ones(1)) and torch.allclose(b, torch.ones(1))
    off = mdp.track_yaw_velocity(_env([[0.2, 0.0, 0.5]], ang_vel_b=[[0.0, 0.0, 0.0]]), std=0.7, command_name="twist")
    assert off.item() < 0.65


def test_single_support_pays_steps_not_standing_or_idle():
    # env 0 steps (one foot down), env 1 stands (both down), env 2 is stepping but commanded zero
    env = _env([[0.2, 0, 0], [0.2, 0, 0], [0.0, 0, 0]], found=[[1, 0], [1, 1], [0, 1]])
    term = mdp.single_support(None, env)
    r = term(env, sensor_name="feet", height_sensor_name="h", command_name="twist")
    assert r.tolist() == [1.0, 0.0, 0.0]


def test_single_support_does_not_pay_standing_on_one_leg():
    env = _env([[0.2, 0, 0]], found=[[1, 0]])
    term = mdp.single_support(None, env)
    vals = [term(env, sensor_name="feet", height_sensor_name="h", command_name="twist").item() for _ in range(40)]
    # right foot never comes down: pays while the swing could still be a step (< 0.5 s), then stops
    assert vals[0] == 1.0 and vals[-1] == 0.0 and sum(vals) <= 25


def test_single_support_window_then_reset():
    env = _env([[0.2, 0, 0]], found=[[1, 0]])
    term = mdp.single_support(None, env)
    assert term(env, sensor_name="feet", height_sensor_name="h", command_name="twist").item() == 1.0
    env.scene["feet"].data.found = torch.tensor([[1, 1]]); env.scene["h"].data.heights = torch.zeros(1, 2)
    vals = [term(env, sensor_name="feet", height_sensor_name="h", command_name="twist").item() for _ in range(12)]
    # 0.2 s window at 20 ms steps: pays for the next 9 steps after the last single support, then stops
    assert vals[:9] == [1.0] * 9 and vals[-1] == 0.0
    env.scene["feet"].data.found = torch.tensor([[0, 1]])
    term(env, sensor_name="feet", height_sensor_name="h", command_name="twist")
    term.reset(torch.tensor([0]))
    env.scene["feet"].data.found = torch.tensor([[1, 1]])
    assert term(env, sensor_name="feet", height_sensor_name="h", command_name="twist").item() == 0.0


def test_single_support_needs_real_lift():
    shuffle = _env([[0.2, 0, 0]], found=[[1, 0]], heights=[[0.0, 0.005]])
    step = _env([[0.2, 0, 0]], found=[[1, 0]], heights=[[0.0, 0.015]])
    assert mdp.single_support(None, shuffle)(shuffle, sensor_name="feet", height_sensor_name="h", command_name="twist").item() == 0.0
    assert mdp.single_support(None, step)(step, sensor_name="feet", height_sensor_name="h", command_name="twist").item() == 1.0


class _Feet:
    def __init__(self, found):
        self.data = SimpleNamespace(found=torch.tensor(found)); self._prev = self.data.found.clone()
    def compute_first_contact(self, dt):
        first = (self.data.found > 0) & (self._prev == 0); self._prev = self.data.found.clone(); return first


def _peak_run(heights_mm):
    env = _env([[0.2, 0, 0]])
    env.scene["feet"] = _Feet([[1, 1]]); env.scene["h"] = SimpleNamespace(data=SimpleNamespace(heights=torch.zeros(1, 2)))
    term = mdp.swing_peak(None, env); total = 0.0
    seq = [([1, 0], [0, h / 1000]) for h in heights_mm] + [([1, 1], [0, 0])]
    for found, h in seq:
        env.scene["feet"].data.found = torch.tensor([found]); env.scene["h"].data.heights = torch.tensor([h])
        total += term(env, sensor_name="feet", height_sensor_name="h", command_name="twist").item()
    return total


def test_swing_peak_pays_lift_convexly_once_per_landing():
    assert abs(_peak_run([5, 10, 20, 10]) - 1.0) < 1e-6      # 20 mm peak = full score, paid at landing
    assert abs(_peak_run([2, 5, 3]) - 0.0625) < 1e-6        # 5 mm shuffle: (5/20)^2
    assert abs(_peak_run([10, 40, 5]) - 1.0) < 1e-6         # capped at 1

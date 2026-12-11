"""Unit tests for the run-4/5 walking rewards (mdp.track_yaw_velocity, mdp.single_support, mdp.swing_peak)."""

from types import SimpleNamespace

import torch

from mjlab_microduck.tasks import mdp

DT = 0.02


def _env(cmd, ang_vel_b=None):
    cmd = torch.tensor(cmd, dtype=torch.float32)
    scene = {}
    if ang_vel_b is not None:
        scene["robot"] = SimpleNamespace(data=SimpleNamespace(root_link_ang_vel_b=torch.tensor(ang_vel_b, dtype=torch.float32)))
    return SimpleNamespace(
        scene=scene,
        command_manager=SimpleNamespace(get_command=lambda name: cmd),
        num_envs=cmd.shape[0], device="cpu", step_dt=DT,
    )


class _Feet:
    """Contact sensor stand-in with mjlab's air-time bookkeeping (last_air_time set on touchdown)."""

    def __init__(self, n):
        z = torch.zeros(n, 2)
        self.data = SimpleNamespace(found=torch.ones(n, 2, dtype=torch.int64), current_air_time=z.clone(), last_air_time=z.clone())
        self._first = torch.zeros(n, 2, dtype=torch.bool)

    def set(self, found):
        found = torch.tensor(found)
        contact = found > 0
        self._first = contact & (self.data.current_air_time > 0)
        self.data.last_air_time = torch.where(self._first, self.data.current_air_time, self.data.last_air_time)
        self.data.current_air_time = torch.where(contact, torch.zeros_like(self.data.current_air_time), self.data.current_air_time + DT)
        self.data.found = found

    def compute_first_contact(self, dt):
        return self._first


def _rollout(term_cls, frames, cmd=(0.2, 0, 0), **kw):
    """frames: list of (found [L, R], heights_m [L, R]) for one env. Returns the per-step rewards."""
    env = _env([list(cmd)])
    env.scene["feet"] = _Feet(1)
    env.scene["h"] = SimpleNamespace(data=SimpleNamespace(heights=torch.zeros(1, 2)))
    term = term_cls(None, env)
    out = []
    for found, h in frames:
        env.scene["feet"].set([found]); env.scene["h"].data.heights = torch.tensor([h], dtype=torch.float32)
        out.append(term(env, sensor_name="feet", height_sensor_name="h", command_name="twist", **kw).item())
    return out, term, env


def _walk(seconds=3.0, swing=0.2, stance=0.05, lift=0.02):
    """Alternating gait: left swings, short double support, right swings, ..."""
    frames, n_sw, n_ds = [], round(swing / DT), round(stance / DT)
    while len(frames) * DT < seconds:
        for foot in (0, 1):
            for k in range(n_sw):
                h = lift * (1 - abs(2 * (k + 0.5) / n_sw - 1))  # triangle up to `lift`
                found = [1, 1]; found[foot] = 0; hs = [0.0, 0.0]; hs[foot] = h
                frames.append((found, hs))
            frames += [([1, 1], [0.0, 0.0])] * n_ds
    return frames


def _tap(seconds=3.0, lift=0.02):
    """Run 4's exploit: right foot planted, left foot flicked up for 40 ms at ~9 Hz."""
    frames = []
    while len(frames) * DT < seconds:
        frames += [([0, 1], [lift, 0.0])] * 2 + [([1, 1], [0.0, 0.0])] * 3
    return frames


def test_yaw_tracking_ignores_roll_and_pitch_rate():
    still = _env([[0.2, 0.0, 0.5]], ang_vel_b=[[0.0, 0.0, 0.5]])
    rocking = _env([[0.2, 0.0, 0.5]], ang_vel_b=[[1.5, -1.0, 0.5]])
    a = mdp.track_yaw_velocity(still, std=0.7, command_name="twist")
    b = mdp.track_yaw_velocity(rocking, std=0.7, command_name="twist")
    assert torch.allclose(a, torch.ones(1)) and torch.allclose(b, torch.ones(1))
    off = mdp.track_yaw_velocity(_env([[0.2, 0.0, 0.5]], ang_vel_b=[[0.0, 0.0, 0.0]]), std=0.7, command_name="twist")
    assert off.item() < 0.65


def test_single_support_pays_a_walk_after_both_feet_step():
    r, _, _ = _rollout(mdp.single_support, _walk())
    assert r[0] == 0.0                    # no real step yet
    assert sum(r[-50:]) / 50 > 0.95       # steady walking pays ~1 every step


def test_single_support_pays_nothing_for_standing_or_zero_command():
    stand = [([1, 1], [0.0, 0.0])] * 100
    assert sum(_rollout(mdp.single_support, stand)[0]) == 0.0
    assert sum(_rollout(mdp.single_support, _walk(), cmd=(0, 0, 0))[0]) == 0.0


def test_single_support_rejects_one_foot_tapping():
    """Run 4 (3wsgi51f@2750) farmed the first version this way."""
    assert sum(_rollout(mdp.single_support, _tap())[0]) == 0.0


def test_single_support_rejects_shuffle_and_one_leg_balance():
    assert sum(_rollout(mdp.single_support, _walk(lift=0.005))[0]) == 0.0
    r, _, _ = _rollout(mdp.single_support, _walk(2.0) + [([1, 0], [0.0, 0.02])] * 60)
    assert r[-1] == 0.0                   # held a foot up for 1.2 s: stops paying


def test_single_support_reset_forgets_steps():
    r, term, env = _rollout(mdp.single_support, _walk())
    assert r[-1] == 1.0
    term.reset(torch.tensor([0]))
    env.scene["feet"].set([[1, 0]]); env.scene["h"].data.heights = torch.tensor([[0.0, 0.02]])
    assert term(env, sensor_name="feet", height_sensor_name="h", command_name="twist").item() == 0.0


def test_swing_peak_pays_lift_convexly_times_swing_duration():
    one = lambda lift_mm, n: [([0, 1], [lift_mm / 1000 * (k + 1) / n, 0.0]) for k in range(n)] + [([1, 1], [0.0, 0.0])]
    r20, _, _ = _rollout(mdp.swing_peak, one(20, 10))     # 0.2 s swing to 20 mm
    assert abs(sum(r20) - 0.2) < 1e-6
    r5, _, _ = _rollout(mdp.swing_peak, one(5, 10))       # 5 mm: (5/20)^2
    assert abs(sum(r5) - 0.0625 * 0.2) < 1e-6
    r40, _, _ = _rollout(mdp.swing_peak, one(40, 10))     # height capped at the target
    assert abs(sum(r40) - 0.2) < 1e-6
    rlong, _, _ = _rollout(mdp.swing_peak, one(20, 25))   # 0.5 s swing: duration capped at 0.3 s
    assert abs(sum(rlong) - 0.3) < 1e-6


def test_swing_peak_ignores_flicks_and_does_not_grow_with_step_rate():
    assert sum(_rollout(mdp.swing_peak, _tap())[0]) == 0.0
    slow = sum(_rollout(mdp.swing_peak, _walk(swing=0.3, stance=0.06))[0])
    fast = sum(_rollout(mdp.swing_peak, _walk(swing=0.12, stance=0.04))[0])
    assert fast <= slow * 1.05            # pay per second is set by time spent swinging, not by landings

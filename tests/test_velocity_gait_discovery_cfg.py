"""Run 3 settings that let the walking policy discover a gait on the Feetech build.

Run 2 (Kaggle, 2026-12-09) stood and shuffled instead of stepping. Each value here
is explained in microduck_velocity_env_cfg.py next to where it is set.
"""

import math

from mjlab_microduck.tasks import microduck_velocity_env_cfg as vel


def _cfg():
    return vel.make_microduck_velocity_env_cfg()


def test_exploration_noise_sized_for_stiff_servos():
    assert vel.MicroduckRlCfg.actor.distribution_cfg["init_std"] == 0.2


def test_action_rate_held_low_until_gait_can_appear():
    stages = _cfg().curriculum["action_rate_weight"].params["weight_stages"]
    first_increase = next(s["step"] for s in stages if s["weight"] != -0.1)
    assert first_increase >= 1500 * vel.NUM_STEPS_PER_ENV
    assert stages[-1]["weight"] == -1.0
    weights = [s["weight"] for s in stages]
    assert weights == sorted(weights, reverse=True)


def test_servo_and_foot_randomization_narrowed():
    assert vel.KP_RANDOMIZATION_RANGE == (0.85, 1.15)
    assert vel.JOINT_FRICTION_RANDOMIZATION_RANGE == (0.8, 1.25)
    assert vel.ARMATURE_RANDOMIZATION_RANGE == (0.85, 1.2)
    assert _cfg().events["foot_friction"].params["ranges"] == (0.6, 1.3)


def test_standing_still_pays_less_under_a_walk_command():
    std = _cfg().rewards["track_linear_velocity"].params["std"]
    assert std == 0.25
    assert math.exp(-0.15**2 / std**2) < 0.75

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
    r = _cfg().rewards["track_linear_velocity"]
    assert r.params["std"] == 0.15 and r.weight == 4.0
    # standing under a 0.25 m/s command keeps < 10 % of the speed reward
    assert math.exp(-0.25**2 / r.params["std"] ** 2) < 0.1


def test_run4_step_rewards_wired():
    from mjlab_microduck.tasks import mdp
    c = _cfg()
    assert c.rewards["track_angular_velocity"].func is mdp.track_yaw_velocity
    assert c.rewards["single_support"].func is mdp.single_support and c.rewards["single_support"].weight == 1.0
    assert c.rewards["single_support"].params["min_clear"] == 0.01
    assert c.rewards["swing_peak"].func is mdp.swing_peak and c.rewards["swing_peak"].weight == 100.0
    assert c.rewards["swing_peak"].params["target"] == vel.SWING_TARGET_HEIGHT == 0.02
    assert c.rewards["pose"].weight == 0.5
    sw = c.rewards["pose"].params["std_walking"]
    assert sw[r".*hip_roll.*"] == 0.2 and sw[r".*knee.*"] == 0.6
    assert c.rewards["pose"].params["std_standing"][r".*hip_roll.*"] == 0.05

"""Arm A of the walk A/B: the ORIGINAL Microduck's reference-free velocity recipe
on the no-battery (tethered) robot.

Task ids: Mjlab-Velocity-Flat-Backlash-MicroDuck-NoBatt and its -LightDR twin
(registered in tasks/__init__.py). 51-D actor, no gait clock, no reference gait.
Gated by the pre-training gate's model checks (pretrain_gate.py). Kill criteria:
scripts/walk_kill_criteria.py.

Built on make_microduck_velocity_env_cfg, so robot actuators, DR, obs, noise and
delays are this branch's. Three groups of differences from that cfg, each a named
constant below so one can be changed per run:

1. ROBOT: the plain or LightDR robot entity (swap_to_nobatt, shared with the
   phase-walk tasks); model, floor sensor and spawn height are the base's.

2. ORIGINAL: reward values this branch's velocity cfg had changed between
   2026-12-09 and 12-11 (runs 3 and 4, on the robot 240 g heavier, the unfitted
   servo model and the edge soles) are put back to the original's
   (pollen-robotics/microduck_rl microduck_velocity_env_cfg.py, the recipe whose
   policy walks on the original robot). The two stepping rewards added then
   (single_support, swing_peak) are removed.

3. FITTED: numbers of the original recipe that were tuned for the original robot
   and do not fit this one. Each is derived from a measurement of this robot's
   model, written next to the constant. docs: the session report of 2026-12-20.

Not changed from this branch's cfg although the original differs (they model the
servo and the robot, not the task): DR ranges, joint_pos noise, init_std 0.2
(action noise that saturates the ST3215 at 9.5 deg of error at P32), air-time
window and angular-momentum weight (both scaled by leg length / mass already).
"""

import math
from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_phase_walk_env_cfg import LIGHT_DR_SCALE, apply_light_dr
from mjlab_microduck.tasks.microduck_phase_walk_nobatt_env_cfg import nobatt_robot_cfg, swap_to_nobatt
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    NUM_STEPS_PER_ENV,
    MicroduckRlCfg,
    make_microduck_velocity_env_cfg,
)

# --------------------------------------------------------------------------- #
# 2. ORIGINAL: the original recipe's values (this branch's value in brackets).
# --------------------------------------------------------------------------- #
ORIGINAL_POSE_WEIGHT = 1.0                 # [0.5]
ORIGINAL_LIN_VEL_WEIGHT = 2.0              # [4.0]
ORIGINAL_YAW_FUNC = mdp.track_angular_velocity   # mjlab's [microduck_mdp.track_yaw_velocity]
ORIGINAL_YAW_WEIGHT = 2.0
ORIGINAL_ACTION_RATE_STAGES = (            # iteration, weight  [ramp moved to 1500-3500]
    (0, -0.1), (500, -0.2), (750, -0.4), (1000, -0.6), (1250, -0.8), (1500, -1.0),
)
REMOVED_REWARDS = ("single_support", "swing_peak")   # added in run 4; not in the original

# --------------------------------------------------------------------------- #
# 3. FITTED to this robot. Leg length hip-pitch to ankle at HOME: 105.8 mm;
#    joint room at HOME from the CAD limits (robot_walk_nobatt.xml), measured
#    2026-12-20 with scripts/walk_fit_numbers.py.
# --------------------------------------------------------------------------- #
# Foot lift. The backward knee has 27.6 deg of bend past HOME before its CAD limit:
# 9.8 mm of leg shortening at the limit, 5.6 mm staying 10 deg clear of it (the
# kill criterion), plus at most 3.7 mm from straightening the stance leg. The
# original's 20 mm target (25 % of ITS leg, with 90 deg of knee room) cannot be
# reached here; a target above what the robot can do pays the policy for parking the
# knee on its stop. The reward measures sole height above the floor, which is leg
# shortening PLUS the stance leg's stretch and the trunk rocking onto the stance
# foot: 5.6 + 3.7 = 9.3 mm from the legs alone, and the scripted-gait search
# (2026-12-20, 0.50 s cycle, deployment sim, every leg joint >= 9.7 deg from its
# limit, joint speed <= 2.7 rad/s) measured 9.8-10.4 mm stepping in place and
# 8.4-8.9 mm at full stride. 9 mm = that; the first version's 6 mm counted the
# swing knee alone.
SWING_TARGET_HEIGHT = 0.009

# Joint-limit margin. The original never needed one (knee +-90 deg about a HOME of
# 0). Here the only way to more lift is into the knee stop, and mjlab's
# dof_pos_limits only fires in the last 7.5 % of a joint's range. L1 on every leg
# joint inside 10 deg of its hard limit (the kill criterion's margin). Weight:
# a knee resting ON its stop (10 deg in) costs 1.75 per step, more than air_time
# (weight 3, ~0.2-0.6 per step for a walking gait) can pay for the extra lift.
# The one reward term this task adds to the original's set.
LIMIT_MARGIN_RAD = math.radians(10.0)
LIMIT_MARGIN_WEIGHT = -10.0
LEG_JOINTS = (r"^(left|right)_(hip_yaw|hip_roll|hip_pitch|knee|ankle)$",)

# Walking pose tolerances (std_walking, rad). The original's hip_roll 0.05 held the
# original duck's toe-in stance; this robot's feet are 124 mm apart and the
# scripted gait that walks under the gate's limits (search_phase_gait.py, 2026-12-20)
# sways the hip roll by HIP_ROLL_SWAY. The others are the original's: the knee
# (0.4 rad = 23 deg) already exceeds the 17.6 deg the knee may use.
STD_WALKING = {
    r".*hip_yaw.*": 0.3,
    r".*hip_roll.*": 0.15,   # original 0.05
    r".*hip_pitch.*": 0.4,
    r".*knee.*": 0.4,
    r".*ankle.*": 0.25,
}

# Command ranges (original: vx +-0.4, vy +-0.3, wz +-1.0).
#  vx: a swing that covers 40 % of the cycle moves the foot forward, relative to the
#      hip, at 1.5 v on average and 2.36 v at its peak (cosine profile); at the
#      gate's joint-speed cap (5.55 rad/s = half the ST3215-HS no-load speed) on a
#      105.8 mm leg that is v = 5.55 x 0.1058 / 2.36 = 0.25 m/s.
#  vy: the hip roll has 20.5 deg inward / 23 deg outward at HOME; staying 10 deg
#      clear leaves 10.5 / 13 deg = 19 + 24 mm of sideways foot travel per cycle,
#      0.086 m/s at a 0.5 s cycle.
#  wz: the hip yaw has 24.5 / 29 deg; 10 deg clear leaves 14.5 + 19 deg per cycle =
#      1.17 rad/s at a 0.5 s cycle; 70 % of that.
CMD_VX = (-0.25, 0.25)
CMD_VY = (-0.08, 0.08)
CMD_WZ = (-0.8, 0.8)
# mjlab's forward bucket forces vx >= 0.3 m/s on its envs: above CMD_VX. The stock
# task has 20 % of envs in it (so did every reference-free run of 2026-12-11).
REL_FORWARD_ENVS = 0.0
# Tracking widths scale with the command range they have to resolve: the original's
# std 0.316 m/s at +-0.4 m/s leaves a robot standing still under the top command
# 20 % of the reward; the same std at +-0.25 would leave it 53 %.
LIN_VEL_STD = round(math.sqrt(0.1) * CMD_VX[1] / 0.4, 3)   # 0.198 m/s
YAW_VEL_STD = round(math.sqrt(0.5) * CMD_WZ[1] / 1.0, 3)   # 0.566 rad/s


def make_microduck_velocity_nobatt_env_cfg(
    play: bool = False,
    rough: bool = False,
    light_dr: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_velocity_env_cfg(play=play, rough=rough)

    # === 2. the original's reward values ===
    r = cfg.rewards
    for name in REMOVED_REWARDS:
        del r[name]
    r["pose"].weight = ORIGINAL_POSE_WEIGHT
    r["track_linear_velocity"].weight = ORIGINAL_LIN_VEL_WEIGHT
    r["track_angular_velocity"].func = ORIGINAL_YAW_FUNC
    r["track_angular_velocity"].weight = ORIGINAL_YAW_WEIGHT
    term = cfg.curriculum["action_rate_weight"]
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=term.func,
        params={**term.params, "weight_stages": [{"step": it * NUM_STEPS_PER_ENV, "weight": w}
                                                  for it, w in ORIGINAL_ACTION_RATE_STAGES]},
    )

    # === 3. fitted to this robot ===
    r["track_linear_velocity"].params["std"] = LIN_VEL_STD
    r["track_angular_velocity"].params["std"] = YAW_VEL_STD
    r["pose"].params["std_walking"] = dict(STD_WALKING)
    r["pose"].params["std_running"] = dict(STD_WALKING)
    r["foot_clearance"].params["target_height"] = SWING_TARGET_HEIGHT
    r["foot_swing_height"].params["target_height"] = SWING_TARGET_HEIGHT
    r["joint_limit_margin"] = RewardTermCfg(
        func=microduck_mdp.joint_pos_limit_proximity,
        weight=LIMIT_MARGIN_WEIGHT,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS), "margin": LIMIT_MARGIN_RAD},
    )
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = CMD_VX
    twist.ranges.lin_vel_y = CMD_VY
    twist.ranges.ang_vel_z = CMD_WZ
    twist.rel_forward_envs = REL_FORWARD_ENVS

    # === 1. the robot ===
    if light_dr:
        apply_light_dr(cfg)
        # The velocity task ramps the two CoM ranges by curriculum (the phase-walk task
        # has no curricula), and a curriculum stage overwrites the event's range:
        # the stages are narrowed with it.
        for name in ("com_range", "head_com_range"):
            term = cfg.curriculum[name]
            stages = [{**s, "range": s["range"] * LIGHT_DR_SCALE} for s in term.params["range_stages"]]
            cfg.curriculum[name] = CurriculumTermCfg(func=term.func, params={**term.params, "range_stages": stages})
    swap_to_nobatt(cfg, light_dr=light_dr)
    return cfg


MicroduckVelocityNoBattRlCfg = replace(
    MicroduckRlCfg,
    experiment_name="velocity_nobatt",
    run_name="velocity_nobatt",
)
MicroduckVelocityNoBattLightDrRlCfg = replace(
    MicroduckRlCfg,
    experiment_name="velocity_nobatt_lightdr",
    run_name="velocity_nobatt_lightdr",
)

__all__ = [
    "make_microduck_velocity_nobatt_env_cfg",
    "nobatt_robot_cfg",
    "MicroduckVelocityNoBattRlCfg",
    "MicroduckVelocityNoBattLightDrRlCfg",
]

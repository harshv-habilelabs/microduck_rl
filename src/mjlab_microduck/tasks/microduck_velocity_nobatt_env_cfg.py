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

4. POSE G (user decision 2026-12-21: "train in pose G"; standing = walking at zero
   speed, so there is no separate stand task): the default joint pose (action offset,
   pose reward, standing envs) is microduck_constants.POSE_G_RAD, the robot's
   deploy/pose_G.json, and every episode spawns in it with flat soles
   (NOBATT_G_BASE_PITCH / NOBATT_G_TRUNK_Z).

5. HEAD LOOK (2026-12-21, for the show: see a person, look at them, turn, walk a
   little): the original's head_pose command, its reward (head_pose_tracking, std
   0.5, weight 2) and its DC-bias term (head_pose_bias, ramped 0 -> 3 over iterations
   600-1500), its range curriculum (5 % -> 100 % of each cap by iteration 2000) and a
   small non-zero range from step 0, plus exact-zero samples (HEAD_LOOK_ZERO_PROB).
   Commanded: neck_pitch, head_pitch, head_yaw (deltas from the default pose);
   head_roll is held at the default pose (not an input). OBS: 51 + 3 = 54,
   [... twist 3, head_look 3]. Caps: head pitch / yaw the original's (+-1.10 / +-1.40
   rad, inside our joint ranges and the collision map cad/head_pose_map.json); NECK
   pitch only +-0.26 rad (+-15 deg), the range measured on the robot (tip windows at
   neck -15/0/+15): the 205 g head on its 122 mm lever moves the fore-aft tip window
   ~3 deg per 15 deg of neck, and the window is 14 deg wide, so the original's +-1.10
   would carry the CoM past the feet. Head servos (SCS0009) are the datasheet model.

Not changed from this branch's cfg although the original differs (they model the
servo and the robot, not the task): DR ranges, joint_pos noise, init_std 0.2
(action noise that saturates the ST3215 at 9.5 deg of error at P32), air-time
window and angular-momentum weight (both scaled by leg length / mass already).
"""

import math
from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg, ObservationTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp

from mjlab_microduck.robot.microduck_constants import (
    NOBATT_BACKLASH_G_FRAME,
    NOBATT_G_BASE_PITCH,
    NOBATT_G_TRUNK_Z,
    POSE_G_RAD,
)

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
# Foot lift. (2026-12-21: with the measured knee stop and pose G the knee keeps 25.7 mm
# of lift at a 10 deg margin; the scripted-gait measurement below, at 2.7 rad/s,
# under the 3.64 rad/s cap, still says what a 0.5 s cycle reaches: kept at 9 mm.)
# Original 2026-12-20 reasoning: the backward knee had 27.6 deg of bend past HOME before its CAD limit:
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

# Command ranges (original: vx +-0.4, vy +-0.3, wz +-1.0). Re-checked 2026-12-21 in
# POSE G on the refit servo and the measured hip-roll stops (scripts/walk_fit_numbers.py
# --robot nobatt_g):
#  vx: a swing that covers 40 % of the cycle moves the foot forward, relative to the
#      hip, at 1.5 v on average and 2.36 v at its peak (cosine profile); at the
#      gate's joint-speed cap (3.64 rad/s = half the refit ST3215-HS no-load speed,
#      7.28 rad/s; robot_facts st3215_no_load_speed_rad_s) on pose G's 99.3 mm leg
#      that is v = 3.64 x 0.0993 / 2.36 = 0.153 m/s. (Was 0.25 from the datasheet
#      speed, 5.55 rad/s, and the friend pose's 105.8 mm leg.)
#  vy: hip roll kept 10 deg from its measured stops in G -> 0.083 m/s at a 0.5 s
#      cycle (the measured stops widened the room; 0.08 now fits under it).
#  wz: the hip yaw kept 10 deg clear -> 1.45 rad/s at a 0.5 s cycle; 0.8 is 55 %.
CMD_VX = (-0.15, 0.15)
CMD_VY = (-0.08, 0.08)
CMD_WZ = (-0.8, 0.8)
# mjlab's forward bucket forces vx >= 0.3 m/s on its envs: above CMD_VX. The stock
# task has 20 % of envs in it (so did every reference-free run of 2026-12-11).
REL_FORWARD_ENVS = 0.0
# Tracking widths scale with the command range they have to resolve: the original's
# std 0.316 m/s at +-0.4 m/s leaves a robot standing still under the top command
# 20 % of the reward; the same std at +-0.25 would leave it 53 %.
# --------------------------------------------------------------------------- #
# 5. HEAD LOOK (module docstring). Command order = the original's head_pose:
#    [neck_pitch, head_pitch, head_yaw, head_roll], deltas from the default pose.
# --------------------------------------------------------------------------- #
HEAD_LOOK_DIMS = (0, 1, 2)            # the observed / commanded dims; head_roll stays 0
HEAD_LOOK_CAPS = (0.26, 1.10, 1.40)   # final +- range per commanded dim, rad
HEAD_LOOK_FRACTIONS = ((0, 0.05), (500, 0.15), (1000, 0.35), (1500, 0.65), (2000, 1.0))  # the original's stages
HEAD_LOOK_ZERO_PROB = 0.25            # exact-zero samples: the deployment idle head
HEAD_LOOK_RESAMPLE_S = (2.0, 5.0)     # the original's
HEAD_LOOK_WEIGHT = 2.0                # the original's head_pose_tracking
HEAD_LOOK_STD = 0.5
HEAD_BIAS_STAGES = ((0, 0.0), (600, 1.0), (1000, 2.0), (1500, 3.0))   # the original's head_pose_bias ramp


def head_look_ranges(frac: float) -> tuple:
    caps = (*HEAD_LOOK_CAPS, 0.0)
    return tuple((-round(frac * c, 4), round(frac * c, 4)) for c in caps)


LIN_VEL_STD = round(math.sqrt(0.1) * CMD_VX[1] / 0.4, 3)   # 0.198 m/s
YAW_VEL_STD = round(math.sqrt(0.5) * CMD_WZ[1] / 1.0, 3)   # 0.566 rad/s


# --------------------------------------------------------------------------- #
# STOP RULES (docs/walk_stop_rules.md), written before the run. Deterministic evals
# (scripts/eval_walk.py: mean action, the training randomisation, pushes and head-look
# commands, 256 envs x 1000 steps = 20 s) at STOP_ITERATIONS; the notebook stops the
# run at the first line it misses. Every line is a fraction of the ZERO-ACTION robot
# (holds pose G, does nothing) measured the same way, on the same GPU, by the
# notebook before training (BASELINE_RUNS): the robot that does nothing is the line
# a policy must beat, then beat by a margin.
# --------------------------------------------------------------------------- #
STOP_ITERATIONS = (1000, 1500, 2000, 3000, 4000, 5000)
#: (name, split, iteration) of the zero-action evals; iteration sets the curricula
#: (CoM randomisation final from 1500, head-look ranges final from 2000).
BASELINE_RUNS = (("standing_1000", "standing", 1000), ("standing_2000", "standing", 2000),
                 ("moving_2000", "moving", 2000), ("turning_2000", "turning", 2000))
MIN_FELL_LINE = 2        # envs of 256: a fall line never goes below this (DR tails)
MIN_DRIFT_LINE_MM = 50.0


def stop_rules(base: dict) -> list[dict]:
    """The lines, from the zero-action evals `base` = {name: EVAL dict} of BASELINE_RUNS.

    standing (zero command, pushes): falls <= 1.0 x zero-action by 1000, 0.5 x by 2000,
      0.25 x from 3000 (never below MIN_FELL_LINE); from 2000 the trunk travels no more
      than 2 x the zero-action drift (>= 50 mm) in 20 s: zero command means stand.
    moving (training command mix): from 1500 speed error <= 0.8 x standing still's,
      from 3000 <= 0.5 x; falls <= zero-action, then half from 3000; from 3000 head-look
      error <= 0.5 x the zero-action robot's (which does not move its head).
    turning (on the spot): from 1500 yaw-rate error <= 0.8 x standing still's, from
      3000 <= 0.5 x; falls as moving.
    """
    def fell(name, frac):
        return max(int(frac * base[name]["envs_fell"]), MIN_FELL_LINE)

    def stand_name(it):
        return "standing_1000" if it < 1500 else "standing_2000"

    rules = []

    def add(it, split, metric, line, why):
        rules.append(dict(iteration=it, split=split, metric=metric, max=line, why=why))

    for it in STOP_ITERATIONS:
        f = 1.0 if it < 2000 else 0.5 if it < 3000 else 0.25
        add(it, "standing", "envs_fell", fell(stand_name(it), f), f"standing falls <= {f} x zero-action")
        if it >= 2000:
            add(it, "standing", "drift_mm", round(max(2 * base["standing_2000"]["drift_mm"], MIN_DRIFT_LINE_MM), 1),
                "zero command means stand: no walking away")
        if it >= 1500:
            f = 0.8 if it < 3000 else 0.5
            add(it, "moving", "lin_err", round(f * base["moving_2000"]["lin_err"], 4), f"speed error <= {f} x standing still's")
            add(it, "turning", "yaw_err", round(f * base["turning_2000"]["yaw_err"], 4), f"turn-rate error <= {f} x standing still's")
            g = 1.0 if it < 3000 else 0.5
            add(it, "moving", "envs_fell", fell("moving_2000", g), f"moving falls <= {g} x zero-action")
            add(it, "turning", "envs_fell", fell("turning_2000", g), f"turning falls <= {g} x zero-action")
        if it >= 3000:
            add(it, "moving", "head_err", round(0.5 * base["moving_2000"]["head_err"], 4), "head looks where commanded: <= 0.5 x a still head's error")
    return sorted(rules, key=lambda r: (r["iteration"], r["split"], r["metric"]))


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

    # === 4. pose G ===
    apply_pose_g(cfg)

    # === 5. head look ===
    apply_head_look(cfg)
    return cfg


def apply_head_look(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
    """The original's head_pose command, reward and curricula on the commanded dims."""
    cfg.commands["head_look"] = microduck_mdp.UniformPoseCommandCfg(
        resampling_time_range=HEAD_LOOK_RESAMPLE_S,
        ranges=head_look_ranges(HEAD_LOOK_FRACTIONS[0][1]),
        zero_command_prob=HEAD_LOOK_ZERO_PROB,
        pair_map=microduck_mdp.PairMapCfg(),   # neck / head pitch kept collision-free
    )
    for group in ("actor", "critic"):
        cfg.observations[group].terms["head_look"] = ObservationTermCfg(
            func=microduck_mdp.generated_commands_dims,
            params={"command_name": "head_look", "dims": HEAD_LOOK_DIMS},
        )
    r = cfg.rewards
    del r["head_home"]
    r["head_pose_tracking"] = RewardTermCfg(
        func=microduck_mdp.head_pose_tracking, weight=HEAD_LOOK_WEIGHT,
        params={"command_name": "head_look", "std": HEAD_LOOK_STD},
    )
    r["head_pose_bias"] = RewardTermCfg(
        func=microduck_mdp.head_pose_bias_penalty, weight=0.0,
        params={"command_name": "head_look", "tau_s": 1.0},
    )
    cfg.curriculum["head_look_range"] = CurriculumTermCfg(
        func=microduck_mdp.pose_command_range_curriculum,
        params={"command_name": "head_look",
                "range_stages": [{"step": it * NUM_STEPS_PER_ENV, "ranges": head_look_ranges(f)}
                                 for it, f in HEAD_LOOK_FRACTIONS]},
    )
    cfg.curriculum["head_pose_bias_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={"reward_name": "head_pose_bias",
                "weight_stages": [{"step": it * NUM_STEPS_PER_ENV, "weight": w} for it, w in HEAD_BIAS_STAGES]},
    )
    return cfg


def pose_g_robot_cfg(light_dr: bool = False):
    """The backlash robot the registered -Backlash- tasks swap in, with pose G as its
    default pose (make_backlash_variant replaces the robot entity after the factory)."""
    robot = nobatt_robot_cfg(light_dr=light_dr)
    return replace(robot, init_state=NOBATT_BACKLASH_G_FRAME)


def apply_pose_g(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
    """Default pose and spawn = pose G (backlash hinges, if any, stay at 0)."""
    robot = cfg.scene.entities["robot"]
    pos = dict(robot.init_state.joint_pos)
    for name, value in POSE_G_RAD.items():
        key = rf"^{name}$"
        assert key in pos, f"{key} not in the robot's default pose"
        pos[key] = value
    cfg.scene.entities = {**cfg.scene.entities,
                          "robot": replace(robot, init_state=replace(robot.init_state, joint_pos=pos))}
    pr = cfg.events["reset_base"].params["pose_range"]
    lo, hi = pr["z"]   # keep the base's spawn span above flat feet (5 mm; LightDR 2.5 mm)
    pr["z"] = (NOBATT_G_TRUNK_Z, NOBATT_G_TRUNK_Z + (hi - lo))
    pr["pitch"] = (NOBATT_G_BASE_PITCH, NOBATT_G_BASE_PITCH)
    return cfg


MicroduckVelocityNoBattRlCfg = replace(
    MicroduckRlCfg,
    experiment_name="velocity_nobatt",
    run_name="velocity_nobatt",
    max_iterations=5000,
)
MicroduckVelocityNoBattLightDrRlCfg = replace(
    MicroduckRlCfg,
    experiment_name="velocity_nobatt_lightdr",
    run_name="velocity_nobatt_lightdr",
)

__all__ = [
    "apply_head_look",
    "apply_pose_g",
    "pose_g_robot_cfg",
    "make_microduck_velocity_nobatt_env_cfg",
    "nobatt_robot_cfg",
    "MicroduckVelocityNoBattRlCfg",
    "MicroduckVelocityNoBattLightDrRlCfg",
]

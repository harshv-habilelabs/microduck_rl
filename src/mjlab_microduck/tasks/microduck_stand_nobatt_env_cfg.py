"""Standing balance on the NO-BATTERY robot: stand still, recover from pushes and leans.

Task ids (registered in tasks/__init__.py, backlash robot only, like the walk):
  Mjlab-Stand-Flat-Backlash-MicroDuck-NoBatt            full DR
  Mjlab-Stand-Flat-Backlash-MicroDuck-NoBatt-LightDR    physical DR halved (the
      deployed walk's DR set, Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-NoBatt-LightDR)

Why (2026-12-19): the robot needs a switchable policy set (stand / walk / get-up). The
phase walk stands under the zero command, but it is a walk policy that was never pushed;
this is a dedicated stand-and-recover policy.

RUNTIME CONTRACT = the deployed phase walk's, unchanged, so deploy/harness.py can swap the
ONNX with no code change:
  - actor obs 63-D: the 61-D vector + [sin, cos] of the gait phase appended last;
  - action 14-D, same joint order, same scale, same HOME offsets (NOBATT HOME);
  - THE STAND POLICY EXPECTS twist = [0, 0, 0] AND phase = [0, 0]. That is exactly what
    the harness already sends under the zero command (phase_obs is [0, 0] while
    max|twist| <= zero_command_eps), and what this env's obs term computes: the twist
    command here is ALWAYS the exact zero, so the phase slot is always [0, 0] in training.
    Any other twist / phase input is out of distribution for this policy.
  - head_pose / body_pose command slots: the walk's tiny stage-0 ranges (inputs alive,
    head follows small commands); feed zeros for a neutral head.

Built on make_microduck_phase_walk_nobatt_env_cfg, so robot model, actuators, DR, obs noise,
obs delays, encoder bias, terminations, NaN guards and LightDR handling are the walk's.
Differences (everything else is the walk task):
  1. commands: twist is always zero (rel_standing_envs = 1).
  2. rewards: a standing set (REWARD_WEIGHTS) - no imitation, no velocity commands.
  3. pushes ON, ramped (PUSH_STAGES): linear kicks in x/y plus roll/pitch angular kicks
     (a "lean": the hand that tips the trunk), every PUSH_INTERVAL_S.
  4. spawn perturbations: small trunk roll/pitch, a base velocity, leg joint offsets.
  5. servo command delay widened to STAND_DELAY_MIN/MAX_LAG (one deliberate change, below).
  6. servo_speed_excess: a cost on leg joint speed above what the real ST3215-HS reach.
"""

from copy import deepcopy
from dataclasses import replace

import torch
from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg, mdp
from mjlab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks import microduck_phase_walk_env_cfg as _phase
from mjlab_microduck.tasks.microduck_phase_walk_env_cfg import MicroduckPhaseWalkRlCfg
from mjlab_microduck.tasks.microduck_phase_walk_nobatt_env_cfg import (
    make_microduck_phase_walk_nobatt_env_cfg,
    nobatt_robot_cfg,
)

# --------------------------------------------------------------------------- #
# Servo command delay, physics steps of 5 ms: 20-55 ms (the walk trains 10-30 ms,
# motors.DELAY_MIN_LAG/MAX_LAG). Measured on the built robot 2026-12-19: the ST3215-HS
# legs start moving ~45 ms after a command. Standing balance is a fast feedback loop, so
# it trains across the measured value with margin both sides. Stand task only; the
# global motor constants are not touched (another session refits the servo model).
# --------------------------------------------------------------------------- #
STAND_DELAY_MIN_LAG = 4
STAND_DELAY_MAX_LAG = 11

# Real ST3215-HS joints saturate near 2.5 rad/s (and ~50 rad/s^2) on the robot
# (2026-12-19); the sim servo model, fitted to the datasheet no-load speed, does not
# stop there. Leg joint speed above the limit is charged (squared excess), so recovery
# does not rely on motions the real servos cannot make.
SERVO_SPEED_LIMIT = 2.5  # rad/s
_LEG_JOINTS = (r"^(?!passive_|.*neck.*|.*head.*).*",)
_SERVO_JOINTS = (r"^(?!passive_).*",)

# Pushes. Velocity kicks ADDED to the trunk (mdp.push_by_setting_velocity), m/s and rad/s.
# Steps = iteration x 24. Lateral kicks are the hard direction (124 mm stance).
PUSH_INTERVAL_S = (2.0, 4.0)
PUSH_INTERVAL_S_PLAY = (1.0, 2.0)


def _push(lin: float, ang: float) -> dict:
    return {"x": (-lin, lin), "y": (-lin, lin), "roll": (-ang, ang), "pitch": (-ang, ang)}


PUSH_STAGES = [
    {"step": 0, "velocity_range": _push(0.10, 0.3)},
    {"step": 200 * 24, "velocity_range": _push(0.20, 0.6)},
    {"step": 500 * 24, "velocity_range": _push(0.30, 1.0)},
    {"step": 900 * 24, "velocity_range": _push(0.40, 1.5)},
]

# Spawn perturbations (on top of the walk's 0-5 mm drop / LightDR 0-2.5 mm).
SPAWN_TILT_RAD = 0.05        # trunk roll / pitch, +-2.9 deg
SPAWN_LIN_VEL = 0.10         # trunk x / y velocity, m/s
SPAWN_LEG_OFFSET_RAD = 0.05  # leg joint offsets from HOME

# --------------------------------------------------------------------------- #
# Rewards (weight x raw per step). Positive mass ~6.5 at a perfect stand.
#   alive                1.0
#   stand_lin_vel        2.0   exp(-|ema(v_xy)|^2 / 0.1^2): back to rest after a push
#   stand_yaw_vel        1.0   same on yaw rate (std 0.35 rad/s)
#   pose                 1.0   legs near HOME (velocity task's std_standing Gaussians)
#   upright              1.0   trunk level (velocity task's term)
#   head_pose_tracking   0.5   only target for the 4 head joints
#   contact_match        0.5   phase-walk contact term under the zero command: each
#                              airborne foot-step costs 1 (stepping allowed when needed)
#   action_rate_l2      -0.5   the walk's value
#   servo_speed_excess   0 -> -0.5 by iter 1000   sum relu(|qd_leg| - 2.5)^2
#   dof_pos_limits      -1.0 / foot_slip -0.1 / self_collisions -1.0  (walk's)
# Sign check: every cost here is mjlab-style (>= 0, negative weight); contact_match
# is <= 0 under the zero command with a POSITIVE weight.
# --------------------------------------------------------------------------- #
LIN_VEL_STD = 0.1
YAW_VEL_STD = 0.35
VEL_TAU_S = 0.2
REWARD_WEIGHTS = {
    "alive": 1.0,
    "stand_lin_vel": 2.0,
    "stand_yaw_vel": 1.0,
    "pose": 1.0,
    "upright": 1.0,
    "head_pose_tracking": 0.5,
    "contact_match": 0.5,
    "action_rate_l2": -0.5,
    "servo_speed_excess": 0.0,  # ramped by SERVO_SPEED_WEIGHT_STAGES
    "dof_pos_limits": -1.0,
    "foot_slip": -0.1,
    "self_collisions": -1.0,
}
# servo_speed_excess is an attempt-tax: at a random init it cost 0.24 per episode-second
# against 0.18 for every positive term together (smoke test, 2026-12-19), i.e. a negative
# total that pays early falls. So it starts at 0 and comes in once standing exists.
SERVO_SPEED_WEIGHT_STAGES = [
    {"step": 0, "weight": 0.0},
    {"step": 300 * 24, "weight": -0.1},
    {"step": 600 * 24, "weight": -0.25},
    {"step": 1000 * 24, "weight": -0.5},
]


def servo_speed_excess(
    env: ManagerBasedRlEnv,
    limit: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=_LEG_JOINTS),
) -> torch.Tensor:
    """sum_j relu(|qd_j| - limit)^2 over the selected joints. Cost >= 0 (negative weight)."""
    asset: Entity = env.scene[asset_cfg.name]
    qd = asset.data.joint_vel[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(torch.clamp(qd.abs() - limit, min=0.0)), dim=1)


def _with_delay(robot_cfg, lo: int, hi: int):
    robot_cfg = deepcopy(robot_cfg)
    n = 0
    for act in robot_cfg.articulation.actuators:
        if hasattr(act, "delay_min_lag"):
            act.delay_min_lag, act.delay_max_lag = lo, hi
            n += 1
    assert n > 0, "no delayed actuator group found"
    return robot_cfg


def stand_robot_cfg(backlash: bool = True, light_dr: bool = False):
    """The no-battery robot with the stand task's command delay. Pass this one at
    registration: make_backlash_variant replaces the robot entity."""
    return _with_delay(nobatt_robot_cfg(backlash=backlash, light_dr=light_dr), STAND_DELAY_MIN_LAG, STAND_DELAY_MAX_LAG)


def make_microduck_stand_nobatt_env_cfg(
    play: bool = False,
    rough: bool = False,
    light_dr: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_phase_walk_nobatt_env_cfg(play=play, rough=rough, light_dr=light_dr)
    cfg.scene.entities = {**cfg.scene.entities, "robot": stand_robot_cfg(backlash=False, light_dr=light_dr)}

    # === Commands: the exact zero twist, always -> phase obs [0, 0] ===
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (0.0, 0.0)
    twist.ranges.lin_vel_y = (0.0, 0.0)
    twist.ranges.ang_vel_z = (0.0, 0.0)
    twist.rel_standing_envs = 1.0
    twist.rel_turn_in_place_envs = 0.0

    # === Rewards ===
    base = cfg.rewards
    rewards: dict[str, RewardTermCfg] = {}
    rewards["alive"] = RewardTermCfg(func=mdp.is_alive, weight=REWARD_WEIGHTS["alive"])
    rewards["stand_lin_vel"] = RewardTermCfg(
        func=microduck_mdp.track_lin_vel_xy_ema,
        weight=REWARD_WEIGHTS["stand_lin_vel"],
        params={"command_name": "twist", "std": LIN_VEL_STD, "tau_s": VEL_TAU_S},
    )
    rewards["stand_yaw_vel"] = RewardTermCfg(
        func=microduck_mdp.track_yaw_vel_ema,
        weight=REWARD_WEIGHTS["stand_yaw_vel"],
        params={"command_name": "twist", "std": YAW_VEL_STD, "tau_s": VEL_TAU_S},
    )
    # The walk factory dropped the velocity task's pose / upright terms; rebuild them
    # from a fresh velocity cfg so their per-robot params come along.
    vel = _phase.make_microduck_velocity_env_cfg(play=play, rough=rough)
    for name in ("pose", "upright"):
        term = deepcopy(vel.rewards[name])
        term.weight = REWARD_WEIGHTS[name]
        rewards[name] = term
    rewards["contact_match"] = base["contact_match"]
    rewards["contact_match"].weight = REWARD_WEIGHTS["contact_match"]
    rewards["servo_speed_excess"] = RewardTermCfg(
        func=servo_speed_excess,
        weight=REWARD_WEIGHTS["servo_speed_excess"],
        params={"limit": SERVO_SPEED_LIMIT, "asset_cfg": SceneEntityCfg("robot", joint_names=_LEG_JOINTS)},
    )
    for name in ("head_pose_tracking", "action_rate_l2", "dof_pos_limits", "foot_slip", "self_collisions"):
        rewards[name] = base[name]
        rewards[name].weight = REWARD_WEIGHTS[name]
    assert set(rewards) == set(REWARD_WEIGHTS)
    cfg.rewards = rewards

    # === Events ===
    cfg.events["push_robot"] = EventTermCfg(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=PUSH_INTERVAL_S_PLAY if play else PUSH_INTERVAL_S,
        params={
            "velocity_range": PUSH_STAGES[-1 if play else 0]["velocity_range"],
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    term = cfg.events["reset_base"]
    pose_range = {**term.params["pose_range"],
                  "roll": (-SPAWN_TILT_RAD, SPAWN_TILT_RAD), "pitch": (-SPAWN_TILT_RAD, SPAWN_TILT_RAD)}
    velocity_range = {**term.params.get("velocity_range", {}),
                      "x": (-SPAWN_LIN_VEL, SPAWN_LIN_VEL), "y": (-SPAWN_LIN_VEL, SPAWN_LIN_VEL)}
    cfg.events["reset_base"] = replace(
        term, params={**term.params, "pose_range": pose_range, "velocity_range": velocity_range})
    term = cfg.events["reset_robot_joints"]
    cfg.events["reset_robot_joints"] = replace(term, params={
        **term.params,
        "position_range": (-SPAWN_LEG_OFFSET_RAD, SPAWN_LEG_OFFSET_RAD),
        "asset_cfg": SceneEntityCfg("robot", joint_names=_LEG_JOINTS),
    })

    # === Curricula: push ramp only (the walk task kept none but terrain levels) ===
    if not play:
        cfg.curriculum["push_range"] = CurriculumTermCfg(
            func=microduck_mdp.push_curriculum,
            params={"event_name": "push_robot", "push_stages": PUSH_STAGES},
        )
        cfg.curriculum["servo_speed_weight"] = CurriculumTermCfg(
            func=microduck_mdp.reward_weight,
            params={"reward_name": "servo_speed_excess", "weight_stages": SERVO_SPEED_WEIGHT_STAGES},
        )
    else:
        cfg.rewards["servo_speed_excess"].weight = SERVO_SPEED_WEIGHT_STAGES[-1]["weight"]
    return cfg


MicroduckStandNoBattRlCfg = replace(
    MicroduckPhaseWalkRlCfg,
    experiment_name="stand_nobatt",
    run_name="stand_nobatt",
)
MicroduckStandNoBattLightDrRlCfg = replace(
    MicroduckPhaseWalkRlCfg,
    experiment_name="stand_nobatt_lightdr",
    run_name="stand_nobatt_lightdr",
)

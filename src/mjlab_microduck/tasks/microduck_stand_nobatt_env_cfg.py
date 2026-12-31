"""Standing balance in pose G: stand still, recover from pushes and leans.

Task ids (registered in tasks/__init__.py, backlash robot):
  Mjlab-Stand-Flat-Backlash-MicroDuck-NoBatt            full DR
  Mjlab-Stand-Flat-Backlash-MicroDuck-NoBatt-LightDR    physical DR halved

HISTORY. This task was removed on 2026-12-22 with the old standing pose ("standing is
walking at zero command"). It is back since 2026-12-31 as the first training target of
the simulator team, ported to the one robot of today: pose G (POSE_G_RAD), the rebuilt
masses and the measured motor. The reward set, the push ramp and the spawn noise are
the 2026-12-20 ones, unchanged. NOT re-measured on this model: the kill-criterion
episode lengths below. Measure them again before trusting a run against them.

REFERENCE-FREE. Built straight on the shared base (make_microduck_velocity_env_cfg): no
gait clock, no reference table, no imitation.

Inputs: the base's 51 (ang vel 3, gravity 3, joint pos 14, joint vel 14, last action 14,
twist 3) + 2 trailing zeros where a walk policy gets its gait phase. Action 14, offsets
from pose G. The twist command is ALWAYS the exact zero.

What differs from the base:
  1. commands: zero twist, always.
  2. rewards: the standing set (REWARD_WEIGHTS).
  3. pushes ON, ramped (PUSH_STAGES): linear kicks in x / y and roll / pitch rate kicks.
  4. spawn: pose G with flat feet, +- a small tilt, a base velocity and leg joint offsets.
  5. trunk y / z and head CoM +-5 mm, fixed. No randomisation curriculum.

ZERO ACTIONS on this model (2026-12-31, 64 envs, full randomisation, no pushes, plain
spawn): 58 stay up for 2 s; the 6 falls are forward within about 0.8 s. The same number
as on the old model (58 of 64 over 5 s). Not measured: with the task's perturbed spawn.

KILL CRITERION (2026-12-20, old model; see HISTORY). Mean episode length is in control
steps of 20 ms; an episode is 20 s = 1000 steps; a fall ends it:
  - by iteration 150: mean episode length >= 250 steps (5 s), push stage 1 (0.10 m/s);
  - by iteration 500: >= 900 steps (18 s) with push stage 2 (0.20 m/s, 0.6 rad/s);
  - by iteration 1500: >= 900 steps with push stage 4 (0.40 m/s, 1.5 rad/s).
A run that misses a line is stopped and the cause is looked for in the model or the
task, not patched with a reward. KILL_CRITERIA below is the same table.
"""

from copy import deepcopy
from dataclasses import replace

import torch
from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg, mdp
from mjlab.managers import CurriculumTermCfg, EventTermCfg, ObservationTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck.robot.microduck_constants import NOBATT_G_BASE_PITCH
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_phase_walk_env_cfg import apply_light_dr
from mjlab_microduck.tasks.microduck_phase_walk_nobatt_env_cfg import swap_to_nobatt
from mjlab_microduck.tasks.microduck_velocity_nobatt_env_cfg import apply_pose_g, pose_g_robot_cfg
from mjlab_microduck.tasks.microduck_velocity_env_cfg import MicroduckRlCfg, make_microduck_velocity_env_cfg

#: (iteration, mean episode length in steps it must have reached, push stage active)
KILL_CRITERIA = ((150, 250, 1), (500, 900, 2), (1500, 900, 4))
EPISODE_STEPS = 1000  # 20 s at 50 Hz

# Leg joint speed above half the servo's no-load speed is charged (squared excess), so
# recovery does not rely on motions the servo cannot follow under load. 3.6 rad/s = the
# pre-training gate's cap: half of 7.28 rad/s, the refitted model's no-load speed at
# 12.1 V (the robot reaches 7.68 rad/s unloaded). Was 2.5 (a 2026-12-19 estimate).
SERVO_SPEED_LIMIT = 3.6  # rad/s
_LEG_JOINTS = (r"^(?!passive_|.*neck.*|.*head.*).*",)
_SERVO_JOINTS = (r"^(?!passive_).*",)
COM_RANGE = 0.005            # m: trunk y / z and head CoM (trunk x: the base's +-13 mm)
ENCODER_BIAS_RANGE = (-0.04, 0.04)   # rad, per joint, constant per episode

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

# Spawn perturbations (on top of the base's 0-5 mm drop / LightDR 0-2.5 mm).
SPAWN_TILT_RAD = 0.05        # trunk roll / pitch, +-2.9 deg about the flat-feet spawn
SPAWN_LIN_VEL = 0.10         # trunk x / y velocity, m/s
SPAWN_LEG_OFFSET_RAD = 0.05  # leg joint offsets from the standing pose

# --------------------------------------------------------------------------- #
# Rewards (weight x raw per step). Positive mass ~6.5 at a perfect stand.
#   alive                1.0
#   stand_lin_vel        2.0   exp(-|ema(v_xy)|^2 / 0.1^2): back to rest after a push
#   stand_yaw_vel        1.0   same on yaw rate (std 0.35 rad/s)
#   pose                 1.0   legs near the standing pose (the base's std_standing Gaussians)
#   upright              1.0   trunk level (the base's term)
#   head_home            0.5   the 4 head joints held at the standing pose
#   feet_airborne       -0.5   number of feet off the floor (0, 1 or 2): a step is
#                              allowed when a push needs one, it just is not free
#   action_rate_l2      -0.5
#   servo_speed_excess   0 -> -0.5 by iter 1000   sum relu(|qd_leg| - 3.6)^2
#   dof_pos_limits      -1.0 / foot_slip -0.1 / self_collisions -1.0
# Sign check: every cost here is mjlab-style (>= 0) with a negative weight.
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
    "head_home": 0.5,
    "feet_airborne": -0.5,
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


def feet_airborne(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    """Number of feet not touching the floor this step (0, 1 or 2). Cost >= 0."""
    return (env.scene[sensor_name].data.found <= 0).float().sum(dim=1)


def no_gait_phase(env: ManagerBasedRlEnv) -> torch.Tensor:
    """The two inputs a walk policy gets its gait phase in: always zero for the stand."""
    return torch.zeros(env.num_envs, 2, device=env.device)


def stand_robot_cfg(light_dr: bool = False):
    """The robot entity to pass at registration (make_backlash_variant replaces it): the
    backlash robot in pose G, the same one the walk tasks train on."""
    return pose_g_robot_cfg(light_dr=light_dr)


def make_microduck_stand_nobatt_env_cfg(
    play: bool = False,
    rough: bool = False,
    light_dr: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_velocity_env_cfg(play=play, rough=rough)
    swap_to_nobatt(cfg, light_dr=light_dr)
    apply_pose_g(cfg)

    # === Observations: the base's 51 + two zeros, last (actor and critic) ===
    for group in ("actor", "critic"):
        cfg.observations[group].terms["gait_phase"] = ObservationTermCfg(func=no_gait_phase)

    # === Commands: the exact zero twist, always ===
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (0.0, 0.0)
    twist.ranges.lin_vel_y = (0.0, 0.0)
    twist.ranges.ang_vel_z = (0.0, 0.0)
    twist.rel_standing_envs = 1.0
    twist.rel_turn_in_place_envs = 0.0
    twist.rel_forward_envs = 0.0
    twist.rel_heading_envs = 0.0
    twist.rel_world_envs = 0.0
    twist.init_velocity_prob = 0.0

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
    rewards["feet_airborne"] = RewardTermCfg(
        func=feet_airborne,
        weight=REWARD_WEIGHTS["feet_airborne"],
        params={"sensor_name": "feet_ground_contact"},
    )
    rewards["servo_speed_excess"] = RewardTermCfg(
        func=servo_speed_excess,
        weight=REWARD_WEIGHTS["servo_speed_excess"],
        params={"limit": SERVO_SPEED_LIMIT, "asset_cfg": SceneEntityCfg("robot", joint_names=_LEG_JOINTS)},
    )
    for name in ("pose", "upright", "head_home", "action_rate_l2", "dof_pos_limits", "foot_slip", "self_collisions"):
        rewards[name] = deepcopy(base[name])
        rewards[name].weight = REWARD_WEIGHTS[name]
    rewards["dof_pos_limits"].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=_SERVO_JOINTS)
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
    # trunk y / z and head CoM: fixed (the base ramps them); trunk x is the base's
    # randomize_trunk_com_x, +-13 mm, which this does not touch.
    for ev in ("randomize_com", "randomize_head_com"):
        term = cfg.events[ev]
        cfg.events[ev] = replace(term, params={**term.params, "ranges": (-COM_RANGE, COM_RANGE)})
    term = cfg.events["encoder_bias"]
    cfg.events["encoder_bias"] = replace(term, params={**term.params, "bias_range": ENCODER_BIAS_RANGE})
    term = cfg.events["reset_base"]
    pitch0 = NOBATT_G_BASE_PITCH   # the flat-feet spawn in pose G; the tilt is about it
    pose_range = {**term.params["pose_range"],
                  "roll": (-SPAWN_TILT_RAD, SPAWN_TILT_RAD),
                  "pitch": (pitch0 - SPAWN_TILT_RAD, pitch0 + SPAWN_TILT_RAD)}
    velocity_range = {**term.params.get("velocity_range", {}),
                      "x": (-SPAWN_LIN_VEL, SPAWN_LIN_VEL), "y": (-SPAWN_LIN_VEL, SPAWN_LIN_VEL)}
    cfg.events["reset_base"] = replace(
        term, params={**term.params, "pose_range": pose_range, "velocity_range": velocity_range})
    # Every servo joint goes to pose G at a reset; the legs then get their offsets. Resetting
    # the legs alone left the neck and head where they were: measured 2026-12-31 on this
    # model, 64 envs, zero actions, no pushes: 34 stay up with legs-only, 58 with all joints.
    term = cfg.events["reset_robot_joints"]
    events = {}
    for name, ev in cfg.events.items():
        if name != "reset_robot_joints":
            events[name] = ev
            continue
        events[name] = replace(term, params={
            **term.params,
            "position_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names=_SERVO_JOINTS),
        })
        events["reset_leg_offsets"] = replace(term, params={
            **term.params,
            "position_range": (-SPAWN_LEG_OFFSET_RAD, SPAWN_LEG_OFFSET_RAD),
            "asset_cfg": SceneEntityCfg("robot", joint_names=_LEG_JOINTS),
        })
    cfg.events = events

    # === Curricula: the push ramp and the servo-speed cost only. Every schedule of the
    # base (action-rate ramp, standing fraction, CoM ranges, command ranges) is dropped.
    cfg.curriculum = {k: v for k, v in cfg.curriculum.items() if k == "terrain_levels"}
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
    if light_dr:
        apply_light_dr(cfg)
    return cfg


MicroduckStandNoBattRlCfg = replace(
    MicroduckRlCfg,
    experiment_name="stand_nobatt",
    run_name="stand_nobatt",
)
MicroduckStandNoBattLightDrRlCfg = replace(
    MicroduckRlCfg,
    experiment_name="stand_nobatt_lightdr",
    run_name="stand_nobatt_lightdr",
)

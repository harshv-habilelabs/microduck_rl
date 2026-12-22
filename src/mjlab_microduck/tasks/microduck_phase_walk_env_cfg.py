"""Microduck phase-walk environment: gait clock + imitation of a reference gait.

Task ids: Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-NoBatt and its -LightDR twin
(same task, physical randomization ranges halved: an A/B of "is the inherited DR too
wide to learn under"; see apply_light_dr). Registered through
microduck_phase_walk_nobatt_env_cfg.py.

Why (2026-12-11): five from-scratch runs of the velocity task on the Feetech build
gave stand / sit / shuffle / shuffle / a 9 Hz one-foot flick; each reward patch
only banned the last exploit. This task uses the recipe that works on comparable
small servo bipeds (Open Duck Mini, Disney BDX): the policy is given a gait clock
and is rewarded for imitating a reference gait that is known to walk in this
env's physics. Full description, the runtime contract and the measured reward
table: docs/phase_walk.md.

Built on make_microduck_velocity_env_cfg, so robot, actuators, DR, obs noise,
delays, terminations and NaN guards are the velocity task's. Differences:

  - actor/critic obs: the velocity task's 51-D vector unchanged, plus [sin, cos] of
    the gait phase APPENDED (53-D actor). Zero twist command -> [0, 0].
  - rewards: replaced by the small set in REWARD_WEIGHTS below.
  - commands: forward only for bring-up; no pushes; no clock-driven curricula.
"""

import math
from copy import deepcopy
from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.managers import EventTermCfg, ObservationTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck.phase_walk.reference import GAIT_PERIOD_S
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks import microduck_velocity_env_cfg as _vel
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    MicroduckRlCfg,
    make_microduck_velocity_env_cfg,
)

# --------------------------------------------------------------------------- #
# Hardening toggles. ALL OFF for bring-up (first get a walk that follows the
# reference); switch on one at a time once `Episode_Reward/imitation` and
# `contact_match` have plateaued. Values next to each are the velocity task's.
# --------------------------------------------------------------------------- #
ENABLE_PUSHES = False            # velocity kicks +-0.3 m/s every 3-6 s
ENABLE_LATERAL_YAW_COMMANDS = False  # vy +-0.3 m/s, wz +-1.0 rad/s (reference stays the forward gait)
ENABLE_BACKWARD_COMMANDS = False     # vx down to -0.4 m/s (needs a backward reference row first)
ENABLE_FULL_COM_DR = False       # trunk CoM +-15 mm, head CoM +-10 mm (bring-up: +-5 mm both)

# Commands (bring-up). vy / wz ranges are tiny but non-zero so those inputs stay alive.
CMD_VX = (0.0, 0.0333)  # the 1.0 s pose-G waddle table's fastest row: stride 20 mm / 0.6 s stance (kinematic key, 2026-12-22; was 0.085 for the 0.50 s table)
CMD_VY = (-0.02, 0.02)
CMD_WZ = (-0.05, 0.05)
# Fraction of command samples that are the exact zero ("stand") command. Fixed, no ramp.
STANDING_FRACTION = 0.15
BRINGUP_COM_RANGE = 0.005  # +-5 mm, trunk and head (fixed; the velocity task ramps 3 -> 15 / 10 mm)
# Per-joint servo zero error the actor sees (startup draw, constant per env).
# +-0.04 rad (2.3 deg): a hand-held reference pose calibrates to about +-2 deg
# (2026-12-16; lightdr_749 held 0 falls at +-3 deg of random zero error in sim, 2/6
# stand falls at +-5). The velocity task keeps +-0.015. NOT halved by LightDR: it
# models the calibration the real robot gets, not a learning-difficulty knob.
ENCODER_BIAS_RANGE = (-0.04, 0.04)

# --------------------------------------------------------------------------- #
# Rewards: Open Duck Playground's open_duck_mini_v2/joystick.py set, per-second
# values (weight x raw). Open Duck: tracking_lin_vel 2.5, tracking_ang_vel 6.0,
# alive 20, imitation 1.0 x (-15 sum dq^2 + matching feet + reference base
# velocity terms), action_rate -0.5, torques -1e-3, stand_still -0.2.
# Kept: the terms and the lin-vel / action-rate / contact weights. Changed (see
# docs/phase_walk.md): yaw and alive are scaled down so that NO positive term can
# out-earn linear velocity tracking; joint imitation is a bounded Gaussian
# instead of an unbounded penalty (mjlab does not clip the step reward at 0 as
# Open Duck does, and a negative total rewards early termination).
#
#   track_linear_velocity 2.5   exp(-|cmd_xy - v_xy|^2 / 0.1^2)  (Open Duck sigma 0.01), v averaged over a gait cycle
#   track_angular_velocity 1.25 yaw rate only, same averaging
#   alive                 1.0
#   imitation             1.5   leg joints vs reference at (phase, commanded vx)
#   contact_match         1.0   feet in the air only when the reference swings them
#   head_home             0.5   the 3 SCS0009 head joints held softly at HOME (std 0.5 rad); NOT the neck
#   neck_span            -1.0   neck pitch free for balance inside HOME +-15 deg; L1 outside it
#   action_rate_l2       -0.5   fixed from step 0 (Open Duck's value; no ramp)
#   dof_pos_limits       -1.0
#   foot_slip            -0.1
#   self_collisions      -1.0
# --------------------------------------------------------------------------- #
LIN_VEL_STD = 0.1        # m/s
YAW_VEL_STD = 0.35       # rad/s
VEL_TAU_S = GAIT_PERIOD_S  # s; both velocities are averaged over one gait cycle (mdp.track_*_ema)
IMITATION_STD = 0.12     # rad, rms over the 10 leg joints
IMITATION_STD_COARSE = 0.35  # second, wide kernel: gives a gradient from HOME (see mdp.phase_walk_imitation)
REWARD_WEIGHTS = {
    "track_linear_velocity": 2.5,
    "track_angular_velocity": 1.25,
    "alive": 1.0,
    "imitation": 1.5,
    "contact_match": 1.0,
    "head_home": 0.5,
    "neck_span": -1.0,
    "action_rate_l2": -0.5,
    "dof_pos_limits": -1.0,
    "foot_slip": -0.1,
    "self_collisions": -1.0,
}

_SERVO_JOINTS = (r"^(?!passive_).*",)

# Neck pitch (the ST3215 that carries the 210 g head) is free for balance (user,
# 2026-12-22): no HOME pull, only its span and the action-rate cost. Its stop on the
# robot is NOT measured (the model and the deploy harness both clamp to the CAD range,
# -128..+62 deg); the span the robot has been run in is HOME +-15 deg (the tip windows,
# neck -15 / 0 / +15, and the walk task's head-look cap). Outside it: an L1 wall.
NECK_SPAN_RAD = 0.26

# --------------------------------------------------------------------------- #
# LightDR (-LightDR task ids): the Phase task with every PHYSICAL-parameter
# randomization range at half its width. Nothing else differs. Not touched, on
# purpose: observation noise, observation delays and the servo command delay
# (2-6 physics steps) - they model the real sensing / actuation path - and the
# spawn x / y / yaw (placement on the plane, not a perturbation).
# Table with both sets of numbers: docs/phase_walk.md, "LightDR A/B".
# --------------------------------------------------------------------------- #
LIGHT_DR_SCALE = 0.5
# (event, param): a (lo, hi) range, narrowed about its own midpoint.
LIGHT_DR_EVENT_RANGES = (
    ("foot_friction", "ranges"),                # foot/floor friction coefficient
    ("randomize_com", "ranges"),                # trunk CoM offset, m
    ("randomize_head_com", "ranges"),           # head-assembly CoM offset, m
    ("randomize_motor_gains", "kp_range"),      # servo P gain scale
    ("randomize_mass_inertia", "alpha_range"),  # trunk mass+inertia, scale = e^(2 alpha)
    ("randomize_head_mass", "alpha_range"),     # head mass+inertia
    ("randomize_leg_mass", "alpha_range"),      # leg links + neck mass+inertia
    ("randomize_joint_friction", "scale_range"),  # BAM friction budget scale
    ("randomize_armature", "ranges"),           # reflected rotor inertia scale
)
# Actuator cfg fields (per BAM group): supply voltage and its sag gain.
LIGHT_DR_ACTUATOR_RANGES = ("vin_range", "vin_drop_gain_range")
# Actor obs terms whose IMU mounting error is drawn in [0, max_angle_deg]: the
# nominal value is the 0 end, so the maximum is halved.
LIGHT_DR_IMU_TERMS = ("base_ang_vel", "projected_gravity")


def _narrowed(rng: tuple[float, float], scale: float = LIGHT_DR_SCALE) -> tuple[float, float]:
    """(lo, hi) -> same midpoint, `scale` x the width."""
    lo, hi = rng
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo) * scale
    return (mid - half, mid + half)


def light_dr_robot_cfg(robot_cfg):
    """Copy of a robot EntityCfg with the actuators' supply-voltage ranges narrowed.

    Separate from apply_light_dr because make_backlash_variant REPLACES the robot
    entity: the backlash twin is registered with light_dr_robot_cfg(<backlash robot>).
    Note: BAM sets each servo's MuJoCo forcerange from max(vin_range), so that
    ceiling moves with the range (legs 12.6 V -> 12.3 V, head 6.2 -> 6.1 V).
    """
    robot_cfg = deepcopy(robot_cfg)
    for act in robot_cfg.articulation.actuators:
        for field in LIGHT_DR_ACTUATOR_RANGES:
            rng = getattr(act, field, None)
            if rng is not None:
                setattr(act, field, _narrowed(rng))
    return robot_cfg


def apply_light_dr(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
    """Halve the physical-parameter randomization ranges of a phase-walk cfg.

    Works on the cfg, before the env exists (managers deep-copy their cfgs, so a
    later write to env.cfg does nothing). Terms are replaced, not mutated, so
    nothing shared with another task's cfg changes. A missing event is a KeyError:
    if the velocity task drops or renames a randomization this must be revisited.
    """
    for ev, key in LIGHT_DR_EVENT_RANGES:
        term = cfg.events[ev]
        cfg.events[ev] = replace(term, params={**term.params, key: _narrowed(term.params[key])})

    # Spawn height: 0-5 mm above flat feet. Nominal is the lower end (HOME on the
    # floor), so the drop is halved from that end, not about the midpoint.
    term = cfg.events["reset_base"]
    z_lo, z_hi = term.params["pose_range"]["z"]
    pose_range = {**term.params["pose_range"], "z": (z_lo, z_lo + (z_hi - z_lo) * LIGHT_DR_SCALE)}
    cfg.events["reset_base"] = replace(term, params={**term.params, "pose_range": pose_range})

    actor = cfg.observations["actor"].terms
    for name in LIGHT_DR_IMU_TERMS:
        term = actor[name]
        actor[name] = replace(
            term, params={**term.params, "max_angle_deg": term.params["max_angle_deg"] * LIGHT_DR_SCALE}
        )

    cfg.scene.entities = {**cfg.scene.entities, "robot": light_dr_robot_cfg(cfg.scene.entities["robot"])}
    return cfg


def make_microduck_phase_walk_env_cfg(
    play: bool = False,
    rough: bool = False,
    light_dr: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_velocity_env_cfg(play=play, rough=rough)

    # === Observations: 51-D + [sin, cos] phase appended LAST (actor and critic) ===
    for group in ("actor", "critic"):
        cfg.observations[group].terms["gait_phase"] = ObservationTermCfg(
            func=microduck_mdp.phase_walk_obs,
            params={"command_name": "twist"},
        )

    # Random initial phase per episode.
    cfg.events["phase_walk_reset_phase"] = EventTermCfg(
        func=microduck_mdp.phase_walk_reset_phase,
        mode="reset",
    )

    # === Rewards: keep only the designed set ===
    base = cfg.rewards
    rewards: dict[str, RewardTermCfg] = {}

    rewards["track_linear_velocity"] = RewardTermCfg(
        func=microduck_mdp.track_lin_vel_xy_ema,
        weight=REWARD_WEIGHTS["track_linear_velocity"],
        params={"command_name": "twist", "std": LIN_VEL_STD, "tau_s": VEL_TAU_S},
    )
    rewards["track_angular_velocity"] = RewardTermCfg(
        func=microduck_mdp.track_yaw_vel_ema,
        weight=REWARD_WEIGHTS["track_angular_velocity"],
        params={"command_name": "twist", "std": YAW_VEL_STD, "tau_s": VEL_TAU_S},
    )
    rewards["alive"] = RewardTermCfg(func=mdp.is_alive, weight=REWARD_WEIGHTS["alive"])
    rewards["imitation"] = RewardTermCfg(
        func=microduck_mdp.phase_walk_imitation,
        weight=REWARD_WEIGHTS["imitation"],
        params={"command_name": "twist", "std": IMITATION_STD, "std_coarse": IMITATION_STD_COARSE},
    )
    rewards["contact_match"] = RewardTermCfg(
        func=microduck_mdp.phase_walk_contact,
        weight=REWARD_WEIGHTS["contact_match"],
        params={"sensor_name": "feet_ground_contact", "command_name": "twist"},
    )
    # Head: the three SCS0009 joints (weak, no temperature readout) keep a soft pull to
    # HOME; head roll included (its lever for a sideways shift is small next to the hip
    # roll's whole-body sway). The neck pitch has no target: see NECK_SPAN_RAD.
    rewards["head_home"] = RewardTermCfg(
        func=microduck_mdp.head_servos_home,
        weight=REWARD_WEIGHTS["head_home"],
        params={"std": 0.5},
    )
    rewards["neck_span"] = RewardTermCfg(
        func=microduck_mdp.joint_outside_band_l1,
        weight=REWARD_WEIGHTS["neck_span"],
        params={"half_width": NECK_SPAN_RAD, "asset_cfg": SceneEntityCfg("robot", joint_names=("neck_pitch",))},
    )

    rewards["action_rate_l2"] = base["action_rate_l2"]
    rewards["action_rate_l2"].weight = REWARD_WEIGHTS["action_rate_l2"]
    rewards["dof_pos_limits"] = base["dof_pos_limits"]
    rewards["dof_pos_limits"].weight = REWARD_WEIGHTS["dof_pos_limits"]
    # Servo joints only (the backlash wrapper would add this anyway; explicit so both
    # twins are identical and passive hinges never feed the limit cost).
    rewards["dof_pos_limits"].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=_SERVO_JOINTS)
    rewards["foot_slip"] = base["foot_slip"]
    rewards["foot_slip"].weight = REWARD_WEIGHTS["foot_slip"]
    rewards["self_collisions"] = base["self_collisions"]
    rewards["self_collisions"].weight = REWARD_WEIGHTS["self_collisions"]

    assert set(rewards) == set(REWARD_WEIGHTS)
    cfg.rewards = rewards

    # === Commands ===
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (-0.4, 0.4) if ENABLE_BACKWARD_COMMANDS else CMD_VX
    twist.ranges.lin_vel_y = (-0.3, 0.3) if ENABLE_LATERAL_YAW_COMMANDS else CMD_VY
    twist.ranges.ang_vel_z = (-1.0, 1.0) if ENABLE_LATERAL_YAW_COMMANDS else CMD_WZ
    twist.rel_standing_envs = STANDING_FRACTION
    # mjlab's template forces vx >= 0.3 m/s on 20 % of envs (rel_forward_envs=0.2):
    # outside the bring-up range and beyond the reference table.
    twist.rel_forward_envs = 0.0
    twist.rel_heading_envs = 0.0
    twist.rel_world_envs = 0.0
    twist.init_velocity_prob = 0.0
    twist.rel_turn_in_place_envs = _vel.TURN_IN_PLACE_FRACTION if ENABLE_LATERAL_YAW_COMMANDS else 0.0

    # === Events ===
    if not ENABLE_PUSHES:
        cfg.events.pop("push_robot", None)
    for ev, full in (("randomize_com", 0.015), ("randomize_head_com", 0.010)):
        if ev in cfg.events:
            r = full if ENABLE_FULL_COM_DR else BRINGUP_COM_RANGE
            cfg.events[ev].params["ranges"] = (-r, r)

    term = cfg.events["encoder_bias"]  # replaced, not mutated: params may be shared with other cfgs
    cfg.events["encoder_bias"] = replace(term, params={**term.params, "bias_range": ENCODER_BIAS_RANGE})

    # === Curricula: none. Every schedule of the velocity task (action-rate ramp,
    # standing fraction, CoM DR ranges) is
    # replaced by the fixed values above. Rough terrain keeps its terrain levels.
    cfg.curriculum = {k: v for k, v in cfg.curriculum.items() if k == "terrain_levels"}

    if light_dr:
        apply_light_dr(cfg)
    return cfg


MicroduckPhaseWalkRlCfg = replace(
    MicroduckRlCfg,
    experiment_name="phase_walk",
    run_name="phase_walk",
)

# Same PPO; its own experiment name so the A/B logs do not share a directory.
MicroduckPhaseWalkLightDrRlCfg = replace(
    MicroduckPhaseWalkRlCfg,
    experiment_name="phase_walk_lightdr",
    run_name="phase_walk_lightdr",
)

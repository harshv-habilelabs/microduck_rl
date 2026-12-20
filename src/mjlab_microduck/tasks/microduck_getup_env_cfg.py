"""Microduck get-up: from lying (face-down, face-up, on a side) to the phase-walk HOME stance.

Task ids: Mjlab-GetUp-Flat-MicroDuck (+ -Backlash- twin) and -LightDR variants of
both (physical randomization halved exactly as in phase-walk's LightDR).
Experiment name `getup`. Write-up: docs/getup.md.

NO-BATTERY twins (the robot runs tethered): Mjlab-GetUp-Flat[-Backlash]-MicroDuck-NoBatt
[-LightDR], experiments getup_nobatt / getup_nobatt_lightdr, `nobatt=True` below. Same
task; swapped: the robot (no-battery all-collisions model, NOBATT HOME), everything
derived from HOME (goal height, height_progress ceiling and scale, standing spawn),
the measured spawn bands and lying height, and a face-down-first start mix.
HOME joint targets need no swap: every term reads the robot's default_joint_pos.

ONE policy for every start (user decision 2026-12-16). In sim a sit-up from the
back is impossible (trunk + head + hips 1027 g against 480 g of legs), so a
face-up robot has to roll onto its belly first and then do the face-down get-up
(fold the legs under the belly, prop on the head, tip onto the feet, rise). A
scripted version of exactly that stood up 70/72 face-down and 36/36 face-up in
the CPU deployment sim. Nothing here scripts it: the policy is given one fixed
goal and has to find the path. If it never learns the roll, the fallback is two
policies (roll, then get up).

Episode: spawn lying (or standing, so holding the stance is also trained), no
fall termination, fixed length. End state = the phase-walk HOME stance (trunk z
HOME_TRUNK_Z, every servo at HOME), held still: the runtime hands over to the
walking policy once the robot has been upright and still for ~0.5 s.

Built on make_microduck_velocity_env_cfg (like phase-walk), so servos, BAM
voltage / delay model, randomization, observation noise and delays and the 61-D
actor observation are the velocity task's. Differences:
  - robot: the all-collisions model with GETUP_COLLISION (every hull collides,
    with friction; robot/microduck_constants.py)
  - spawns: mdp.getup_reset_state (START_PROBS below); per-env non-foot friction
  - terminations: time-out and NaN only (no tilt, no battery-on-floor)
  - rewards: the set below; commands: tiny (the slots stay alive, nothing
    tracks them)

Reward rules followed (AGENTS.md): a single fixed target with a multiplicative
score (lying or sitting earns ~0 whatever the joints do); progress shaping is
potential-based (pays for rising, charges the same for falling, 0 for holding
anything); no one-shot bonuses; no positive term gated on being down; the
safety costs (impacts, straining servos) start at 0 and come in after the skill
exists, and they bill impacts and strain, NOT the head merely resting on the
floor (the face-down get-up props on it; a head-contact penalty froze
roller_standup).
"""

import math
from copy import deepcopy
from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as mjlab_mdp
from mjlab.envs.mdp import dr
from mjlab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from mjlab_microduck.robot.microduck_constants import (
    HOME_TRUNK_Z,
    MICRODUCK_GETUP_NOBATT_ROBOT_CFG,
    MICRODUCK_GETUP_ROBOT_CFG,
    NOBATT_HOME_TRUNK_Z,
    NON_FOOT_FRICTION,
    SERVO_GEOM_SUFFIX,
)
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_phase_walk_env_cfg import apply_light_dr
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    HEAD_BODY_NAMES,
    NUM_STEPS_PER_ENV,
    MicroduckRlCfg,
    make_microduck_velocity_env_cfg,
)

EPISODE_LENGTH_S = 12.0  # the slow scripted get-ups stood at 12 s (face-down) / 16.6 s (rolled)
STEP_DT = 0.02  # 4 x 5 ms physics steps (velocity template); test-locked

# --------------------------------------------------------------------------- #
# Starts. Probabilities are normalised. Side starts settle onto the back in
# sim, so they are face-up starts in practice. `standing` keeps the hold in the
# data. Spawn z bands (trunk origin above the floor) are MEASURED on this model
# (2026-12-16, docs/getup.md "Spawn heights"): the lowest z with no colliding
# hull under the floor, HOME joints: face-down 0.074, face-up 0.117, side 0.086,
# standing HOME_TRUNK_Z (0.1467 with the backward-knee HOME and the flat sole, 2026-12-20; lying
# bands re-checked then: unchanged within 0.5 mm); random joints (HOME +- 0.6 x half-range), any lying start:
# up to 0.141. Bands start a few mm above, so the drop is short.
# --------------------------------------------------------------------------- #
START_PROBS = {"face_down": 0.35, "face_up": 0.30, "side": 0.15, "random": 0.05, "standing": 0.15}
SPAWN_Z = {
    "face_down": (0.082, 0.092),
    "face_up": (0.125, 0.135),
    "side": (0.095, 0.105),
    "random": (0.200, 0.220),
    "standing": (HOME_TRUNK_Z, HOME_TRUNK_Z + 0.003),
}
TILT_NOISE_DEG = 15.0            # lying starts: +-15 deg about body x and y
FACE_UP_ROLL_MAX_DEG = 60.0      # face-up starts rolled up to 60 deg toward a side
JOINT_RANDOM_PROB = 0.5          # share of lying starts with random servo joints
JOINT_RANGE_FRAC = 0.6           # ... uniform over the central 60 % of each range
JOINT_RANDOM_SPAWN_Z = (0.148, 0.158)  # their spawn band (measured max need 0.141)
HOME_JOINT_NOISE = 0.05          # rad, the other starts

# --------------------------------------------------------------------------- #
# NO-BATTERY robot (tethered). Spawn needs MEASURED 2026-12-18 on
# robot_allcollisions{,_backlash}_nobatt.xml with GETUP_COLLISION, sampled exactly
# as getup_reset_state does (4000 samples per kind, worst case of plain/backlash):
#   HOME joints, no tilt:            face-down 0.076, face-up 0.062, side 0.086
#   + 0.05 rad joint noise and +-15 deg tilt noise (face-up rolled <=60 deg):
#                                    face-down 0.134, face-up 0.128, side 0.134
#                                    (medians 0.079 / 0.073 / 0.087)
#   random joints (central 60 % of each range), lying kinds: 0.206; random
#   orientation + random joints: 0.213
#   standing, HOME +- 0.05 rad noise: up to HOME z + 11.5 mm (median +1.7 mm)
# Bands start ~8 mm above the worst case, so no hull starts inside the floor
# (the cost: a longer drop for most lying starts, inside the 0.5 s unbilled settle).
# Settled with HOME joints held (BAM model, 2.5 s): face-down z 0.050 (tilt 83 deg),
# face-up 0.056 (75 deg: back + feet), sides stay on their side 0.080.
# Start mix: face-down first (user, 2026-12-18): it is the path the scripted
# get-up proves and the one face-up/side starts must end in after a roll, so it
# gets the most data; face-up and side stay at 35 % together so the roll can still
# be discovered; standing keeps the hold in the data.
# --------------------------------------------------------------------------- #
NOBATT_START_PROBS = {"face_down": 0.45, "face_up": 0.20, "side": 0.15, "random": 0.05, "standing": 0.15}
NOBATT_SPAWN_Z = {
    "face_down": (0.142, 0.150),
    "face_up": (0.136, 0.144),
    "side": (0.142, 0.150),
    "random": (0.221, 0.235),
    "standing": (NOBATT_HOME_TRUNK_Z + 0.012, NOBATT_HOME_TRUNK_Z + 0.015),
}
NOBATT_JOINT_RANDOM_SPAWN_Z = (0.214, 0.224)
# Random-joint starts: central 50 % of each range (battery task: 60 %). At 60 % the
# sampled poses intersect the robot itself (ankles / lower legs through the jaw, mostly):
# 1.7-1.8 % of them by > 5 mm, 0.7-1.1 % by > 15 mm, up to 39 mm, so the parts spring
# apart at reset; at 50 %: 0.1-0.2 % > 5 mm, max 24 mm (2000 samples, plain / backlash,
# robot in the air; 2026-12-18). The spawn bands above were measured at 60 % (upper bound).
NOBATT_JOINT_RANGE_FRAC = 0.5
NOBATT_LYING_Z = 0.050            # settled face-down (face-up 0.056): height_progress scale

# Per-env sliding friction of every non-foot hull (printed shell on the floor).
NON_FOOT_FRICTION_RANGE = (0.3, 0.8)
# Servo zero error the actor sees: as phase-walk (hand calibration, +-2.3 deg).
ENCODER_BIAS_RANGE = (-0.04, 0.04)

# --------------------------------------------------------------------------- #
# Rewards (weight = reward per second at raw value 1; mjlab multiplies by dt).
#
#   stand_wide     2.0  height x upright x leg pose, wide stds: a slope from a
#                       crouch upward; lying earns < 1e-3
#   stand_sharp    4.0  the hand-over state: HOME z +-12 mm, upright, all 14
#                       servos at HOME, trunk still
#   upright_prog   SHAPING_TOTAL / dt   d cos(tilt) per step: a full rise pays
#                       SHAPING_TOTAL once, a fall charges it back
#   height_prog    SHAPING_TOTAL / (dt * (HOME z - face-up z))   same, on trunk z
#   action_rate   -0.1 -> -0.5 after discovery
#   dof_pos_limits -1.0
# Safety (0 until PROTECT_START_ITER, full from PROTECT_FULL_ITER):
#   trunk_az_spike   per m/s^2 of trunk |a_z| above AZ_THRESH
#   head_impact      per N of head-on-floor force above HEAD_IMPACT_N
#   servo_impact     per N of servo-housing-on-floor force above SERVO_IMPACT_N
#   servo_effort     per servo at its torque ceiling (above 85 %), head_pitch x3
# --------------------------------------------------------------------------- #
FACE_UP_Z = 0.060                 # trunk z lying on the back (face-down ~0.07)
SHAPING_TOTAL = 3.0
STAND_TARGET_Z = HOME_TRUNK_Z
LEG_JOINTS = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]
ALL_JOINTS = list(range(14))
REWARD_WEIGHTS = {
    "stand_wide": 2.0,
    "stand_sharp": 4.0,
    "upright_progress": SHAPING_TOTAL / STEP_DT,
    "height_progress": SHAPING_TOTAL / (STEP_DT * (HOME_TRUNK_Z - FACE_UP_Z)),
    "action_rate_l2": -0.1,
    "dof_pos_limits": -1.0,
    "trunk_az_spike": 0.0,
    "head_impact": 0.0,
    "servo_impact": 0.0,
    "servo_effort": 0.0,
}
# Full weights of the safety costs and their thresholds. Measured on the scripted
# get-ups (docs/getup.md): face-down peaks |a_z| 7 m/s^2, head 11-17 N, servo
# housings 0-6 N, so a careful face-down get-up pays ~nothing; the scripted roll
# from the back peaks 41-67 m/s^2, head 19-81 N, housings up to 41 N and pays.
# head_pitch sits at its torque ceiling 1.3-2.5 s in every scripted get-up.
PROTECT_WEIGHTS = {"trunk_az_spike": -0.05, "head_impact": -0.05, "servo_impact": -0.05, "servo_effort": -1.0}
AZ_THRESH = 20.0          # m/s^2
HEAD_IMPACT_N = 20.0      # N
SERVO_IMPACT_N = 15.0     # N
EFFORT_FRAC = 0.85
EFFORT_JOINT_WEIGHTS = {r"head_pitch": 3.0}
IGNORE_FIRST_S = 0.5      # spawn drop + settle
PROTECT_START_ITER = 600
PROTECT_FULL_ITER = 1000
ACTION_RATE_FINAL = -0.5

_SERVO_JOINTS = (r"^(?!passive_).*",)
_NON_FOOT_HULLS = r"^(?!left_foot_collision$|right_foot_collision$).*_collision$"


def _stage_weights(final: float) -> list[dict]:
    """0 until PROTECT_START_ITER, half until PROTECT_FULL_ITER, then `final`."""
    return [
        {"step": 0, "weight": 0.0},
        {"step": PROTECT_START_ITER * NUM_STEPS_PER_ENV, "weight": 0.5 * final},
        {"step": PROTECT_FULL_ITER * NUM_STEPS_PER_ENV, "weight": final},
    ]


def getup_robot_params(nobatt: bool = False) -> dict:
    """Everything that depends on which robot (battery / no-battery) is trained."""
    if nobatt:
        return dict(robot=MICRODUCK_GETUP_NOBATT_ROBOT_CFG, home_z=NOBATT_HOME_TRUNK_Z, lying_z=NOBATT_LYING_Z,
                    probs=NOBATT_START_PROBS, spawn_z=NOBATT_SPAWN_Z, joint_random_spawn_z=NOBATT_JOINT_RANDOM_SPAWN_Z,
                    joint_range_frac=NOBATT_JOINT_RANGE_FRAC)
    return dict(robot=MICRODUCK_GETUP_ROBOT_CFG, home_z=HOME_TRUNK_Z, lying_z=FACE_UP_Z,
                probs=START_PROBS, spawn_z=SPAWN_Z, joint_random_spawn_z=JOINT_RANDOM_SPAWN_Z,
                joint_range_frac=JOINT_RANGE_FRAC)


def make_microduck_getup_env_cfg(play: bool = False, light_dr: bool = False, nobatt: bool = False) -> ManagerBasedRlEnvCfg:
    """`nobatt`: the no-battery robot. The backlash twins get their robot from
    make_backlash_variant at registration (MICRODUCK_GETUP_BACKLASH[_NOBATT]_ROBOT_CFG)."""
    rp = getup_robot_params(nobatt)
    home_z = rp["home_z"]
    cfg = make_microduck_velocity_env_cfg(play=play, rough=False)
    cfg.episode_length_s = EPISODE_LENGTH_S

    # === Robot and contacts ===
    cfg.scene.entities = {"robot": rp["robot"]}
    cfg.sim.nconmax = 200   # every hull can touch the floor (velstand's budget)
    head_bodies = rf"^({'|'.join(HEAD_BODY_NAMES)})$"
    sensors = [s for s in cfg.scene.sensors if s.name != "battery_ground_contact"]
    sensors += [
        ContactSensorCfg(
            name="servo_ground_contact",
            primary=ContactMatch(mode="geom", pattern=rf"^.*{SERVO_GEOM_SUFFIX}$", entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("force",), reduce="netforce", num_slots=1,
        ),
        ContactSensorCfg(
            name="head_ground_contact",
            primary=ContactMatch(mode="body", pattern=head_bodies, entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("force",), reduce="netforce", num_slots=1,
        ),
    ]
    cfg.scene.sensors = tuple(sensors)

    # === Terminations: time-out and NaN only ===
    cfg.terminations = {k: v for k, v in cfg.terminations.items() if k in ("time_out", "nan_state")}

    # === Events ===
    cfg.events.pop("push_robot", None)
    cfg.events["getup_reset_state"] = EventTermCfg(   # after reset_base / reset_robot_joints
        func=microduck_mdp.getup_reset_state,
        mode="reset",
        params={
            "probs": dict(rp["probs"]),
            "spawn_z": dict(rp["spawn_z"]),
            "tilt_noise_rad": math.radians(TILT_NOISE_DEG),
            "face_up_roll_max_rad": math.radians(FACE_UP_ROLL_MAX_DEG),
            "joint_random_prob": JOINT_RANDOM_PROB,
            "joint_range_frac": rp["joint_range_frac"],
            "joint_random_spawn_z": rp["joint_random_spawn_z"],
            "home_joint_noise": HOME_JOINT_NOISE,
        },
    )
    cfg.events["non_foot_friction"] = EventTermCfg(
        mode="startup",
        func=dr.geom_friction,
        params={
            "asset_cfg": SceneEntityCfg("robot", geom_names=(_NON_FOOT_HULLS,)),
            "operation": "abs",
            "ranges": NON_FOOT_FRICTION_RANGE,
            "shared_random": True,
        },
    )
    # The velocity task's CoM ranges ramp with its curriculum; fix them at the
    # phase-walk bring-up value (+-5 mm), as no clock curriculum is kept here.
    for ev in ("randomize_com", "randomize_head_com"):
        if ev in cfg.events:
            cfg.events[ev].params["ranges"] = (-0.005, 0.005)

    # === Commands: nothing is tracked; slots stay alive with tiny ranges ===
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (-0.01, 0.01)
    twist.ranges.lin_vel_y = (-0.01, 0.01)
    twist.ranges.ang_vel_z = (-0.02, 0.02)
    twist.rel_standing_envs = 0.5
    twist.rel_forward_envs = 0.0
    twist.rel_heading_envs = 0.0
    twist.rel_world_envs = 0.0
    twist.rel_turn_in_place_envs = 0.0
    twist.init_velocity_prob = 0.0

    # === Rewards ===
    trunk = SceneEntityCfg("robot", body_names=("trunk_base",))
    r: dict[str, RewardTermCfg] = {}
    r["stand_wide"] = RewardTermCfg(
        func=microduck_mdp.getup_stand_score,
        weight=REWARD_WEIGHTS["stand_wide"],
        params={"target_height": home_z, "height_std": 0.05, "tilt_std": 0.6,
                "pose_std": 0.6, "joint_indices": LEG_JOINTS},
    )
    r["stand_sharp"] = RewardTermCfg(
        func=microduck_mdp.getup_stand_score,
        weight=REWARD_WEIGHTS["stand_sharp"],
        params={"target_height": home_z, "height_std": 0.012, "tilt_std": 0.15,
                "pose_std": 0.2, "joint_indices": ALL_JOINTS, "ang_vel_std": 0.6, "lin_vel_std": 0.15},
    )
    r["upright_progress"] = RewardTermCfg(
        func=microduck_mdp.upright_progress, weight=REWARD_WEIGHTS["upright_progress"],
        params={"asset_cfg": trunk, "settle_s": IGNORE_FIRST_S},
    )
    r["height_progress"] = RewardTermCfg(
        func=microduck_mdp.height_progress,
        weight=SHAPING_TOTAL / (STEP_DT * (home_z - rp["lying_z"])),   # a full rise pays SHAPING_TOTAL
        params={"asset_cfg": trunk, "ceiling": home_z, "settle_s": IGNORE_FIRST_S},
    )
    r["action_rate_l2"] = RewardTermCfg(func=mjlab_mdp.action_rate_l2, weight=REWARD_WEIGHTS["action_rate_l2"])
    r["dof_pos_limits"] = deepcopy(cfg.rewards["dof_pos_limits"])
    r["dof_pos_limits"].weight = REWARD_WEIGHTS["dof_pos_limits"]
    r["dof_pos_limits"].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=_SERVO_JOINTS)
    r["trunk_az_spike"] = RewardTermCfg(
        func=microduck_mdp.trunk_accel_spike_cost, weight=REWARD_WEIGHTS["trunk_az_spike"],
        params={"threshold": AZ_THRESH, "ignore_first_s": IGNORE_FIRST_S, "asset_cfg": trunk},
    )
    r["head_impact"] = RewardTermCfg(
        func=microduck_mdp.contact_force_spike_cost, weight=REWARD_WEIGHTS["head_impact"],
        params={"sensor_name": "head_ground_contact", "threshold": HEAD_IMPACT_N, "ignore_first_s": IGNORE_FIRST_S},
    )
    r["servo_impact"] = RewardTermCfg(
        func=microduck_mdp.contact_force_spike_cost, weight=REWARD_WEIGHTS["servo_impact"],
        params={"sensor_name": "servo_ground_contact", "threshold": SERVO_IMPACT_N, "ignore_first_s": IGNORE_FIRST_S},
    )
    r["servo_effort"] = RewardTermCfg(
        func=microduck_mdp.servo_effort_cost, weight=REWARD_WEIGHTS["servo_effort"],
        params={"frac_threshold": EFFORT_FRAC, "joint_weights": EFFORT_JOINT_WEIGHTS},
    )
    assert set(r) == set(REWARD_WEIGHTS)
    cfg.rewards = r

    # === Curricula: safety costs and smoothing after discovery; nothing else ===
    cfg.curriculum = {}
    for name, final in PROTECT_WEIGHTS.items():
        cfg.curriculum[f"{name}_weight"] = CurriculumTermCfg(
            func=microduck_mdp.reward_weight,
            params={"reward_name": name, "weight_stages": _stage_weights(final)},
        )
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={"reward_name": "action_rate_l2", "weight_stages": [
            {"step": 0, "weight": REWARD_WEIGHTS["action_rate_l2"]},
            {"step": PROTECT_START_ITER * NUM_STEPS_PER_ENV, "weight": 0.5 * (REWARD_WEIGHTS["action_rate_l2"] + ACTION_RATE_FINAL)},
            {"step": PROTECT_FULL_ITER * NUM_STEPS_PER_ENV, "weight": ACTION_RATE_FINAL},
        ]},
    )

    # === Metrics (W&B Episode metrics; the cost terms raw, whatever their weight) ===
    m = {
        "stood_at_end": MetricsTermCfg(func=microduck_mdp.getup_upright_still, reduce="last",
                                       params={"target_height": home_z}),
        "raw_trunk_az_spike": MetricsTermCfg(func=microduck_mdp.trunk_accel_spike_cost,
                                             params={"threshold": AZ_THRESH, "ignore_first_s": IGNORE_FIRST_S}),
        "raw_head_impact": MetricsTermCfg(func=microduck_mdp.contact_force_spike_cost,
                                          params={"sensor_name": "head_ground_contact", "threshold": HEAD_IMPACT_N,
                                                  "ignore_first_s": IGNORE_FIRST_S}),
        "raw_servo_impact": MetricsTermCfg(func=microduck_mdp.contact_force_spike_cost,
                                           params={"sensor_name": "servo_ground_contact", "threshold": SERVO_IMPACT_N,
                                                   "ignore_first_s": IGNORE_FIRST_S}),
        "raw_servo_effort": MetricsTermCfg(func=microduck_mdp.servo_effort_cost,
                                           params={"frac_threshold": EFFORT_FRAC, "joint_weights": EFFORT_JOINT_WEIGHTS}),
    }
    for kind in ("face_down", "face_up", "side", "standing"):
        m[f"start_{kind}"] = MetricsTermCfg(func=microduck_mdp.getup_start_kind_is, reduce="last", params={"kind": kind})
        m[f"stood_{kind}"] = MetricsTermCfg(func=microduck_mdp.getup_stood_given_kind, reduce="last",
                                            params={"kind": kind, "target_height": home_z})
    cfg.metrics = {**(cfg.metrics or {}), **m}

    if light_dr:
        apply_light_dr(cfg)
    term = cfg.events["encoder_bias"]
    cfg.events["encoder_bias"] = replace(term, params={**term.params, "bias_range": ENCODER_BIAS_RANGE})
    return cfg


MicroduckGetUpRlCfg = replace(
    MicroduckRlCfg,
    actor=replace(
        MicroduckRlCfg.actor,
        # 0.3 (velocity 0.2): the get-up needs larger exploratory moves than a gait;
        # the noise lands on the servo targets directly (action scale 1).
        distribution_cfg={**MicroduckRlCfg.actor.distribution_cfg, "init_std": 0.3},
    ),
    experiment_name="getup",
    run_name="getup",
    max_iterations=3000,
)
MicroduckGetUpLightDrRlCfg = replace(MicroduckGetUpRlCfg, experiment_name="getup_lightdr", run_name="getup_lightdr")
MicroduckGetUpNoBattRlCfg = replace(MicroduckGetUpRlCfg, experiment_name="getup_nobatt", run_name="getup_nobatt")
MicroduckGetUpNoBattLightDrRlCfg = replace(
    MicroduckGetUpRlCfg, experiment_name="getup_nobatt_lightdr", run_name="getup_nobatt_lightdr"
)

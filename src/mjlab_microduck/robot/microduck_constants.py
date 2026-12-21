"""The ONE robot this repo trains for: the rebuilt, tethered Microduck.

11 Waveshare ST3215-HS (legs + neck_pitch) + SCS0009 head servos, no battery pack
(the empty holder stays on the trunk), backward (bird-style) knees.

Where each number comes from:
  - geometry (meshes, axes, link lengths): the CAD, through cad/build_mjcf.py;
  - every other physical number: the robot, recorded with source and date in
    robot/robot_facts_nobatt.json (tests/test_facts_sources.py fails when a physical
    constant here, in servo_specs.py or in motors/ has no entry there);
  - HOME: solved on the model (below), not a robot measurement.

"NOBATT" stays in the names only because deploy/ and the notebooks use them; there is
no other robot in this repo.
"""

import os
from pathlib import Path

import math

import mujoco
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from mjlab_microduck import motors
from mjlab_microduck.actuator import (
    BacklashEncoderBamActuatorCfg,
    FrictionDRBamActuatorCfg,
)

_ROBOT_DIR: Path = Path(os.path.dirname(__file__)) / "microduck"

# Models written by `cad/build_mjcf.py <asm> --no-battery`. walk = feet (+ the holder
# box as the trunk floor detector) collide; groundcontact = curated floor set;
# allcollisions = every part. *_backlash = +-1 deg serial play per servo
# (passive_<joint>_backlash hinges).
MICRODUCK_WALK_NOBATT_XML: Path = _ROBOT_DIR / "robot_walk_nobatt.xml"
MICRODUCK_WALK_BACKLASH_NOBATT_XML: Path = _ROBOT_DIR / "robot_walk_backlash_nobatt.xml"
MICRODUCK_GROUNDCONTACT_NOBATT_XML: Path = _ROBOT_DIR / "robot_groundcontact_nobatt.xml"
MICRODUCK_GROUNDCONTACT_BACKLASH_NOBATT_XML: Path = _ROBOT_DIR / "robot_groundcontact_backlash_nobatt.xml"
MICRODUCK_ALLCOLLISIONS_NOBATT_XML: Path = _ROBOT_DIR / "robot_allcollisions_nobatt.xml"
MICRODUCK_ALLCOLLISIONS_BACKLASH_NOBATT_XML: Path = _ROBOT_DIR / "robot_allcollisions_backlash_nobatt.xml"
for _p in (MICRODUCK_WALK_NOBATT_XML, MICRODUCK_WALK_BACKLASH_NOBATT_XML,
           MICRODUCK_GROUNDCONTACT_NOBATT_XML, MICRODUCK_GROUNDCONTACT_BACKLASH_NOBATT_XML,
           MICRODUCK_ALLCOLLISIONS_NOBATT_XML, MICRODUCK_ALLCOLLISIONS_BACKLASH_NOBATT_XML):
    assert _p.exists(), f"XML not found: {_p}"

# The lowest trunk part: the empty battery holder's box. Its contact with the floor
# ends a walk / stand episode (the trunk is on the ground).
TRUNK_FLOOR_GEOM = "batteryholder_collision"
# Servo housings carry collision geoms named <body>_<k>_servo_collision (cad/build_mjcf.py).
SERVO_GEOM_SUFFIX = "_servo_collision"


def get_walk_nobatt_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_WALK_NOBATT_XML))


def get_walk_backlash_nobatt_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_WALK_BACKLASH_NOBATT_XML))


def get_standup_nobatt_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_GROUNDCONTACT_NOBATT_XML))


def get_backlash_nobatt_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_GROUNDCONTACT_BACKLASH_NOBATT_XML))


def get_allcollisions_nobatt_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_ALLCOLLISIONS_NOBATT_XML))


def get_allcollisions_backlash_nobatt_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_ALLCOLLISIONS_BACKLASH_NOBATT_XML))


# THE STANDING POSE = the friend's hand-set standing pose, read off the robot
# (2026-12-20): his leg servo steps converted to joint angles with the calibrated
# robot map (md5 eb560ae0), deploy/pose_friend_steps.json. Chief ruling 2026-12-20: this
# is the default pose; the HOME that was solved on the CAD model is gone. The tip
# windows and the still pose were measured in it. It is NOT mirrored (the robot's own
# zeros). Neck 20 deg, head 20 / 0 / 0. Policy joint order.
# Joint zero = the CAD assembly pose; backward (bird-style) knees: left knee POSITIVE
# bends the leg backward (right mirrored).
STAND_POSE_RAD = {
    "left_hip_yaw": 0.012272, "left_hip_roll": -0.041417, "left_hip_pitch": 0.644579,
    "left_knee": 0.954289, "left_ankle": 0.366315,
    "neck_pitch": 0.3491, "head_pitch": 0.3491, "head_yaw": 0.0, "head_roll": 0.0,
    "right_hip_yaw": -0.001534, "right_hip_roll": -0.024544, "right_hip_pitch": -0.681394,
    "right_knee": -0.973004, "right_ankle": -0.366008,
}
HOME_NECK_PITCH = STAND_POSE_RAD["neck_pitch"]   # rad
HOME_HEAD_PITCH = STAND_POSE_RAD["head_pitch"]   # rad
# Spawn: the pose with the feet flat on the floor, measured on the model
# (tests/test_robot_regression.py). The left sole is flat with the trunk pitched
# -3.3 deg (nose up; the right one at -4.3: the pose is not mirrored), and the lowest
# sole point is then on the floor with the trunk origin 151.3 mm up.
# The pitch is applied by each task's reset event (reset_base pose_range "pitch", the
# get-up reset's standing_pitch_rad), NOT by init_state.rot: mjlab's reset multiplies the
# default rotation by the random yaw on the wrong side, which turns a default pitch into
# a roll for a robot facing sideways (measured: spawn pitch -2.7..+3.2 deg, every env on
# its face within 0.6 s of zero actions).
NOBATT_HOME_BASE_PITCH = -0.0576   # rad (-3.3 deg), about +y
NOBATT_HOME_TRUNK_Z = 0.1513       # m, trunk_base origin above the floor
NOBATT_HOME_FRAME = EntityCfg.InitialStateCfg(
    joint_pos={rf"^{name}$": value for name, value in STAND_POSE_RAD.items()},
    joint_vel={".*": 0.0},
)
# The backlash joints (passive_<joint>_backlash) start at 0.
NOBATT_BACKLASH_HOME_FRAME = EntityCfg.InitialStateCfg(
    joint_pos={r".*_backlash$": 0.0, **NOBATT_HOME_FRAME.joint_pos},
    joint_vel={".*": 0.0},
)

# POSE G: the pose the robot trains in (user decision 2026-12-21). The friend's pose
# with mirrored sagittal deltas (LEFT sign: hip pitch +15.67, knee +30, ankle +14.32
# deg), solved on the f11db929 model for flat soles and the CoM over the support
# centre; neck/head 20/20 and the hip yaw/roll the friend's. Values = the robot's
# deploy/pose_G.json (map md5 eb560ae0), so the policy's default pose is the robot's.
POSE_G_RAD = {
    "left_hip_yaw": 0.012272, "left_hip_roll": -0.041417, "left_hip_pitch": 0.918043,
    "left_knee": 1.477945, "left_ankle": 0.616276,
    "neck_pitch": 0.3491, "head_pitch": 0.3491, "head_yaw": 0.0, "head_roll": 0.0,
    "right_hip_yaw": -0.001534, "right_hip_roll": -0.024544, "right_hip_pitch": -0.95487,
    "right_knee": -1.49662, "right_ankle": -0.616101,
}
# Spawn in G, measured on the model as for HOME (tests/test_pose_g.py): the left sole
# is flat with the trunk pitched -3.4 deg and the lowest sole point is on the floor
# with the trunk origin 142.4 mm up (8.9 mm lower than the friend's pose).
NOBATT_G_BASE_PITCH = -0.0593      # rad (-3.4 deg), about +y
NOBATT_G_TRUNK_Z = 0.1424          # m
NOBATT_G_FRAME = EntityCfg.InitialStateCfg(
    joint_pos={rf"^{name}$": value for name, value in POSE_G_RAD.items()},
    joint_vel={".*": 0.0},
)
NOBATT_BACKLASH_G_FRAME = EntityCfg.InitialStateCfg(
    joint_pos={r".*_backlash$": 0.0, **NOBATT_G_FRAME.joint_pos},
    joint_vel={".*": 0.0},
)

# Contact: the friction cone the training sim AND the deployment sim use. MuJoCo's
# default (pyramidal, impratio 1) lets a standing sole creep under any steady
# sideways force: 2 N for 10 s slid the feet 132 mm and turned the robot over
# (friction 1.0 or 0.6 alike). Elliptic with impratio 10: 3.7 mm. Pyramidal with
# impratio 3-30 also stops the creep at no cost but widens the tip windows to
# 17.5-18.5 deg (robot 14) and fails the gate; elliptic keeps them at 16-16.5.
# MuJoCo Warp has no noslip solver. Cost: 4.8-6.9x per step on CPU (2026-12-21).
CONTACT_CONE = "elliptic"
CONTACT_IMPRATIO = 10.0

FULL_COLLISION = CollisionCfg(
    geom_names_expr=[".*_collision"],
    condim={r"^(left|right)_foot_collision$": 3, ".*_collision": 1},
    priority={r"^(left|right)_foot_collision$": 1},
    friction={r"^(left|right)_foot_collision$": (1.0,)},
)

# Get-up task: the robot lies on, pushes off and pivots on any part, so every
# hull needs real friction. FULL_COLLISION gives non-foot hulls condim 1
# (frictionless): a face-down get-up that props on the head would slide.
# Printed shell (PLA/PETG) on a hard floor is ~0.3-0.5; NON_FOOT_FRICTION is
# the nominal value, randomized per env in the get-up task. priority 1 on every
# robot geom so the ROBOT's friction is used against the floor (MuJoCo takes
# the higher-priority geom's value; at equal priority it takes the max, and the
# floor is 1.0). Every hull is named *_collision by cad/build_mjcf.py.
NON_FOOT_FRICTION = 0.5
GETUP_COLLISION = CollisionCfg(
    geom_names_expr=[".*_collision"],
    condim=3,
    priority=1,
    friction={r"^(left|right)_foot_collision$": (1.0,), ".*_collision": (NON_FOOT_FRICTION,)},
)

# Actuators: two BAM groups on purpose. Each group owns a supply, and the robot has
# two: the tether for legs + neck_pitch, a 6 V regulator for the head. Values and
# their provenance: mjlab_microduck/motors/__init__.py and robot_facts_nobatt.json.
NOBATT_VIN_RANGE = motors.ST3215_VIN_RANGE
NOBATT_VIN_DROP_GAIN_RANGE = motors.ST3215_VIN_DROP_GAIN_RANGE
_LEG_KWARGS = dict(
    json_path=motors.ST3215HS_JSON,
    target_names_expr=(motors.LEG_JOINTS_EXPR,),
    kp_fw=motors.ST3215_KP_FW,
    vin_range=NOBATT_VIN_RANGE,
    vin_drop_gain_range=NOBATT_VIN_DROP_GAIN_RANGE,
    vin_min=motors.ST3215_VIN_MIN,
    delay_min_lag=motors.DELAY_MIN_LAG,
    delay_max_lag=motors.DELAY_MAX_LAG,
)
_HEAD_KWARGS = dict(
    json_path=motors.SCS0009_JSON,
    target_names_expr=(motors.HEAD_JOINTS_EXPR,),
    kp_fw=motors.SCS0009_KP_FW,
    vin_range=motors.SCS0009_VIN_RANGE,
    delay_min_lag=motors.DELAY_MIN_LAG,
    delay_max_lag=motors.DELAY_MAX_LAG,
)
nobatt_actuator_groups = (
    FrictionDRBamActuatorCfg(**_LEG_KWARGS),
    FrictionDRBamActuatorCfg(**_HEAD_KWARGS),
)
# Same, but the firmware position loop reads the encoder THROUGH the backlash hinges
# (the real encoder is on the output side of the gear play).
nobatt_backlash_actuator_groups = (
    BacklashEncoderBamActuatorCfg(**_LEG_KWARGS),
    BacklashEncoderBamActuatorCfg(**_HEAD_KWARGS),
)


def _nobatt_cfg(spec_fn, backlash: bool, collision: CollisionCfg) -> EntityCfg:
    return EntityCfg(
        spec_fn=spec_fn,
        init_state=NOBATT_BACKLASH_HOME_FRAME if backlash else NOBATT_HOME_FRAME,
        collisions=(collision,),
        articulation=EntityArticulationInfoCfg(
            actuators=nobatt_backlash_actuator_groups if backlash else nobatt_actuator_groups,
            soft_joint_pos_limit_factor=0.9,
        ),
    )


MICRODUCK_WALK_NOBATT_ROBOT_CFG = _nobatt_cfg(get_walk_nobatt_spec, False, FULL_COLLISION)
MICRODUCK_WALK_BACKLASH_NOBATT_ROBOT_CFG = _nobatt_cfg(get_walk_backlash_nobatt_spec, True, FULL_COLLISION)
MICRODUCK_STANDUP_NOBATT_ROBOT_CFG = _nobatt_cfg(get_standup_nobatt_spec, False, FULL_COLLISION)
MICRODUCK_BACKLASH_NOBATT_ROBOT_CFG = _nobatt_cfg(get_backlash_nobatt_spec, True, FULL_COLLISION)
MICRODUCK_ALLCOLLISIONS_NOBATT_ROBOT_CFG = _nobatt_cfg(get_allcollisions_nobatt_spec, False, FULL_COLLISION)
MICRODUCK_ALLCOLLISIONS_BACKLASH_NOBATT_ROBOT_CFG = _nobatt_cfg(get_allcollisions_backlash_nobatt_spec, True, FULL_COLLISION)
# Get-up: every hull collides with friction (GETUP_COLLISION).
MICRODUCK_GETUP_NOBATT_ROBOT_CFG = _nobatt_cfg(get_allcollisions_nobatt_spec, False, GETUP_COLLISION)
MICRODUCK_GETUP_BACKLASH_NOBATT_ROBOT_CFG = _nobatt_cfg(get_allcollisions_backlash_nobatt_spec, True, GETUP_COLLISION)

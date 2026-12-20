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


# HOME (standing pose), SOLVED ON THE MODEL, 2026-12-18/20. Joint zero = the CAD
# assembly pose. Backward (bird-style) knees (user decision 2026-12-18): at knee 0 the
# CAD leg is bent 31.4 deg forward, it is straight at left knee +0.548 rad, and left
# knee POSITIVE bends it backward (right mirrored). Foot pitch = hip_pitch - knee +
# ankle (left), so the foot is flat with ankle = knee - hip_pitch.
#   knee: +1.0716 rad = a 30.0 deg backward bend;
#   hip pitch: CoM over the middle of the feet (0.8058 on the 1120 g model) minus
#     0.04 rad, the middle of the window in which 8 of 8 noisy 3 s holds stand on the
#     plain and backlash models (max tilt 5.4 / 10.2 deg);
#   trunk z: lowest sole point at z = 0 with the flat sole.
# Re-solve after any mass or geometry change.
HOME_KNEE = 1.0716               # rad, left (right is negated)
NOBATT_HOME_HIP_PITCH = 0.7658   # rad, left (right is negated)
NOBATT_HOME_ANKLE = round(HOME_KNEE - NOBATT_HOME_HIP_PITCH, 4)   # 0.3058, left: foot flat
NOBATT_HOME_TRUNK_Z = 0.1469     # m, trunk_base origin above the floor
HOME_NECK_PITCH = 0.3491         # rad
HOME_HEAD_PITCH = 0.3491         # rad
NOBATT_HOME_FRAME = EntityCfg.InitialStateCfg(
    joint_pos={
        r".*hip_yaw.*": 0.0,
        r".*hip_roll.*": 0.0,
        r".*left_hip_pitch.*": NOBATT_HOME_HIP_PITCH,
        r".*right_hip_pitch.*": -NOBATT_HOME_HIP_PITCH,
        r".*left_knee.*": HOME_KNEE,
        r".*right_knee.*": -HOME_KNEE,
        r".*left_ankle.*": NOBATT_HOME_ANKLE,
        r".*right_ankle.*": -NOBATT_HOME_ANKLE,
        r".*neck_pitch.*": HOME_NECK_PITCH,
        r".*head_pitch.*": HOME_HEAD_PITCH,
        r".*head_yaw.*": 0.0,
        r".*head_roll.*": 0.0,
    },
    joint_vel={".*": 0.0},
)
# The unanchored patterns above would also match passive_<joint>_backlash and start it
# outside its +-1 deg range. First match wins, so the backlash rule goes first.
NOBATT_BACKLASH_HOME_FRAME = EntityCfg.InitialStateCfg(
    joint_pos={r".*_backlash$": 0.0, **NOBATT_HOME_FRAME.joint_pos},
    joint_vel={".*": 0.0},
)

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

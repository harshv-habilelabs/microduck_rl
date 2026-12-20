import os
from pathlib import Path

import mujoco
from mjlab.actuator import XmlActuatorCfg

from mjlab_microduck import motors
from mjlab_microduck.actuator import (
    BacklashEncoderBamActuatorCfg,
    FrictionDRBamActuatorCfg,
)
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg


_ROBOT_DIR: Path = Path(os.path.dirname(__file__)) / "microduck"

MICRODUCK_WALK_XML: Path = _ROBOT_DIR / "robot_walk.xml"
# Ground-contact model (formerly "allcollisions"): curated collision set for
# the parts that touch the floor in body-on-ground tasks (soles, legs, trunk
# shells, head shells, jaw, battery, hips) — NOT every geom. Shared by
# standup / ground-pick / sitstand / roulade / walk-rollers tasks.
MICRODUCK_GROUNDCONTACT_XML: Path = _ROBOT_DIR / "robot_groundcontact.xml"
# TRUE all-collisions model: every part carries a collision geom (70 geoms,
# 37 meshes; power_support demoted to self_collision_only like every variant).
# No task uses it yet — exported 2026-09 for future envs needing full contact.
MICRODUCK_ALLCOLLISIONS_XML: Path = _ROBOT_DIR / "robot_allcollisions.xml"
# 70mm / 15g ball prop for the BallKick task.
MICRODUCK_BALL_XML: Path = _ROBOT_DIR / "ball.xml"
# Roller-skate model: 14 actuated joints + passive wheel hinges (passive_*wheel).
MICRODUCK_GROUNDCONTACT_ROLLERS_XML: Path = _ROBOT_DIR / "robot_groundcontact_rollers.xml"
# Backlash models: every servo joint gets an unactuated passive_<joint>_backlash
# hinge in series (±1° play, 2° total). Exported via
# config_mjcf_{groundcontact,walk}_backlash.json (add_backlash.py post-processor).
MICRODUCK_GROUNDCONTACT_BACKLASH_XML: Path = _ROBOT_DIR / "robot_groundcontact_backlash.xml"
MICRODUCK_WALK_BACKLASH_XML: Path = _ROBOT_DIR / "robot_walk_backlash.xml"
MICRODUCK_GROUNDCONTACT_ROLLERS_BACKLASH_XML: Path = _ROBOT_DIR / "robot_groundcontact_rollers_backlash.xml"
MICRODUCK_ALLCOLLISIONS_BACKLASH_XML: Path = _ROBOT_DIR / "robot_allcollisions_backlash.xml"

assert MICRODUCK_WALK_XML.exists(), f"XML not found: {MICRODUCK_WALK_XML}"
assert MICRODUCK_GROUNDCONTACT_XML.exists(), f"XML not found: {MICRODUCK_GROUNDCONTACT_XML}"
assert MICRODUCK_ALLCOLLISIONS_XML.exists(), f"XML not found: {MICRODUCK_ALLCOLLISIONS_XML}"
assert MICRODUCK_BALL_XML.exists(), f"XML not found: {MICRODUCK_BALL_XML}"
assert MICRODUCK_GROUNDCONTACT_ROLLERS_XML.exists(), f"XML not found: {MICRODUCK_GROUNDCONTACT_ROLLERS_XML}"
assert MICRODUCK_GROUNDCONTACT_BACKLASH_XML.exists(), f"XML not found: {MICRODUCK_GROUNDCONTACT_BACKLASH_XML}"
assert MICRODUCK_WALK_BACKLASH_XML.exists(), f"XML not found: {MICRODUCK_WALK_BACKLASH_XML}"
assert MICRODUCK_GROUNDCONTACT_ROLLERS_BACKLASH_XML.exists(), f"XML not found: {MICRODUCK_GROUNDCONTACT_ROLLERS_BACKLASH_XML}"
assert MICRODUCK_ALLCOLLISIONS_BACKLASH_XML.exists(), f"XML not found: {MICRODUCK_ALLCOLLISIONS_BACKLASH_XML}"


def get_walk_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_WALK_XML))


def get_standup_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_GROUNDCONTACT_XML))


def get_ground_pick_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_GROUNDCONTACT_XML))


def get_walk_rollers_spec() -> mujoco.MjSpec:
    # NOTE: was loading robot_groundcontact.xml (no wheels) — the roller env
    # silently ran on the wheel-less standup model.
    return mujoco.MjSpec.from_file(str(MICRODUCK_GROUNDCONTACT_ROLLERS_XML))


SERVO_MESH_NAME = "xl330"
SERVO_GEOM_SUFFIX = "_servo_collision"


def name_servo_collision_geoms(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """Name every collision geom that is an XL330 housing mesh.

    The onshape-to-robot export leaves collision geoms unnamed (only the two
    foot soles are named by the export config). The protective-fall tasks need a
    contact sensor on the servo housings specifically — a servo hitting the floor
    is the event that strips gears — so this names each housing collision geom
    ``<body>_<k>_servo_collision``. The ``_collision`` suffix puts them under
    FULL_COLLISION (condim 1) like the other named collision geoms.

    Leg/trunk ST3215 housings are already named this way by cad/build_mjcf.py;
    only the placeholder head's XL330 meshes are named here.
    """
    counts: dict[str, int] = {}
    for geom in spec.geoms:
        if geom.meshname != SERVO_MESH_NAME or (geom.contype == 0 and geom.conaffinity == 0):
            continue
        body = geom.parent.name
        k = counts.get(body, 0)
        counts[body] = k + 1
        geom.name = f"{body}_{k}{SERVO_GEOM_SUFFIX}"
    return spec


def get_allcollisions_spec() -> mujoco.MjSpec:
    return name_servo_collision_geoms(mujoco.MjSpec.from_file(str(MICRODUCK_ALLCOLLISIONS_XML)))


def get_allcollisions_backlash_spec() -> mujoco.MjSpec:
    return name_servo_collision_geoms(mujoco.MjSpec.from_file(str(MICRODUCK_ALLCOLLISIONS_BACKLASH_XML)))


def get_ball_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_BALL_XML))


def get_backlash_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_GROUNDCONTACT_BACKLASH_XML))


def get_walk_backlash_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_WALK_BACKLASH_XML))


def get_rollers_backlash_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_GROUNDCONTACT_ROLLERS_BACKLASH_XML))


# Standing pose for the CAD-built legs (cad/build_mjcf.py; joint zero = the CAD
# assembly pose). BACKWARD (bird-style) KNEES since 2026-12-18 (user decision).
# Geometry (sagittal plane, measured on the model): at knee 0 the CAD leg is bent
# 31.4 deg FORWARD (knee point ~15 mm ahead of the hip-ankle line); the leg is
# straight at left knee +0.548 rad; left knee POSITIVE bends it backward (right
# knee mirrored, negative). Foot pitch = hip_pitch - knee + ankle (left), so the
# foot stays flat with ankle = knee - hip_pitch.
# HOME: knee +1.0716 rad = a 30.0 deg BACKWARD bend (knee point 14.2 mm behind the
# hip-ankle line; trunk z 0.1467 with the flat sole, i.e. the mirror image of the CAD forward bend);
# trunk upright; feet flat; hip pitch = the CoM-over-the-middle-of-the-feet
# solution (0.9025, same rule as before, neck/head at HOME) MINUS 0.04 rad (CoM
# 3.5 mm behind the feet' middle). Why the offset: held 3 s on the Feetech BAM model
# (CPU, command delay, training collisions, 8 starts +-0.03 rad / 0-2 deg tilt), the
# rule solution stands 8/8 on the plain models but the backlash twins fall forward
# 1-3/8; a hip sweep found every variant (plain, backlash with and without the
# encoder view, battery and no-battery) 8/8 for offsets -0.05..-0.03 rad, so HOME
# takes the window's middle. Result: 8/8 everywhere; max tilt 4.9 deg (plain) /
# 9.3 deg (backlash); settles 0.2-3.8 deg forward (backlash 0.6-8.5).
# Mass: the calibrated 1360 g model (cad/build_mjcf.py MASS_CALIBRATION).
# The leg joint ranges were swept (cad/sweep_joint_limits.py) about the OLD
# knee-0 HOME; no self-contact at this HOME on any collision model, knee upper
# margin 0.48 rad. Re-solve after any mass change.
HOME_KNEE = 1.0716        # rad, left (right is negated): 30 deg backward bend
HOME_HIP_PITCH = 0.8625   # rad, left (right is negated)
HOME_ANKLE = round(HOME_KNEE - HOME_HIP_PITCH, 4)   # 0.2091, left: foot flat
HOME_TRUNK_Z = 0.1467     # m, trunk_base origin above the floor: lowest sole point at z=0
# (0.1492 before 2026-12-20; the flat collision sole, cad/build_mjcf.py
# FOOT_SOLE_CUT_MM, takes 2.5 mm off the hull's lowest point. Hip pitch kept:
# the sole outline, and so the feet' middle, is unchanged.)
HOME_FRAME = EntityCfg.InitialStateCfg(
    joint_pos={
        r".*hip_yaw.*": 0.0,
        r".*hip_roll.*": 0.0,
        r".*left_hip_pitch.*": HOME_HIP_PITCH,
        r".*right_hip_pitch.*": -HOME_HIP_PITCH,
        r".*left_knee.*": HOME_KNEE,
        r".*right_knee.*": -HOME_KNEE,
        r".*left_ankle.*": HOME_ANKLE,
        r".*right_ankle.*": -HOME_ANKLE,
        # Head (designer head CAD, see cad/build_mjcf.py / cad/designer_head.py)
        r".*neck_pitch.*": 0.3491,
        r".*head_pitch.*": 0.3491,
        r".*head_yaw.*": 0.0,
        r".*head_roll.*": 0.0,
    },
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

# -- Old actuator (XML position, MuJoCo built-in PD + friction) --
# actuators = DelayedActuatorCfg(
    # delay_min_lag=0,
    # delay_max_lag=3,
    # base_cfg=XmlPositionActuatorCfg(joint_names_expr=(r".*",)),
# )

# -- BAM M6 actuator (full voltage control + load-dependent friction) --
# Exclude passive_* joints (jaw linkage in the new model has no XML actuator).
# Voltage domain randomization (mirrors mjlab_microban):
#   - vin_range: per-env battery voltage sampled at startup (replaces fixed vin)
#   - vin_drop_gain_range: load-dependent voltage sag V_drop = gain * sum(|tau|)
#   - vin_min: hard floor on the effective voltage after sag
# kp_fw kept at 200 (microduck's preserved firmware stiffness; microban uses 125).
# Metal-gear XL330-M288-T on the most loaded joints (knees, hip pitches, neck
# pitch), plastic-gear XL330 elsewhere. The metal-gear model includes the 1 A
# supply current limit that ROBOTIS's V4 firmware enforces in position control
# (duck-control CURRENT_LIMIT_MA); the plastic-gear servos are modelled without
# it. One actuator group with per-joint parameters, so all servos share the same
# battery (see mjlab_microduck.bam_servos).
METAL_GEAR_JOINTS_EXPR = r"(left|right)_hip_pitch|(left|right)_knee|neck_pitch"
METAL_GEAR_PER_JOINT_MOTORS = ((METAL_GEAR_JOINTS_EXPR, "xl330m288t-MG"),)

# Metal gears are the default (production robots have them; metal-gear policies
# also run on all-plastic robots). To train as before (plastic-gear XL330 on
# every joint), prefix the command with MICRODUCK_PLASTIC_GEARS=1 (forwarded to
# HF Jobs). Recorded in the run's env cfg (actuator per_joint_motors = ()).
PLASTIC_GEARS_ENV = "MICRODUCK_PLASTIC_GEARS"
PLASTIC_GEARS = os.environ.get(PLASTIC_GEARS_ENV, "").strip().lower() in ("1", "true", "yes")
if PLASTIC_GEARS:
    print(f"[microduck] {PLASTIC_GEARS_ENV}=1: plastic-gear XL330 on every joint (no metal gears)")

# ===========================================================================
# The XL330 settings below are the UPSTREAM robot's. The default motors on this
# branch are the Feetech ones further down (``mjlab_microduck.motors``). Set
# MICRODUCK_XL330=1 to get the XL330 group back, e.g. to replay an old policy.
# ===========================================================================
_BAM_ACTUATOR_KWARGS = dict(
    motor_name="xl330",
    model="m6",
    per_joint_motors=() if PLASTIC_GEARS else METAL_GEAR_PER_JOINT_MOTORS,
    target_names_expr=(r"^(?!passive_).*",),
    kp_fw=200.0,  # microduck's preserved firmware stiffness (microban uses 125)
    # vin_range=(6.9, 7.9),
    vin_range=(6.5, 8.2),
    vin_drop_gain_range=(0.0, 0.2),
    vin_min=6.0,
    # max_current=1.75,
    delay_min_lag=3,
    delay_max_lag=6,
)
actuators = FrictionDRBamActuatorCfg(**_BAM_ACTUATOR_KWARGS)

# Same BAM actuator, but the firmware position loop reads the encoder THROUGH
# the passive_<joint>_backlash hinges (the real encoder is on the output side
# of the gear play). Only for the backlash model; the target regex already
# excludes the passive_* backlash joints from actuation.
backlash_actuators = BacklashEncoderBamActuatorCfg(**_BAM_ACTUATOR_KWARGS)

# -- Feetech motors (default) ------------------------------------------------
# Two groups on purpose: each BAM actuator owns a supply, and the robot really
# has two (3S pack for legs + neck_pitch, 6 V regulator for the head). Values
# and their provenance: mjlab_microduck/motors/__init__.py. Not bench-fitted for
# these exact parts, so servo_specs.RETARGET_COMPLETE stays False.
_FEETECH_LEG_KWARGS = dict(
    json_path=motors.ST3215HS_JSON,
    target_names_expr=(motors.LEG_JOINTS_EXPR,),
    kp_fw=motors.ST3215_KP_FW,
    vin_range=motors.ST3215_VIN_RANGE,
    vin_drop_gain_range=motors.ST3215_VIN_DROP_GAIN_RANGE,
    vin_min=motors.ST3215_VIN_MIN,
    delay_min_lag=motors.DELAY_MIN_LAG,
    delay_max_lag=motors.DELAY_MAX_LAG,
)
_FEETECH_HEAD_KWARGS = dict(
    json_path=motors.SCS0009_JSON,
    target_names_expr=(motors.HEAD_JOINTS_EXPR,),
    kp_fw=motors.SCS0009_KP_FW,
    vin_range=motors.SCS0009_VIN_RANGE,
    delay_min_lag=motors.DELAY_MIN_LAG,
    delay_max_lag=motors.DELAY_MAX_LAG,
)

XL330_ENV = "MICRODUCK_XL330"
USE_XL330 = os.environ.get(XL330_ENV, "").strip().lower() in ("1", "true", "yes")

if USE_XL330:
    print(f"[microduck] {XL330_ENV}=1: upstream XL330 motors, NOT this robot's")
    actuator_groups = (actuators,)
    backlash_actuator_groups = (backlash_actuators,)
else:
    actuator_groups = (
        FrictionDRBamActuatorCfg(**_FEETECH_LEG_KWARGS),
        FrictionDRBamActuatorCfg(**_FEETECH_HEAD_KWARGS),
    )
    backlash_actuator_groups = (
        BacklashEncoderBamActuatorCfg(**_FEETECH_LEG_KWARGS),
        BacklashEncoderBamActuatorCfg(**_FEETECH_HEAD_KWARGS),
    )

# -- BAM M4 actuator
# actuators = DelayedActuatorCfg(
    # delay_min_lag=0,
    # delay_max_lag=3,
    # base_cfg=make_bam_m4_actuator_cfg(),
# )

# HOME frame for the backlash model. HOME_FRAME's unanchored patterns
# (e.g. r".*left_hip_roll.*") would also match passive_left_hip_roll_backlash
# and try to initialize it at -0.0873 rad — outside its ±1° range. Pattern
# matching is first-match-wins in declaration order, so the anchored backlash
# rule placed FIRST pins every backlash joint at 0 and the servo joints fall
# through to the normal HOME values.
BACKLASH_HOME_FRAME = EntityCfg.InitialStateCfg(
    joint_pos={r".*_backlash$": 0.0, **HOME_FRAME.joint_pos},
    joint_vel={".*": 0.0},
)

MICRODUCK_WALK_ROBOT_CFG = EntityCfg(
    spec_fn=get_walk_spec,
    init_state=HOME_FRAME,
    collisions=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=actuator_groups,
        soft_joint_pos_limit_factor=0.9,
    ),
)

MICRODUCK_STANDUP_ROBOT_CFG = EntityCfg(
    spec_fn=get_standup_spec,
    init_state=HOME_FRAME,
    collisions=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=actuator_groups,
        soft_joint_pos_limit_factor=0.9,
    ),
)

# True full-collision model (every part collides, servo housings named — see
# name_servo_collision_geoms). For tasks where the robot falls onto arbitrary
# parts and the reward must know WHICH part hit: VelStand / protective fall.
MICRODUCK_ALLCOLLISIONS_ROBOT_CFG = EntityCfg(
    spec_fn=get_allcollisions_spec,
    init_state=HOME_FRAME,
    collisions=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=actuator_groups,
        soft_joint_pos_limit_factor=0.9,
    ),
)

MICRODUCK_GROUND_PICK_ROBOT_CFG = EntityCfg(
    spec_fn=get_ground_pick_spec,
    init_state=HOME_FRAME,
    collisions=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=actuator_groups,
        soft_joint_pos_limit_factor=0.9,
    ),
)

# Backlash robots: base model + ±1° serial backlash hinge per servo.
# Encoder reads through the backlash (BacklashEncoderBamActuator feedback +
# joint_pos/vel_rel_backlash observations — see tasks/backlash.py).
# Groundcontact variant → VelStand/StandUp backlash tasks (mirrors
# MICRODUCK_STANDUP_ROBOT_CFG); walk variant → Velocity backlash
# tasks (mirrors MICRODUCK_WALK_ROBOT_CFG, keeps backlash-vs-base comparisons
# unconfounded by the collision model).
MICRODUCK_BACKLASH_ROBOT_CFG = EntityCfg(
    spec_fn=get_backlash_spec,
    init_state=BACKLASH_HOME_FRAME,
    collisions=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=backlash_actuator_groups,
        soft_joint_pos_limit_factor=0.9,
    ),
)

MICRODUCK_WALK_BACKLASH_ROBOT_CFG = EntityCfg(
    spec_fn=get_walk_backlash_spec,
    init_state=BACKLASH_HOME_FRAME,
    collisions=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=backlash_actuator_groups,
        soft_joint_pos_limit_factor=0.9,
    ),
)

# All-collisions backlash robot → VelStand backlash tasks (mirrors
# MICRODUCK_ALLCOLLISIONS_ROBOT_CFG).
MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG = EntityCfg(
    spec_fn=get_allcollisions_backlash_spec,
    init_state=BACKLASH_HOME_FRAME,
    collisions=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=backlash_actuator_groups,
        soft_joint_pos_limit_factor=0.9,
    ),
)

# Get-up robots: every part collides, with friction (GETUP_COLLISION).
MICRODUCK_GETUP_ROBOT_CFG = EntityCfg(
    spec_fn=get_allcollisions_spec,
    init_state=HOME_FRAME,
    collisions=(GETUP_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=actuator_groups,
        soft_joint_pos_limit_factor=0.9,
    ),
)
MICRODUCK_GETUP_BACKLASH_ROBOT_CFG = EntityCfg(
    spec_fn=get_allcollisions_backlash_spec,
    init_state=BACKLASH_HOME_FRAME,
    collisions=(GETUP_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=backlash_actuator_groups,
        soft_joint_pos_limit_factor=0.9,
    ),
)

# Roller-skate backlash robot: wheels stay free (passive_*wheel untouched by
# add_backlash.py). collisions=() mirrors MICRODUCK_WALK_ROLLERS_ROBOT_CFG —
# roller wheel collision geoms have no explicit names; XML defaults apply.
MICRODUCK_ROLLERS_BACKLASH_ROBOT_CFG = EntityCfg(
    spec_fn=get_rollers_backlash_spec,
    init_state=BACKLASH_HOME_FRAME,
    collisions=(),
    articulation=EntityArticulationInfoCfg(
        actuators=backlash_actuator_groups,
        soft_joint_pos_limit_factor=0.9,
    ),
)

# Free-floating, non-articulated ball prop for the BallKick task. Position is
# set each episode by the reset_ball_in_front_of_foot event; the init pos here
# only matters for the pristine pre-first-reset state.
MICRODUCK_BALL_CFG = EntityCfg(
    spec_fn=get_ball_spec,
    init_state=EntityCfg.InitialStateCfg(pos=(0.3, 0.0, 0.035)),
)

# Roller skate robot: the 4 passive wheel joints (passive_*wheel) have no XML
# actuators; the BAM cfg's target regex already excludes them, so the action
# space stays 14-dimensional. Uses the SAME canonical BAM actuator as every
# other variant (was a plain XmlActuatorCfg PD — an actuator-physics mismatch
# vs the rest of the family, and joint-friction DR was impossible).
MICRODUCK_WALK_ROLLERS_ROBOT_CFG = EntityCfg(
    spec_fn=get_walk_rollers_spec,
    init_state=HOME_FRAME,
    collisions=(),  # roller wheel collision geoms have no explicit names; XML defaults apply
    articulation=EntityArticulationInfoCfg(
        actuators=actuator_groups,
        soft_joint_pos_limit_factor=0.9,
    ),
)

# ===========================================================================
# NO-BATTERY robot (tethered: one power wire, no 240 g pack; the battery holder
# stays on). Models: robot_*_nobatt.xml, written by
# `cad/build_mjcf.py <asm> --no-battery` from their battery twins (identical
# except: no pack mass/visual/collision; trunk mass, CoM and inertia recomputed;
# floor detector `batteryholder_collision` instead of `battery_collision`).
# 1266.9 g vs 1506.9 g; trunk CoM moves +16.3 mm forward (x), +21.9 mm up (z).
# ===========================================================================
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


def get_walk_nobatt_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_WALK_NOBATT_XML))


def get_walk_backlash_nobatt_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_WALK_BACKLASH_NOBATT_XML))


def get_standup_nobatt_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_GROUNDCONTACT_NOBATT_XML))


def get_backlash_nobatt_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_GROUNDCONTACT_BACKLASH_NOBATT_XML))


def get_allcollisions_nobatt_spec() -> mujoco.MjSpec:
    return name_servo_collision_geoms(mujoco.MjSpec.from_file(str(MICRODUCK_ALLCOLLISIONS_NOBATT_XML)))


def get_allcollisions_backlash_nobatt_spec() -> mujoco.MjSpec:
    return name_servo_collision_geoms(mujoco.MjSpec.from_file(str(MICRODUCK_ALLCOLLISIONS_BACKLASH_NOBATT_XML)))


# HOME for the no-battery robot. Without the rear pack the whole-robot CoM sits
# further forward, so HOME_FRAME's hip pitch does not center it. Same knee
# (HOME_KNEE, 30 deg backward), same rule and same -0.04 rad offset as HOME_FRAME
# (rule solution 0.8058 on the calibrated 1120 g model; CoM 3.4 mm behind the feet'
# middle). Same 8-start hold: 8/8 on the plain and backlash twins (encoder view on
# and off), max tilt 5.4 deg (plain) / 10.2 deg (backlash); settles 0.9-4.1 deg
# forward (backlash 2.7-8.8). Only the hip pitches/ankles differ from HOME_FRAME.
# (History: knee-0 HOME 0.2369 for the 1257 g model, 2026-12-16.)
NOBATT_HOME_HIP_PITCH = 0.7658   # rad, left (right is negated)
NOBATT_HOME_ANKLE = round(HOME_KNEE - NOBATT_HOME_HIP_PITCH, 4)   # 0.3058, left: foot flat
NOBATT_HOME_TRUNK_Z = 0.1469     # m, lowest sole point at z=0 (0.1494 before the flat sole, 2026-12-20)
NOBATT_HOME_FRAME = EntityCfg.InitialStateCfg(
    joint_pos={
        **HOME_FRAME.joint_pos,
        r".*left_hip_pitch.*": NOBATT_HOME_HIP_PITCH,
        r".*right_hip_pitch.*": -NOBATT_HOME_HIP_PITCH,
        r".*left_ankle.*": NOBATT_HOME_ANKLE,
        r".*right_ankle.*": -NOBATT_HOME_ANKLE,
    },
    joint_vel={".*": 0.0},
)
NOBATT_BACKLASH_HOME_FRAME = EntityCfg.InitialStateCfg(
    joint_pos={r".*_backlash$": 0.0, **NOBATT_HOME_FRAME.joint_pos},
    joint_vel={".*": 0.0},
)

# Leg/neck supply on the tether. TODO: the tether supply voltage (and its sag
# under load) is UNCONFIRMED; these are the battery tasks' values until the
# supply is chosen and measured. The head SCS0009 group keeps its 6 V regulator.
NOBATT_VIN_RANGE = motors.ST3215_VIN_RANGE
NOBATT_VIN_DROP_GAIN_RANGE = motors.ST3215_VIN_DROP_GAIN_RANGE
if USE_XL330:
    nobatt_actuator_groups = actuator_groups
    nobatt_backlash_actuator_groups = backlash_actuator_groups
else:
    _NOBATT_LEG_KWARGS = {**_FEETECH_LEG_KWARGS, "vin_range": NOBATT_VIN_RANGE,
                          "vin_drop_gain_range": NOBATT_VIN_DROP_GAIN_RANGE}
    nobatt_actuator_groups = (
        FrictionDRBamActuatorCfg(**_NOBATT_LEG_KWARGS),
        FrictionDRBamActuatorCfg(**_FEETECH_HEAD_KWARGS),
    )
    nobatt_backlash_actuator_groups = (
        BacklashEncoderBamActuatorCfg(**_NOBATT_LEG_KWARGS),
        BacklashEncoderBamActuatorCfg(**_FEETECH_HEAD_KWARGS),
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


# Twins of MICRODUCK_{WALK,STANDUP,ALLCOLLISIONS}_ROBOT_CFG and their backlash cfgs.
MICRODUCK_WALK_NOBATT_ROBOT_CFG = _nobatt_cfg(get_walk_nobatt_spec, False, FULL_COLLISION)
MICRODUCK_WALK_BACKLASH_NOBATT_ROBOT_CFG = _nobatt_cfg(get_walk_backlash_nobatt_spec, True, FULL_COLLISION)
MICRODUCK_STANDUP_NOBATT_ROBOT_CFG = _nobatt_cfg(get_standup_nobatt_spec, False, FULL_COLLISION)
MICRODUCK_BACKLASH_NOBATT_ROBOT_CFG = _nobatt_cfg(get_backlash_nobatt_spec, True, FULL_COLLISION)
MICRODUCK_ALLCOLLISIONS_NOBATT_ROBOT_CFG = _nobatt_cfg(get_allcollisions_nobatt_spec, False, FULL_COLLISION)
MICRODUCK_ALLCOLLISIONS_BACKLASH_NOBATT_ROBOT_CFG = _nobatt_cfg(get_allcollisions_backlash_nobatt_spec, True, FULL_COLLISION)
# Get-up twins of MICRODUCK_GETUP{,_BACKLASH}_ROBOT_CFG: every hull collides with
# friction (GETUP_COLLISION), NOBATT HOME, no-battery supply constants.
MICRODUCK_GETUP_NOBATT_ROBOT_CFG = _nobatt_cfg(get_allcollisions_nobatt_spec, False, GETUP_COLLISION)
MICRODUCK_GETUP_BACKLASH_NOBATT_ROBOT_CFG = _nobatt_cfg(get_allcollisions_backlash_nobatt_spec, True, GETUP_COLLISION)

if __name__ == "__main__":
    import mujoco.viewer as viewer
    from mjlab.scene import Scene, SceneCfg
    from mjlab.terrains import TerrainImporterCfg

    SCENE_CFG = SceneCfg(
        terrain=TerrainImporterCfg(terrain_type="plane"),
        entities={"robot": MICRODUCK_WALK_ROBOT_CFG},
    )

    scene = Scene(SCENE_CFG, device="cuda:0")
    viewer.launch(scene.compile())

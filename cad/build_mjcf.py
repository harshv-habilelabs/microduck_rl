#!/usr/bin/env python
"""Build every walking MJCF from the CAD (legs, trunk, neck, head), in one pass.

Single source of truth: the user's CAD assembly STLs for the legs, trunk and
neck servo, and the head. Two head sources (--head):
  designer (default)  the mechanical designer's head CAD (Dec 16 export), an STL
                      dir in the same assembly frame as the body (--head-dir);
                      bodies, joint axes, sites: cad/designer_head.py
  standin             the head designed in code, cad/head/ (design_head.py:
                      stl/*.stl + stl/head_design.json), kept selectable
From them, together:

  joints     axis lines read off the servo placeholders (extract_kinematics.py)
  shapes     every printed part and servo, as visual meshes in its body frame
  collision  the same parts (MuJoCo collides their convex hulls)
  mass       printed parts: wall shell + sparse infill, from each part's own
             volume and surface area (see `printed_props`); servos at the
             datasheet mass; battery at its measured mass; then CALIBRATED to
             the weighed robot (MASS_CALIBRATION, 2026-12-18): non-servo head
             parts x0.70 so the head subtree is 237 g, every other non-servo,
             non-battery part x0.70 so the no-battery robot is 1120 g (weighed
             tethered, battery out: 1087-1150 g); mass and inertia scaled
             together. Factors in the build report ("mass_calibration")
  inertia    full tensor in the body frame, about the body CoM
  sites      foot sites on the real soles

Nothing about the legs or trunk is read from the old Pollen model except
NAMES and CONVENTIONS (axis sign, body-frame orientation), which the task
code, the symmetry functions and the exported policies depend on.

Joint zero = the CAD assembly pose. That is the pose the robot is drawn and
assembled in, so on the real robot "servo at centre (2048) with the horn
fitted in the CAD pose" is joint zero -- no per-joint offset tables. Every
hard-coded joint pose in the task configs refers to the OLD duck's zero and
legs, and must be re-solved for this robot (HOME, keyframes) anyway.

Still NOT from the CAD, because the CAD does not contain them (written into
the report this prints, and into docs):
  - head electronics masses (LUMP_G, ESTIMATES): designer head = Radxa Zero 3W
    ("Controller"), 2 bus servo adapters ("Driver 1/2"), camera, mic: shapes from
    the CAD, masses estimated, spread over each part's convex hull; head wiring
    is a lumped box (no shape). Stand-in head: all lumped boxes (+ speaker, amp).
  - the IMU board itself: the CAD has its holder ("IMU Holder", a trunk part);
    the chip's place on it is assumed (IMU_BOARD_MM, IMU_CHIP_HALF_MM, see `imu_site`)
  - the body electronics (servo bus boards, two UBECs, IMU board, torso wiring):
    lumped masses in BODY_ELEC (ESTIMATES), mass only. The UBECs sit in the old
    battery bay at the back (the user's fact; spot in the bay assumed); the
    others are placed by assumption. No 300 W buck (not on the robot).
  - leg wiring, fasteners, horns: no mass for them anywhere

Run (STL dirs are DATA, pass them as arguments):

    python -I cad/build_mjcf.py <assembly-stl-dir> <battery-stl-dir> --head-dir <designer-head-stl-dir>
    python -I cad/build_mjcf.py <assembly-stl-dir> <battery-stl-dir> --head standin

It rewrites robot_{walk,groundcontact,allcollisions}{,_backlash}.xml in place
and writes meshes to assets/cad/. It is idempotent: run it again after a CAD
change. The roller variants are a different foot and are left alone.

No-battery variant (tethered robot, no 240 g pack):

    python -I cad/build_mjcf.py <assembly-stl-dir> --no-battery --head-dir <designer-head-stl-dir>

THE ROBOT. Two stages: this file writes the CAD model (geometry, CAD masses), then
cad/measured_model.py puts the robot's measurements on it (sole, head mass, total-CoM
shift; read its header). It
writes a parallel set robot_{walk,groundcontact,allcollisions}{,_backlash}_nobatt.xml,
each rewritten from its battery twin (run the battery build first; the twin is
the template). The pack is dropped entirely: its mass and inertia (trunk_base
mass, CoM and inertia are recomputed without it), its visual geom, its
battery_collision box and the cad_battery mesh/material. Everything else is the
battery twin's. The battery holder stays on the robot (an assumption). The
meshes are shared, so this mode neither wipes nor rewrites assets/cad/.

battery_collision was the walk tasks' low-body floor detector ("pack touched
the floor -> end episode"). Its replacement is `batteryholder_collision`:
  - walk models (feet-only collision): a box geom = the bounding box of the
    BatteryHolder CAD mesh in the trunk frame, with battery_collision's class
    and contype/conaffinity ("collision", 3/3);
  - groundcontact / allcollisions: the holder's own hull already carries that
    name (class "collision", as battery_collision had), so no box is added (a
    second geom of the same name would not compile).
The holder sits much higher than the pack did (lowest point trunk z -18 mm;
the pack hung to -102 mm), so it touches the floor only in a real fall.
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import extract_kinematics as ek  # noqa: E402

ROBOT_DIR = HERE.parent / "src/mjlab_microduck/robot/microduck"
MESH_SUBDIR = "cad"

# ---------------------------------------------------------------------------
# Material / print assumptions. These are the ONLY numbers here that are not
# read off a shape or a datasheet. Replace them with the slicer settings used,
# or better, put scale weights of the printed parts into MEASURED_G.
PLA_DENSITY = 1.24e-3   # g/mm^3
WALL_MM = 0.85          # 2 perimeters x 0.42 mm; top/bottom 4 x 0.2 mm ~ the same
INFILL = 0.15           # sparse infill fraction (slicer default 15 %)
ST3215_G = 68.0         # ST3215-HS, datasheet
BATTERY_G = 240.0       # measured pack
# Head (cad/head/design_head.py): parts are STLs already in the trunk frame.
HEAD_DIR = HERE / "head" / "stl"
HEAD_BODIES = {"head_pitch": ("neck_pitch", "neck"), "head_yaw": ("yaw_roll_motion", "neck_pitch"),
               "head_roll": ("jaw_soft", "yaw_roll_motion")}      # joint: (body, parent)
HEAD_AXIS = {"head_pitch": (0.0, 1.0, 0.0), "head_yaw": (0.0, 0.0, 1.0), "head_roll": (-1.0, 0.0, 0.0)}
SCS0009_G = 13.2        # datasheet
# Bought parts in the head, not printed: grams (estimates until weighed).
# ESTIMATES unless a source is named (vendor research 2026-12-09):
#   compute  Radxa Zero 3W: no official mass; 13.6 g one retailer, Pi Zero 2 W
#            class 11-15 g. 13.5 ESTIMATE
#   camera   Radxa Camera 8M 219 board + own lens, no official mass: 5 ESTIMATE
#   speaker  2440 (24 x 40) 4 ohm 2 W slim speaker, no datasheet: 8 ESTIMATE
#   amp      WeAct I2S Speaker Module (PCM5100A + 2x NS4150B), 18.24 sq: 2 ESTIMATE
#   mic      INMP441 breakout, ~14 x 14: 1.2 ESTIMATE
#   wiring   head cable slack: 8 ESTIMATE;  horn: SCS0009 round horn 1.0 ESTIMATE
#   driver   (designer head) Waveshare Bus Servo Adapter (A): 42 x 33 mm, the
#            "Driver 1/2" outline; 16 g Waveshare product page (a retailer lists
#            21.2 g). 16 vendor, unverified
#   driver_urt  FE-URT-1 (BOM "Driver for Motor2", the SCS0009 bus board): 12.5 Seeed listing,
#            unverified; drawn as the CAD's "Driver 2" outline
LUMP_G = {"horn": 1.0, "compute": 13.5, "camera": 5.0, "speaker": 8.0, "amp": 2.0,
          "mic": 1.2, "wiring": 8.0, "driver": 16.0, "driver_urt": 12.5}
# Body electronics, lumped on the trunk: name -> (grams, lower corner (trunk
# frame, mm), size (mm), source). Every mass is an ESTIMATE until weighed; the
# vendor-listed ones are marked so. PLACEMENT IS AN ASSUMPTION: the Dec 9 torso
# has no room for them. A 1 mm free-space map of the torso in front of the
# battery holder (shells, servos, holders, the neck servo swept over the
# head-pose command range, the IMU board) has 44 cm3 free in total and nothing
# thicker than ~10 mm; the boards are ~150 cm3 (the buck alone 70 cm3). So they
# sit, overlapping, at the centroid of that free space (trunk (3, 0, 26) mm),
# mirrored in y, away from the battery bay; mass only, no collision. Only the
# GY-521 has a real place: flat on the IMU Holder (`imu_site`).
BODY_ELEC_CENTRE = (3.0, 0.0, 26.0)
BODY_ELEC = {
    # Waveshare "Servo Driver with ESP32" (the serial bus servo driver board),
    # 65 x 30, 21 g (Waveshare product page). Bus Servo Adapter (A) would be 16 g.
    "elec_servo_driver": (21.0, (-29.5, 3.0, 20.0), (65.0, 30.0, 12.0), "vendor 21 g; height ESTIMATE"),
    # Feetech FE-URT-1: 55.8 x 36.6 x 11.5, 12.5 g (Seeed listing)
    "elec_fe_urt_1": (12.5, (-24.9, -36.3, 20.25), (55.8, 36.6, 11.5), "vendor 12.5 g"),
    # 2x UBEC 5 V 5 A (one 12 V -> 5 V for the Radxa, one for the head servos),
    # 50 x 17 x 10, 18 g each (same SKU at another retailer; range 16-21 g).
    # WHERE: at the BACK of the torso, in the old battery bay (user, 2026-12-21,
    # repeated 2026-12-22). The bay is trunk x -55.6..-34.6 mm, |y| <= 21.5 mm,
    # behind the BatteryHolder; the boards' exact spot in it is ASSUMED (the
    # rear-bay placement of mass_budget/budget_ubec_rear.json): centres
    # (-51, -6, 25.5) and (-45.5, -5, 12) mm, 50 mm along y.
    "elec_ubec_l": (18.0, (-56.0, -31.0, 17.0), (10.0, 50.0, 17.0), "18 g retailer listing; rear bay (user), spot ASSUMED"),
    "elec_ubec_r": (18.0, (-54.0, -30.0, 7.0), (17.0, 50.0, 10.0), "18 g retailer listing; rear bay (user), spot ASSUMED"),
    # The 12 A 300 W buck (65 g) is NOT on the robot (user, 2026-12-21 and
    # 2026-12-22): the tether supplies 12 V and the two UBECs make the 5 V.
    # GY-521 (MPU-6050): ~21 x 16, 1.6 PCB, ~2.5 over the chip, 1.8 g (vendor)
    "elec_gy521": (1.8, None, (16.0, 21.0, 2.5), "vendor 1.8 g; position from the IMU Holder"),
    # Piezo buzzer (BOM "Buzzer", 3-24 V electromagnetic): no published mass; 2 g ESTIMATE.
    # Not in the CAD and not placed by the user: at the torso wiring's centroid (ASSUMED).
    "elec_buzzer": (2.0, (-2.0, -6.0, 23.0), (12.0, 12.0, 6.0), "ESTIMATE 2 g; placement ASSUMED"),
    # Torso wiring: 11 ST3215 bus leads, power leads, connectors. ESTIMATE
    "elec_torso_wiring": (30.0, (-27.0, -30.0, 6.0), (60.0, 60.0, 40.0), "ESTIMATE"),
}
# The designer head carries the two servo bus boards ("Driver 1/2"), so with
# --head designer these trunk lumps are dropped (they are the same boards).
HEAD_MOVED_ELEC = ("elec_servo_driver", "elec_fe_urt_1")
# Printed-part masses come from ONE table, cad/part_masses.json (part name -> grams, with
# a source column per column). Its "use" picks the column: "model" = the shell/infill
# estimate above, scaled by MASS_CALIBRATION (today's training model); "cad_friend_g" =
# the CAD friend's weights (2026-12-21, approx), used AS GIVEN, with no scale factor
# ("calibrate": false). A part given a mass here is never scaled by the calibration.
PART_MASS_TABLE = HERE / "part_masses.json"


def load_part_masses(path: Path = PART_MASS_TABLE) -> tuple[dict, dict[str, float]]:
    """(the table, {part: grams} of the column in use; empty for "model")."""
    t = json.loads(Path(path).read_text())
    col = t["use"]
    if col == "model":
        return t, {}
    return t, {n: float(r[col]) for n, r in t["parts"].items() if r.get(col) is not None}


# Part name -> grams. Overrides the shell/infill model (from the table above).
PART_MASSES, MEASURED_G = load_part_masses()

# MASS CALIBRATION (2026-12-18). The part-by-part model above (printed shell +
# infill, estimated electronics, datasheet servos) came out at 1257.4 g without the
# pack (designer head). The REAL robot, weighed tethered with the battery OUT, is
# 1087-1150 g (user's measurement, 2026-12-18); target the middle, 1120 g. The user
# also judges the head ~50 g lighter than modelled: 286.9 -> 237 g. Two named
# factors, applied to every part's mass AND inertia alike (m0, m1, m2 scaled by
# the same k, so each part keeps its CoM and its shape of inertia):
#   "head"  every NON-servo part of the head subtree = the bodies from the first
#           head joint on: neck (neck_pitch joint; carries the neck ST3215 case),
#           neck_pitch, yaw_roll_motion, jaw_soft (HEAD_BODY_NAMES). Chosen so
#           that subtree weighs head_subtree_g.
#   "rest"  every other NON-servo, NON-battery part (printed trunk/leg parts and
#           the body electronics estimates). Chosen so the no-battery robot
#           weighs nobatt_total_g.
# Servos (ST3215-HS 68 g x11, SCS0009 13.2 g x4) keep their datasheet masses; the
# battery keeps its measured 240 g (battery models = no-battery + 240 g).
# The factors (~0.70 each with the Dec 9 body + Dec 16 head CAD) are written to the
# build report ("mass_calibration"). Set MASS_CALIBRATION = None for the raw model.
MASS_CALIBRATION = {
    "head_subtree_g": 237.0,
    "nobatt_total_g": 1120.0,
    "source": "real robot weighed tethered, battery out: 1087-1150 g (user, 2026-12-18), "
              "target 1120; head ~50 g lighter than modelled (user's estimate)",
}
if not PART_MASSES.get("calibrate", True):
    MASS_CALIBRATION = None          # the table's masses as given: no uniform scale factor
SERVO_KINDS = ("servo", "scs0009")


def cal_group(body: str, kind: str, name: str | None = None) -> str:
    """Calibration group of a part: 'fixed' (servos, battery, parts given a mass in the
    table), 'head' or 'rest'."""
    if kind in SERVO_KINDS or kind == "battery" or name in MEASURED_G:
        return "fixed"
    return "head" if body in HEAD_BODY_NAMES else "rest"


def mass_calibration(raw) -> dict:
    """Factors {'fixed': 1, 'head': kh, 'rest': kr} from the raw part masses
    (raw: body -> [(name, kind, m0, m1, m2)]). The battery is excluded from every
    sum, so battery and no-battery builds get the same factors."""
    g = {"fixed": 0.0, "head": 0.0, "rest": 0.0}
    head_fixed = 0.0
    for b, parts in raw.items():
        for pname, kind, m0, _, _ in parts:
            if kind == "battery":
                continue
            grp = cal_group(b, kind, pname)
            g[grp] += m0
            if grp == "fixed" and b in HEAD_BODY_NAMES:
                head_fixed += m0
    before = {"head_subtree_g": round(g["head"] + head_fixed, 2),
              "nobatt_total_g": round(sum(g.values()), 2)}
    if MASS_CALIBRATION is None:
        return {"factor": {"fixed": 1.0, "head": 1.0, "rest": 1.0}, "before": before, "after": before}
    kh = (MASS_CALIBRATION["head_subtree_g"] - head_fixed) / g["head"]
    kr = (MASS_CALIBRATION["nobatt_total_g"] - MASS_CALIBRATION["head_subtree_g"]
          - (g["fixed"] - head_fixed)) / g["rest"]
    if not (0.3 < kh < 1.5 and 0.3 < kr < 1.5):
        raise SystemExit(f"mass calibration factors implausible: head {kh:.3f}, rest {kr:.3f}")
    after = {"head_subtree_g": round(head_fixed + kh * g["head"], 2),
             "nobatt_total_g": round(g["fixed"] + kh * g["head"] + kr * g["rest"], 2)}
    return {"factor": {"fixed": 1.0, "head": kh, "rest": kr}, "before": before, "after": after,
            "raw_g": {"servos": round(g["fixed"], 2), "head_servos": round(head_fixed, 2),
                      "head_nonservo": round(g["head"], 2), "rest_nonservo": round(g["rest"], 2)},
            **{k: v for k, v in MASS_CALIBRATION.items()}}

# Assembly frame (mm, Z up, +X left, +Y rear) -> trunk_base frame (mm).
# See cad/apply_inertia.py history for how this was established.
R_A2T = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
ORIGIN_A = np.array([0.0, 14.77, 118.19])
ORIGIN_T = np.array([6.0, 0.0, -5.0])


def to_trunk(p_mm):
    """Assembly-frame points (mm, (...,3)) -> trunk frame (mm)."""
    return (np.asarray(p_mm, float) - ORIGIN_A) @ R_A2T.T + ORIGIN_T


# Head source: None = the stand-in (cad/head/stl); else a designer_head.DesignerHead.
_HEAD = None
_HEAD_INFO = None


def use_head(mode: str, head_dir: Path | None = None):
    """Select the head source for load_parts / head_design / build."""
    global _HEAD, _HEAD_INFO
    _HEAD_INFO = None
    if mode == "standin":
        _HEAD = None
        return
    if mode != "designer" or head_dir is None:
        raise SystemExit("--head designer needs --head-dir <designer head STL dir>")
    import designer_head
    _HEAD = designer_head.DesignerHead(Path(head_dir), to_trunk, read_tris)


def trunk_elec():
    return [n for n in BODY_ELEC if _HEAD is None or n not in HEAD_MOVED_ELEC]


# ---------------------------------------------------------------------------
# Bodies. (MJCF name, joint, printed parts, servo parts). %s -> Left/Right.
IMU_HOLDER = "IMU Holder"
TRUNK = dict(printed=["Body_Left", "Body_Right", "Body_Base_Plate", "BatteryHolder", IMU_HOLDER],
             servos=["Body Inside M left", "Body Inside M Right"],
             battery="Battery", elec=list(BODY_ELEC))    # build uses trunk_elec() (head-dependent)
# The neck servo's CASE is the neck link: the trunk shells (Body_Left/Right)
# carry discs bolted to both of its horns, so the horns stay with the trunk and
# the case turns with neck_pitch. Its top carries the head (cad/head).
NECK_SERVO = "Body to Neck M"
LEG = [
    # left body, right body, joint, printed, servos
    ("yaw2roll", "bearing_roll", "hip_yaw", ["Hip_MotorPlate_%s", "Yaw_To_Roll_%s"], ["Yaw to Roll Motor %s"]),
    ("hip_l", "hip_l_2", "hip_roll", ["Hip_%s"], []),
    # The hip-pitch servo ("Cover to Hip M") is housed in the thigh shell; its horn
    # drives Hip_%s. Checked by penetration of the real solids: on the thigh, 0 mm2
    # over +-40 deg of hip pitch; on hip_l, the shell sits >1 mm inside it at any angle.
    ("upper_leg_left", "upper_leg_right", "hip_pitch", ["Shell_%s", "Shell_Motor_Cover_%s"],
     ["Cover to Hip M %s", "Knee to Cover M %s"]),
    ("leg", "leg_2", "knee", ["Knee_%s"], ["Knee to Foot M %s"]),
    ("ankle_left", "ankle_right", "ankle", ["Foot_%s"], []),
]
FOOT_BODY = {"left": "ankle_left", "right": "ankle_right"}
# Foot COLLISION sole (2026-12-20). The designer's "Foot Trial" sole is faceted:
# its two largest bottom faces are rolled ~3 deg outward-up (and there is a
# ~0.7 mm crown along x), so its convex hull stands on the inner edge only (the
# lowest 0.5 mm spanned 56 % of the sole's length, 2 % of its width). The real
# robot stands flat on its soles (tips at ~7 deg back / ~8 deg forward). The
# collision hull is therefore cut by a plane that is level with the floor when
# the foot is flat (trunk-level at joint zero, and at HOME, where hip + ankle
# = knee keeps the foot's orientation), FOOT_SOLE_CUT_MM above the hull's
# lowest point: 2.5 mm leaves a flat face covering ~98 % x 97 % of the sole
# outline. The visual mesh and the mass properties stay the CAD's.
FOOT_SOLE_CUT_MM = 2.5
HEAD_SITES = ("head_camera", "tof", "head_imu", "mouth_tip")
HEAD_BODY_NAMES = ("neck", "neck_pitch", "yaw_roll_motion", "jaw_soft")
HEAD_EXCLUDES = (("jaw_soft", "neck_pitch"), ("jaw_soft", "neck"), ("yaw_roll_motion", "neck"))
HEAD_EXCLUDES_SETS = [set(x) for x in HEAD_EXCLUDES]

# Leg joint ranges come from cad/joint_limits_sweep.json (cad/sweep_joint_limits.py:
# the angle at which real CAD solids first collide, per side and direction). The
# range is that angle minus LIMIT_MARGIN_DEG, made left/right symmetric by taking
# the tighter side (every leg joint mirrors by negation), so mirrored behaviour the
# policy learns is reachable on both legs. A direction free for 180 deg, or first
# colliding beyond FREE_LIMIT_DEG, is capped at FREE_LIMIT_DEG from HOME (FREE_LIMIT_HEAD_DEG for the 300-deg SCS0009 head
# servos). The neck and head joints are swept the same way (head_limits_sweep.json).
JOINT_LIMIT_SOURCE = HERE / "joint_limits_sweep.json"
HEAD_LIMIT_SOURCE = HERE / "head_limits_sweep.json"                    # stand-in head
HEAD_LIMIT_SOURCE_DESIGNER = HERE / "head_limits_sweep_designer.json"  # designer head

# IMU: the CAD (Dec 9 export) has its holder, "IMU Holder", a printed trunk part:
# an 18.0 x 25.5 x 2.0 mm plate (trunk z 33.2..35.2) with four 1.7 mm corner holes
# 3.1 mm in from the edges (screw holes for the board), and two hollow 5 mm
# standoffs under it (z 30.2..33.2, counterbored from the top) that land on the tops
# of the two trunk hip-yaw servo cases. Nothing in the CAD is above the plate for
# >15 mm, and the underside is taken by the standoffs, so the board lies flat ON TOP
# of the plate. The board is a GY-521 (MPU-6050, ~21 x 16 mm, fits the 25.5 x 18
# plate); it is not in the CAD, so `imu_site` assumes: chip at the plate's centre
# in x/y (the GY-521 has it roughly central, +-3 mm from board photos), on the
# board's top face, board IMU_BOARD_MM thick, sensing point IMU_CHIP_HALF_MM above.
# Site axes = trunk axes (the plate is flat and square to the trunk); the chip's
# in-plane rotation on the board is the runtime's to map (docs/robot_settings.md).
IMU_BOARD_MM = 1.6        # GY-521 PCB
IMU_CHIP_HALF_MM = 0.45   # MPU-6050 QFN, 4 x 4 x 0.9 mm (datasheet)
LIMIT_MARGIN_DEG = 3.0
# Leg joint stops MEASURED on the robot (2026-12-20, motors off, moved by hand):
# where one exists it replaces the CAD sweep's, minus MEASURED_GUARD_DEG, before the
# left/right symmetrisation below.
#   hip_pitch  not used: no stop within reach (the numbers are how far it was turned).
#   knee       measured, but only on the sides in MEASURED_KNEE_SIDES (sides whose
#              knee zero is confirmed on the robot); the other side takes the
#              mirror of a confirmed one. The CAD sweep is not used for the knee:
#              the real knee goes 48 deg further back than the CAD allows (right
#              -140.7 vs -92.5) and stops 47 deg earlier forward (+64.7 vs +111.5).
#              The model's knee pivot sits on the knee servo's shaft bore (Hough fit,
#              0.0 mm), its axis sign and zero match the robot (straight leg reads
#              -31 on both), yet at -140.7 the CAD ankle servo (Knee to Foot M) is
#              11.5 mm deep in the thigh shell and 10.5 mm deep in the knee servo.
#              So the knee region as built differs from this CAD.
MEASURED_LIMIT_SOURCE = HERE / "joint_limits_measured.json"
MEASURED_GUARD_DEG = 2.0
MEASURED_SKIP = ("hip_pitch",)
MEASURED_KNEE_SIDES = ("right",)   # add "left" once its knee zero is confirmed
# Joints whose two sides keep their OWN measured stops (minus the guard) instead of the
# left/right intersection: the robot's stops are not mirror images (hip roll L -25.3..22.9,
# R -29.9..19.2; ankle L -61.7..66.0, R -64.8..64.1), and intersecting cost 2-9 deg of
# real room (2026-12-21). The velocity task has no mirror augmentation, so nothing needs
# them symmetric.
MEASURED_PER_SIDE = ("hip_roll", "ankle")
FREE_LIMIT_DEG = 150.0
FREE_LIMIT_HEAD_DEG = 145.0
NECK_BODY = "neck"
VARIANTS = ["robot_walk.xml", "robot_walk_backlash.xml",
            "robot_groundcontact.xml", "robot_groundcontact_backlash.xml",
            "robot_allcollisions.xml", "robot_allcollisions_backlash.xml"]
NOBATT_SUFFIX = "_nobatt"          # robot_walk.xml -> robot_walk_nobatt.xml (--no-battery)
BATTERY_HOLDER = "BatteryHolder"
HOLDER_COLLISION = "batteryholder_collision"

MATERIALS = {   # printed parts black (the user's filament); servos a shade lighter
    "cad_printed": "0.05 0.05 0.05 1",
    "cad_servo": "0.22 0.22 0.24 1",
    "cad_foot": "0.05 0.05 0.05 1",
    "cad_battery": "0.30 0.30 0.55 1",
    "cad_head": "0.05 0.05 0.05 1",
    "cad_elec": "0.10 0.40 0.20 1",
}


# ---------------------------------------------------------------------------
# STL I/O

def key(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().casefold()


def read_tris(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        f.read(80)
        n = struct.unpack("<I", f.read(4))[0]
        data = f.read(n * 50)
    a = np.frombuffer(bytearray(data), dtype=np.uint8).reshape(n, 50)[:, 12:48]
    return a.copy().view("<f4").reshape(n, 3, 3).astype(np.float64)


def write_stl(path: Path, T: np.ndarray):
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(ln > 0, n / np.maximum(ln, 1e-30), 0.0)
    rec = np.zeros(len(T), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, T
    with open(path, "wb") as f:
        f.write(b"cad/build_mjcf.py".ljust(80, b" "))
        f.write(struct.pack("<I", len(T)))
        f.write(rec.tobytes())


def flat_sole_tris(Tb: np.ndarray, up: np.ndarray, cut_mm: float = FOOT_SOLE_CUT_MM) -> np.ndarray:
    """Convex hull of a foot (body-frame mm triangles) cut by the plane normal
    to `up` (body-frame unit vector, world-up when the foot is flat) at
    `cut_mm` above its lowest point: a flat sole. Returns hull triangles (mm)."""
    from scipy.spatial import ConvexHull

    V = Tb.reshape(-1, 3)
    H = ConvexHull(V)
    P = V[H.vertices]
    h = V @ up
    hc = h.min() + cut_mm
    keep = [P[(P @ up) >= hc]]
    for simplex in H.simplices:                       # hull edges crossing the plane
        for a, b in ((0, 1), (1, 2), (2, 0)):
            pa, pb = V[simplex[a]], V[simplex[b]]
            ha, hb = pa @ up, pb @ up
            if (ha - hc) * (hb - hc) < 0:
                keep.append((pa + (hc - ha) / (hb - ha) * (pb - pa))[None])
    Q = np.unique(np.round(np.concatenate(keep), 6), axis=0)
    C = ConvexHull(Q)
    T = Q[C.simplices]
    c = Q.mean(0)                                     # outward winding
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    flip = np.einsum("ij,ij->i", n, T[:, 0] - c) < 0
    T[flip] = T[flip][:, [0, 2, 1]]
    return T


def cluster(T: np.ndarray, grid: float) -> np.ndarray:
    """Vertex-clustering decimation for VISUAL meshes only (mass props and
    hulls use the full mesh). Snaps vertices to a grid and drops collapsed
    triangles; error <= grid/2 * sqrt(3)."""
    V = T.reshape(-1, 3)
    q = np.round(V / grid).astype(np.int64)
    uq, inv = np.unique(q, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    # representative position = mean of the cluster
    rep = np.zeros((len(uq), 3)); cnt = np.zeros(len(uq))
    np.add.at(rep, inv, V); np.add.at(cnt, inv, 1)
    rep /= cnt[:, None]
    F = inv.reshape(-1, 3)
    ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    F = F[ok]
    Fs = np.sort(F, axis=1)
    _, first = np.unique(Fs, axis=0, return_index=True)
    F = F[np.sort(first)]
    return rep[F]


# ---------------------------------------------------------------------------
# Mass properties. All functions return RAW moments about the frame origin:
# (m, first moment (3,), second moment  integral of x x^T (3,3)).

_CC = np.array([[2., 1., 1.], [1., 2., 1.], [1., 1., 2.]]) / 120.0


def solid_moments(T):
    A, B, C = T[:, 0], T[:, 1], T[:, 2]
    det = np.einsum("ij,ij->i", A, np.cross(B, C))
    m0 = det.sum() / 6.0
    m1 = np.einsum("i,ij->j", det, A + B + C) / 24.0
    M = np.stack([A, B, C], axis=2)                    # (n,3,3) columns
    m2 = np.einsum("i,ijk,kl,iml->jm", det, M, _CC, M)
    return m0, m1, m2


def surface_moments(T):
    A, B, C = T[:, 0], T[:, 1], T[:, 2]
    a = 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1)
    g = (A + B + C) / 3.0
    m0 = a.sum()
    m1 = (a[:, None] * g).sum(0)
    S = (np.einsum("ij,ik->ijk", A, A) + np.einsum("ij,ik->ijk", B, B)
         + np.einsum("ij,ik->ijk", C, C) + 9 * np.einsum("ij,ik->ijk", g, g))
    m2 = np.einsum("i,ijk->jk", a / 12.0, S)
    return m0, m1, m2


def printed_props(T, name):
    """Raw moments (grams, mm) of an FDM part from its own shape.

    Model: a dense wall of thickness WALL_MM under every surface, sparse
    infill (fraction INFILL) in the remaining core. The wall's volume is
    surface area x thickness, capped at the part's volume (thin features are
    all wall). The core is solid minus wall, so
        moments = rho * [ INFILL * solid + (1 - INFILL) * wall ].
    Checked against an exact voxel erosion on the watertight parts
    (`--check-shell`).
    """
    s0, s1, s2 = solid_moments(T)
    a0, a1, a2 = surface_moments(T)
    if s0 < 0:                      # inside-out mesh
        s0, s1, s2 = -s0, -s1, -s2
    w = WALL_MM * min(1.0, s0 / (a0 * WALL_MM))
    w0, w1, w2 = a0 * w, a1 * w, a2 * w
    m0 = PLA_DENSITY * (INFILL * s0 + (1 - INFILL) * w0)
    m1 = PLA_DENSITY * (INFILL * s1 + (1 - INFILL) * w1)
    m2 = PLA_DENSITY * (INFILL * s2 + (1 - INFILL) * w2)
    if name in MEASURED_G:
        k = MEASURED_G[name] / m0
        m0, m1, m2 = m0 * k, m1 * k, m2 * k
    return m0, m1, m2


def consistent_winding(T):
    """Some exported parts have patches of flipped triangles (both
    Shell_Motor_Cover parts: signed volume -2.00 cc, true 1.08 cc), which
    corrupts the signed-volume integral. Re-orient them outward first."""
    import trimesh
    m = trimesh.Trimesh(vertices=T.reshape(-1, 3), faces=np.arange(len(T) * 3).reshape(-1, 3))
    m.merge_vertices()
    if m.is_winding_consistent and solid_moments(T)[0] > 0:
        return T
    trimesh.repair.fix_normals(m, multibody=True)
    return np.asarray(m.triangles)


def solid_props_at_mass(T, grams):
    s0, s1, s2 = solid_moments(T)
    k = grams / s0
    return grams, s1 * k, s2 * k


def to_com_inertia(m0, m1, m2):
    com = m1 / m0
    cov = m2 - m0 * np.outer(com, com)
    J = np.trace(cov) * np.eye(3) - cov
    return m0, com, J


# ---------------------------------------------------------------------------

def load_parts(asm: Path, batt: Path | None):
    on_disk = {key(f.stem): f for d in (asm, batt) if d is not None for f in d.glob("*.stl")}
    head = {key(f.stem): f for f in HEAD_DIR.glob("*.stl")}

    def get(name):
        if name in BODY_ELEC:
            return body_elec_box(name, get)
        p = on_disk.get(key(name))
        if p is not None:
            return to_trunk(read_tris(p).reshape(-1, 3)).reshape(-1, 3, 3)
        if _HEAD is not None:             # designer head: assembly frame
            if name in head_design()["parts"]:
                return _HEAD.tris(name)
            raise SystemExit(f"missing STL for part {name!r}")
        p = head.get(key(name))           # stand-in head parts: already trunk frame
        if p is None:
            raise SystemExit(f"missing STL for part {name!r}")
        return read_tris(p)
    return get, on_disk


def box_tris(lo, size):
    import trimesh
    lo, size = np.asarray(lo, float), np.asarray(size, float)
    b = trimesh.creation.box(extents=size)
    b.apply_translation(lo + size / 2)
    return np.asarray(b.triangles)


def body_elec_box(name, get):
    """Trunk-frame triangles (mm) of a BODY_ELEC lump. The GY-521 lies flat on
    the IMU Holder's plate, centred on it (as `imu_site` assumes)."""
    g, lo, size, _ = BODY_ELEC[name]
    if lo is None:
        V = get(IMU_HOLDER).reshape(-1, 3)
        c = (V.min(0) + V.max(0)) / 2
        lo = (c[0] - size[0] / 2, c[1] - size[1] / 2, V[:, 2].max())
    return box_tris(lo, size)


def head_design():
    global _HEAD_INFO
    if _HEAD is not None:
        if _HEAD_INFO is None:
            _HEAD_INFO = _HEAD.describe()
        return _HEAD_INFO
    return json.loads((HEAD_DIR / "head_design.json").read_text())


def mass_tris(name):
    """Closed trunk-frame triangles to take a part's mass properties from, when
    its drawn mesh is open (designer head: motors -> vendor solid at the fitted
    pose; boards/pivot stub -> convex hull). None: use the drawn mesh."""
    return None if _HEAD is None else _HEAD.mass_tris(name) if name in head_design()["parts"] else None


def kinematics(on_disk):
    found = {}
    for stem, joint in ek.JOINT_OF.items():
        V = ek.verts(on_disk[key(stem)])
        ax = ek.shaft_axis(V)
        pos, _, _ = ek.horn_centre(V, ax)
        found[joint] = (ax, list(pos))
    # mirror-correct the right side onto the left (see extract_kinematics)
    for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"):
        kl, pl = found["left_" + j]
        kr, pr = found["right_" + j]
        assert kl == kr
        found["right_" + j] = (kr, [-pl[0], pr[1], pr[2]])
    out = {}
    for j, (ax, p) in found.items():
        d = R_A2T @ np.eye(3)[ax]
        out[j] = (to_trunk(p), d)
    return out


def line_closest(p1, d1, p2, d2):
    """Point on line 1 closest to line 2."""
    w = p1 - p2
    a, b, c = d1 @ d1, d1 @ d2, d2 @ d2
    dd, e = d1 @ w, d2 @ w
    den = a * c - b * b
    if abs(den) < 1e-9:
        return p1.copy()
    s = (b * e - c * dd) / den
    return p1 + s * d1


def anchors(kin, old_neck_y_mm):
    """Body-frame origins (trunk frame, mm). Any point on the axis line is
    kinematically equivalent; these are chosen to be readable: hip_yaw at its
    horn, hip_roll where it meets the yaw axis, the pitch joints at their
    horns. neck keeps the old along-axis coordinate so the placeholder head
    stays centred."""
    A = {}
    for side in ("left", "right"):
        py, dy = kin[f"{side}_hip_yaw"]
        pr, dr = kin[f"{side}_hip_roll"]
        A[f"{side}_hip_yaw"] = py
        A[f"{side}_hip_roll"] = line_closest(pr, dr, py, dy)
        for j in ("hip_pitch", "knee", "ankle"):
            A[f"{side}_{j}"] = kin[f"{side}_{j}"][0]
    pn, dn = kin["neck_pitch"]
    q = pn.copy()
    q[1] = old_neck_y_mm
    A["neck_pitch"] = q
    return A


def body_rotations(xml: Path):
    """World rotation of every body at qpos=0 (trunk at identity), from the
    body quats in the file. Body positions do not affect these."""
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    t = m.body("trunk_base").id
    R0 = d.xmat[t].reshape(3, 3)
    R = {m.body(i).name: R0.T @ d.xmat[i].reshape(3, 3) for i in range(1, m.nbody)}
    neck_y = (R0.T @ (d.xpos[m.body(NECK_BODY).id] - d.xpos[t]))[1] * 1000
    return R, neck_y


def quat_of(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).flatten())
    return q


def fmt(v, p=7):
    return " ".join(f"{x:.{p}g}" if abs(x) > 1e-12 else "0" for x in np.asarray(v).ravel())


# ---------------------------------------------------------------------------

def build(asm: Path, batt: Path | None, robot_dir: Path, vis_grid: float, no_battery: bool = False):
    get, on_disk = load_parts(asm, batt)
    kin = kinematics(on_disk)
    Rb, old_neck_y = body_rotations(robot_dir / "robot_walk.xml")
    A = anchors(kin, old_neck_y)

    # parent of every rebuilt body, and the joint whose axis its origin is on
    bodies = {"trunk_base": dict(parent=None, joint=None, anchor=np.zeros(3), parts=[])}
    battery = [] if no_battery else [(TRUNK["battery"], "battery")]
    tparts = [(n, "printed") for n in TRUNK["printed"]] + \
             [(n, "servo") for n in TRUNK["servos"]] + battery + \
             [(n, "body_elec") for n in trunk_elec()]
    bodies["trunk_base"]["parts"] = tparts
    for side, S in (("left", "Left"), ("right", "Right")):
        parent = "trunk_base"
        for lname, rname, j, printed, servos in LEG:
            b = lname if side == "left" else rname
            parts = [(p % S, "foot" if p.startswith("Foot") else "printed") for p in printed] + \
                    [(s % S, "servo") for s in servos]
            bodies[b] = dict(parent=parent, joint=f"{side}_{j}", anchor=A[f"{side}_{j}"], parts=parts)
            parent = b
    H = head_design()
    hparts = {}
    for name, v in H["parts"].items():
        hparts.setdefault(v["body"], []).append((name, v["kind"]))
    bodies[NECK_BODY] = dict(parent="trunk_base", joint="neck_pitch", anchor=A["neck_pitch"],
                             parts=[(NECK_SERVO, "servo")] + hparts.get(NECK_BODY, []))
    for j, (b, parent) in HEAD_BODIES.items():
        bodies[b] = dict(parent=parent, joint=j, anchor=np.array(H["anchors"][j], float), parts=hparts[b])

    # -- check every body's joint axis against the CAD axis -----------------
    report = {"axis_check_deg": {}, "bodies": {}, "assumptions": {
        "PLA_DENSITY_g_per_mm3": PLA_DENSITY, "WALL_MM": WALL_MM, "INFILL": INFILL,
        "ST3215_G": ST3215_G, "BATTERY_G": BATTERY_G, "MEASURED_G": MEASURED_G,
        "SCS0009_G": SCS0009_G, "LUMP_G (head, estimates)": LUMP_G, "head_params": H["params"],
        "BODY_ELEC (trunk, estimates; placement assumed)": {k: BODY_ELEC[k][0] for k in trunk_elec()},
        "head_source": "standin" if _HEAD is None else "designer",
        "head_servos": H.get("servos")}}
    for b, info in bodies.items():
        if info["joint"] is None:
            continue
        z = Rb[b][:, 2]
        d = kin[info["joint"]][1] if info["joint"] in kin else np.array(H.get("axes", HEAD_AXIS)[info["joint"]])
        ang = np.degrees(np.arccos(min(1.0, abs(z @ d))))
        report["axis_check_deg"][b] = round(float(ang), 6)
        if ang > 0.01:
            raise SystemExit(f"{b}: body z axis is {ang:.3f} deg off the CAD {info['joint']} axis")

    # -- per-body meshes and mass properties --------------------------------
    mesh_dir = robot_dir / "assets" / MESH_SUBDIR
    if not no_battery:            # no-battery mode shares the battery build's meshes
        mesh_dir.mkdir(parents=True, exist_ok=True)
        for old in mesh_dir.glob("*.stl"):
            old.unlink()
    geoms = {}
    raw = {}                       # body -> [(name, kind, m0, m1, m2)] before MASS_CALIBRATION
    for b, info in bodies.items():
        if not info["parts"]:
            continue
        R = Rb.get(b, np.eye(3)) if b != "trunk_base" else np.eye(3)
        o = info["anchor"]
        glist, raw[b] = [], []
        for name, kind in info["parts"]:
            Tt = get(name)                                   # trunk frame, mm
            Tb = (Tt.reshape(-1, 3) - o) @ R                 # body frame, mm
            Tb = Tb.reshape(-1, 3, 3)
            Tm = mass_tris(name)                             # closed proxy of an open mesh
            Tm = Tb if Tm is None else ((Tm.reshape(-1, 3) - o) @ R).reshape(-1, 3, 3)
            if kind in ("printed", "foot"):
                m0, m1, m2 = printed_props(consistent_winding(Tm), name)
            elif kind == "servo":
                m0, m1, m2 = solid_props_at_mass(Tb, ST3215_G)
            elif kind == "scs0009":
                m0, m1, m2 = solid_props_at_mass(Tm, SCS0009_G)
            elif kind in LUMP_G:
                m0, m1, m2 = solid_props_at_mass(Tm, LUMP_G[kind])
            elif kind == "body_elec":
                m0, m1, m2 = solid_props_at_mass(Tb, BODY_ELEC[name][0])
            else:
                m0, m1, m2 = solid_props_at_mass(Tb, BATTERY_G)
            raw[b].append((name, kind, m0, m1, m2))
            slug = "cad_" + re.sub(r"[^a-z0-9]+", "_", key(name)).strip("_")
            if no_battery:
                if not (mesh_dir / f"{slug}.stl").exists():
                    raise SystemExit(f"--no-battery: mesh {slug}.stl missing; run the battery build first")
            else:
                write_stl(mesh_dir / f"{slug}.stl", cluster(Tb / 1000.0, vis_grid / 1000.0))
                if kind == "foot":       # flat collision sole (FOOT_SOLE_CUT_MM)
                    write_stl(mesh_dir / f"{slug}_sole.stl", flat_sole_tris(Tb, R[2, :]) / 1000.0)
            # full-resolution hull source for collision (vertices only matter)
            glist.append(dict(slug=slug, kind=kind, name=name, tb=Tb))
        geoms[b] = glist

    factors = mass_calibration(raw)
    report["mass_calibration"] = factors
    for b, parts in raw.items():
        info = bodies[b]
        M0, M1, M2 = 0.0, np.zeros(3), np.zeros((3, 3))
        partmass = {}
        for name, kind, m0, m1, m2 in parts:
            k = factors["factor"][cal_group(b, kind, name)]  # same k on m0, m1, m2: CoM kept
            m0, m1, m2 = m0 * k, m1 * k, m2 * k
            partmass[name] = round(float(m0), 2)
            M0 += m0; M1 = M1 + m1; M2 = M2 + m2
        m, com, J = to_com_inertia(M0, M1, M2)
        ev = np.linalg.eigvalsh(J)
        if ev.min() <= 0 or ev.max() > ev.sum() - ev.max() + 1e-9:
            raise SystemExit(f"{b}: inertia not physical: {ev}")
        info.update(mass=m / 1000.0, com=com / 1000.0, J=J * 1e-9)
        report["bodies"][b] = dict(mass_g=round(m, 2), com_mm=np.round(com, 2).tolist(),
                                   parts_g=partmass)

    # foot sites: under the ankle axis, at the lowest point of the sole,
    # centred across the sole; frame = trunk-aligned at joint zero
    sites = {}
    for side in ("left", "right"):
        b = FOOT_BODY[side]
        Tb = np.concatenate([g["tb"] for g in geoms[b] if g["kind"] == "foot"]).reshape(-1, 3)
        Tt = Tb @ Rb[b].T + bodies[b]["anchor"]                  # trunk frame mm
        p = np.array([bodies[b]["anchor"][0], 0.5 * (Tt[:, 1].min() + Tt[:, 1].max()), Tt[:, 2].min()])
        sites[side] = ((p - bodies[b]["anchor"]) @ Rb[b] / 1000.0, quat_of(Rb[b].T))
        report.setdefault("foot_site_mm_trunk", {})[side] = np.round(p, 2).tolist()
    for n in HEAD_SITES:
        p = np.array(H["sites"][n], float)
        sites[n] = ((p - bodies["jaw_soft"]["anchor"]) @ Rb["jaw_soft"] / 1000.0, None)
    # head camera: a MuJoCo camera looks along its -z with +y up. At joint zero it
    # must look out of the face (trunk +x) with image-up = trunk +z, so its frame
    # in the trunk is x=-y, y=+z, z=-x. (The onshape-era quat "0 0 -1 0" looked
    # backwards with image-up sideways.)
    R_cam_trunk = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    sites["head_camera"] = (sites["head_camera"][0], quat_of(Rb["jaw_soft"].T @ R_cam_trunk))

    # body positions in the parent frame
    for b, info in bodies.items():
        if info["parent"] is None:
            continue
        Rp = np.eye(3) if info["parent"] == "trunk_base" else Rb[info["parent"]]
        info["pos"] = (info["anchor"] - bodies[info["parent"]]["anchor"]) @ Rp / 1000.0
        report.setdefault("joint_anchor_mm_trunk", {})[info["joint"]] = np.round(info["anchor"], 3).tolist()

    sites["imu"] = (imu_site(get), None)
    report["imu_site_mm_trunk"] = np.round(sites["imu"][0] * 1000, 2).tolist()

    total = sum(i["mass"] for i in bodies.values() if "mass" in i)
    report["legs_trunk_total_g"] = round(total * 1000, 1)
    return bodies, geoms, sites, report


def imu_site(get):
    """IMU sensing point (trunk frame, m) from the IMU Holder's shape: centre of
    the board plate's footprint, board on the plate's top face (see IMU_BOARD_MM)."""
    V = get(IMU_HOLDER).reshape(-1, 3)
    lo, hi = V.min(0), V.max(0)
    return np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2,
                     hi[2] + IMU_BOARD_MM + IMU_CHIP_HALF_MM]) / 1000.0


# ---------------------------------------------------------------------------
# XML rewriting

def parse(path: Path):
    # MuJoCo's parser accepts "--" inside comments; strict XML does not.
    txt = re.sub(r"<!--(.*?)-->", lambda m: "<!--" + m.group(1).replace("--", "-") + "-->",
                 path.read_text(), flags=re.S)
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    parser.feed(txt)
    return ET.ElementTree(parser.close())


def strip_body(el):
    """Remove geoms, part comments and the battery body; keep joints, sites,
    inertial, and child bodies."""
    for ch in list(el):
        if ch.tag == "geom":
            el.remove(ch)
        elif ch.tag is ET.Comment and (ch.text or "").strip().startswith(("Part ", "CAD ")):
            el.remove(ch)
        elif ch.tag == "body" and ch.get("name") == "battery":
            el.remove(ch)
        elif ch.tag is ET.Comment and "battery" in (ch.text or "").lower():
            el.remove(ch)


def rewrite(path: Path, bodies, geoms, sites, ranges, out: Path | None = None, no_battery: bool = False):
    """Rewrite `path` (the template) into `out` (default: in place)."""
    tree = parse(path)
    root = tree.getroot()
    mode = "walk" if path.name.startswith("robot_walk") else "full"

    # drop the battery excludes (the box was a stand-in for the real collision)
    for c in root.findall("contact"):
        for ex in list(c):
            if ex.tag == "exclude" and "battery" in (ex.get("body1", ""), ex.get("body2", "")):
                c.remove(ex)
            elif ex.tag is ET.Comment and "battery" in (ex.text or "").lower():
                c.remove(ex)
        if not [e for e in c if e.tag != ET.Comment]:
            root.remove(c)

    for jel in root.iter("joint"):
        if jel.get("name") in ranges:
            jel.set("range", fmt(ranges[jel.get("name")], 6))
    allb = {b.get("name"): b for b in root.iter("body")}
    servo_count: dict[str, int] = {}
    for bname, info in bodies.items():
        el = allb[bname]
        strip_body(el)
        if "pos" in info:
            el.set("pos", fmt(info["pos"], 9))
        iner = el.find("inertial")
        idx = list(el).index(iner)
        el.remove(iner)
        J = info["J"]
        new = ET.Element("inertial", {
            "pos": fmt(info["com"], 7), "mass": f"{info['mass']:.6g}",
            "fullinertia": fmt([J[0, 0], J[1, 1], J[2, 2], J[0, 1], J[0, 2], J[1, 2]], 7)})
        el.insert(idx, new)
        # insert geoms right after the inertial
        k = idx + 1
        el.insert(k, ET.Comment(" CAD parts (cad/build_mjcf.py) ")); k += 1
        for g in geoms.get(bname, []):
            head = bname in HEAD_BODY_NAMES
            mat = {"printed": "cad_head" if head else "cad_printed", "servo": "cad_servo",
                   "scs0009": "cad_servo", "horn": "cad_servo", "foot": "cad_foot",
                   "battery": "cad_battery"}.get(g["kind"], "cad_elec")
            if g["kind"] == "battery":
                # the pack is an exact box (mesh volume = 100.0 % of its bbox)
                V = g["tb"].reshape(-1, 3) / 1000.0
                lo, hi = V.min(0), V.max(0)
                el.insert(k, ET.Element("geom", {"type": "mesh", "class": "visual",
                                                 "mesh": g["slug"], "material": mat})); k += 1
                attrs = {"name": "battery_collision", "type": "box", "class": "collision",
                         "pos": fmt((lo + hi) / 2, 7), "size": fmt((hi - lo) / 2, 7),
                         "rgba": "0.3 0.3 0.55 0.4"}
                if mode == "walk":
                    attrs.update(contype="3", conaffinity="3")
                el.insert(k, ET.Element("geom", attrs)); k += 1
                continue
            el.insert(k, ET.Element("geom", {"type": "mesh", "class": "visual",
                                             "mesh": g["slug"], "material": mat})); k += 1
            if g["kind"] in LUMP_G or g["kind"] == "body_elec":   # bought parts: mass only
                continue
            attrs = {"type": "mesh", "mesh": g["slug"] + "_hull", "rgba": "0.9 0.2 0.2 0.3"}
            if g["kind"] == "foot":
                side = "left" if bname == "ankle_left" else "right"
                attrs.update(name=f"{side}_foot_collision", **{"class": "collision"})
                if mode == "walk":     # ground AND the other leg
                    attrs.update(contype="3", conaffinity="3")
            elif mode == "walk":
                attrs["class"] = "self_collision_only"
            else:
                attrs["class"] = "collision"
                if g["kind"] in ("servo", "scs0009"):
                    # servo housings: the fall tasks' impact sensor watches these
                    n = servo_count.get(bname, 0); servo_count[bname] = n + 1
                    attrs["name"] = f"{bname}_{n}_servo_collision"
                else:
                    # Every hull gets a *_collision name: the robot cfgs'
                    # CollisionCfg keeps only geoms matching ".*_collision" and
                    # switches the rest off, so an unnamed hull (trunk shells,
                    # hips, leg shells, knees, head shells, horns) never touched
                    # the floor. The walk model is untouched (feet only).
                    attrs["name"] = f"{g['slug'].removeprefix('cad_')}_collision"
            el.insert(k, ET.Element("geom", attrs)); k += 1
            if no_battery and mode == "walk" and g["name"] == BATTERY_HOLDER:
                # battery_collision's stand-in: the holder's bounding box (see the
                # module docstring). In the full models the hull above has the name.
                V = g["tb"].reshape(-1, 3) / 1000.0
                lo, hi = V.min(0), V.max(0)
                el.insert(k, ET.Element("geom", {
                    "name": HOLDER_COLLISION, "type": "box", "class": "collision",
                    "pos": fmt((lo + hi) / 2, 7), "size": fmt((hi - lo) / 2, 7),
                    "rgba": "0.3 0.3 0.55 0.4", "contype": "3", "conaffinity": "3"})); k += 1
        if bname in FOOT_BODY.values():
            side = "left" if bname == "ankle_left" else "right"
            for s in el.findall("site"):
                if s.get("name") == f"{side}_foot":
                    s.set("pos", fmt(sites[side][0], 7))
                    s.set("quat", fmt(sites[side][1], 7))

    for s in root.iter("site"):
        if s.get("name") == "imu":
            s.set("pos", fmt(sites["imu"][0], 6)); s.set("quat", "1 0 0 0")
    head_el = allb["jaw_soft"]
    for ch in head_el:
        if ch.tag in ("site", "camera") and ch.get("name") in HEAD_SITES:
            ch.set("pos", fmt(sites[ch.get("name")][0], 7))
            if ch.tag == "camera":
                ch.set("quat", fmt(sites[ch.get("name")][1], 6))

    # contact excludes between head bodies whose convex hulls overlap by
    # design (the shell's hull spans the floor opening the pod and neck arm sit
    # in). Real contact there is ruled out by the swept joint limits.
    for c in root.findall("contact"):
        for ex in list(c):
            if ex.tag == "exclude" and {ex.get("body1"), ex.get("body2")} in HEAD_EXCLUDES_SETS:
                c.remove(ex)
            elif ex.tag is ET.Comment and "build_mjcf: head excludes" in (ex.text or ""):
                c.remove(ex)
        if not [e for e in c if e.tag != ET.Comment]:
            root.remove(c)
    con = ET.Element("contact")
    con.append(ET.Comment(" build_mjcf: head excludes (hulls overlap by design; limits are swept) "))
    for b1, b2 in HEAD_EXCLUDES:
        con.append(ET.Element("exclude", {"body1": b1, "body2": b2}))
    actuator = root.find("actuator")
    root.insert(list(root).index(actuator) if actuator is not None else len(root), con)

    # assets: add CAD meshes + materials, drop meshes no geom uses any more
    asset = root.find("asset")
    for ch in list(asset):
        if ch.tag == "mesh" and ch.get("name", ch.get("file", "")).startswith(("cad_", MESH_SUBDIR + "/")):
            asset.remove(ch)
        if ch.tag == "material" and ch.get("name", "").startswith("cad_"):
            asset.remove(ch)
    for bname, gl in geoms.items():
        for g in gl:
            f = f"{MESH_SUBDIR}/{g['slug']}.stl"
            asset.append(ET.Element("mesh", {"name": g["slug"], "file": f}))
            if g["kind"] == "foot":       # flat sole, all its hull vertices (FOOT_SOLE_CUT_MM)
                asset.append(ET.Element("mesh", {"name": g["slug"] + "_hull",
                                                 "file": f"{MESH_SUBDIR}/{g['slug']}_sole.stl"}))
            elif g["kind"] != "battery":
                asset.append(ET.Element("mesh", {"name": g["slug"] + "_hull", "file": f,
                                                 "maxhullvert": "64"}))
    for n, rgba in MATERIALS.items():
        asset.append(ET.Element("material", {"name": n, "rgba": rgba}))
    used_mesh = {g.get("mesh") for g in root.iter("geom") if g.get("mesh")}
    used_mat = {g.get("material") for g in root.iter("geom") if g.get("material")}
    for ch in list(asset):
        nm = ch.get("name") or Path(ch.get("file", "")).stem
        if ch.tag == "mesh" and nm not in used_mesh:
            asset.remove(ch)
        if ch.tag == "material" and ch.get("name") not in used_mat:
            asset.remove(ch)

    ET.indent(tree, space="  ")
    body = ET.tostring(root, encoding="unicode")
    head = ('<?xml version="1.0" ?>\n'
            "<!-- Robot bodies generated by cad/build_mjcf.py from the user's CAD (legs, trunk,\n"
            "     neck servo) and the head design in cad/head/. Do not hand-edit those bodies;\n"
            "     rerun the script. -->\n")
    if no_battery:
        head += ("<!-- NO-BATTERY variant (--no-battery): no battery pack; the holder stays.\n"
                 "     Floor detector: batteryholder_collision. -->\n")
    (out or path).write_text(head + body + "\n")


def leg_joint_ranges(path: Path = JOINT_LIMIT_SOURCE) -> dict[str, tuple[float, float]]:
    """{joint: (lo, hi)} rad for the 10 leg joints, from the collision sweep."""
    sw = json.loads(path.read_text())
    mg, free = np.radians(LIMIT_MARGIN_DEG), np.radians(FREE_LIMIT_DEG)
    raw = {}
    for jn, r in sw.items():
        hi = r["plus"]["q"] - mg if r["plus"] else r["home"] + free
        lo = r["minus"]["q"] + mg if r["minus"] else r["home"] - free
        # a first contact further out than FREE_LIMIT_DEG gets the same cap as a free
        # direction (Dec 9 CAD: hip pitch is clear of the body for ~160-176 deg)
        raw[jn] = (max(lo, r["home"] - free), min(hi, r["home"] + free))
    if MEASURED_LIMIT_SOURCE.exists():
        meas = json.loads(MEASURED_LIMIT_SOURCE.read_text())["joint_limits_deg"]
        g = np.radians(MEASURED_GUARD_DEG)
        for jn, (mlo, mhi) in meas.items():
            side, j = jn.split("_", 1)
            if j in MEASURED_SKIP or (j == "knee" and side not in MEASURED_KNEE_SIDES):
                continue
            raw[jn] = (np.radians(mlo) + g, np.radians(mhi) - g)
        if MEASURED_KNEE_SIDES:     # an unconfirmed knee mirrors a confirmed one
            src = MEASURED_KNEE_SIDES[0]
            for side in ("left", "right"):
                if side not in MEASURED_KNEE_SIDES:
                    lo, hi = raw[f"{src}_knee"]
                    raw[f"{side}_knee"] = (-hi, -lo)
    out = {}
    for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"):
        (llo, lhi), (rlo, rhi) = raw[f"left_{j}"], raw[f"right_{j}"]
        if j in MEASURED_PER_SIDE and MEASURED_LIMIT_SOURCE.exists():
            out[f"left_{j}"], out[f"right_{j}"] = (llo, lhi), (rlo, rhi)
            continue
        lo, hi = max(llo, -rhi), min(lhi, -rlo)
        out[f"left_{j}"], out[f"right_{j}"] = (lo, hi), (-hi, -lo)
    return out


# Joints the policy mirrors (left/right symmetry) must have symmetric ranges.
SYMMETRIC_HEAD = ("head_yaw", "head_roll")


def head_joint_ranges(path: Path | None = None) -> dict[str, tuple[float, float]]:
    """{joint: (lo, hi)} rad for neck_pitch and the head joints, from the sweep
    of the selected head (stand-in or designer)."""
    if path is None:
        path = HEAD_LIMIT_SOURCE if _HEAD is None else HEAD_LIMIT_SOURCE_DESIGNER
    if not path.exists():
        if _HEAD is not None:
            raise SystemExit(f"{path.name} missing: run cad/sweep_joint_limits.py on the designer head")
        return {}
    sw = json.loads(path.read_text())
    mg = np.radians(LIMIT_MARGIN_DEG)
    out = {}
    for jn, r in sw.items():
        free = np.radians(FREE_LIMIT_DEG if jn == "neck_pitch" else FREE_LIMIT_HEAD_DEG)
        hi = r["plus"]["q"] - mg if r["plus"] else r["home"] + free
        lo = r["minus"]["q"] + mg if r["minus"] else r["home"] - free
        hi, lo = min(hi, free), max(lo, -free)          # servo travel about joint zero
        if jn in SYMMETRIC_HEAD:
            a = min(-lo, hi); lo, hi = -a, a
        out[jn] = (lo, hi)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("asm_dir", type=Path)
    ap.add_argument("battery_dir", type=Path, nargs="?", default=None,
                    help="dir with Battery.stl (not needed with --no-battery)")
    ap.add_argument("--robot-dir", type=Path, default=ROBOT_DIR)
    ap.add_argument("--vis-grid-mm", type=float, default=0.4,
                    help="vertex clustering for visual meshes (mass/collision use full meshes)")
    ap.add_argument("--report", type=Path, default=None,
                    help="default cad/out/build_mjcf_report{,_nobatt}.json")
    ap.add_argument("--no-battery", action="store_true",
                    help="write the *_nobatt.xml set from the battery XMLs (see the docstring)")
    ap.add_argument("--head", choices=("designer", "standin"), default="designer",
                    help="head source (see the docstring); designer needs --head-dir")
    ap.add_argument("--head-dir", type=Path, default=None,
                    help="the designer's head STL dir (assembly frame, mm)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    use_head(args.head, args.head_dir)
    if args.battery_dir is None and not args.no_battery:
        ap.error("battery_dir is required unless --no-battery")
    if args.report is None:
        sfx = NOBATT_SUFFIX if args.no_battery else ""
        args.report = HERE / "out" / f"build_mjcf_report{sfx}.json"

    bodies, geoms, sites, report = build(args.asm_dir, args.battery_dir, args.robot_dir, args.vis_grid_mm,
                                         no_battery=args.no_battery)
    report["no_battery"] = args.no_battery
    print(json.dumps(report, indent=1))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=1))
    if args.dry_run:
        return 0
    ranges = {**leg_joint_ranges(), **head_joint_ranges()}
    print("joint ranges (deg):", {k: tuple(round(float(np.degrees(x)), 1) for x in v)
                                      for k, v in ranges.items()})
    for v in VARIANTS:
        src = args.robot_dir / v
        dst = src.with_name(src.stem + NOBATT_SUFFIX + src.suffix) if args.no_battery else src
        rewrite(src, bodies, geoms, sites, ranges, out=dst, no_battery=args.no_battery)
        if args.no_battery:      # stage 2: the robot's measurements (sole, head mass, CoM)
            import measured_model
            print(json.dumps(measured_model.apply(dst)))
        m = mujoco.MjModel.from_xml_path(str(dst))
        print(f"{dst.name:40s} compiles: nbody {m.nbody} ngeom {m.ngeom} nmesh {m.nmesh} "
              f"mass {m.body_subtreemass[1]:.4f} kg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

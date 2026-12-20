"""Servo specifications for the Waveshare/Feetech Microduck build.

Single source of truth for the hardware swap away from Dynamixel XL330.

Build (15 servos):
  * 10 leg joints + neck_pitch  -> Waveshare ST3215-HS  (11x)
  * head_pitch, head_yaw, head_roll, jaw -> Feetech SCS0009 (4x)

The jaw is NOT an RL joint: the runtime drives it directly. It appears here only
so its mass lands on the ``jaw_soft`` body.

Every field is tagged with its provenance:
  DATASHEET - taken from the vendor spec table, trust it.
  DERIVED   - arithmetic on DATASHEET values, shown in the comment.
  ESTIMATE  - physically-reasoned guess. MUST be replaced by a BAM bench fit
              before any policy from this model is put on the real robot.

Sources:
  ST3215-HS  https://www.waveshare.com/st3215-hs-servo-motor.htm  (Waveshare SKU
             25127; spec table read via thepihut.com/products/serial-bus-servo-20kg-cm
             because waveshare.com and robu.in both block automated fetches)
  SCS0009    https://evelta.com/scs0009-6v-2-3kg-300deg-serial-bus-servo-motor/
  XL330      https://emanual.robotis.com/docs/en/dxl/x/xl330-m288/
"""

from __future__ import annotations

import math
from dataclasses import dataclass

KGCM_TO_NM = 9.80665 / 100.0  # 1 kg.cm = 0.0980665 N.m


@dataclass(frozen=True)
class ServoSpec:
    name: str

    # --- DATASHEET ---
    stall_torque_nm: float
    stall_torque_at_v: float
    no_load_rpm: float
    voltage_min: float
    voltage_max: float
    voltage_nominal: float  # the rail we actually run it on
    mass_kg: float
    stall_current_a: float
    no_load_current_a: float
    travel_deg: float
    encoder_steps: int
    protocol: str
    rated_torque_nm: float | None = None

    # DATASHEET where quoted, else DERIVED as stall_torque / stall_current.
    # Torque per amp AT THE OUTPUT SHAFT; used for the current budget.
    kt_nm_per_a: float = 0.0

    # --- ESTIMATE: reflected rotor inertia, kg.m^2 ---
    armature: float = 0.0
    armature_note: str = ""

    # --- DATASHEET or ESTIMATE: physical envelope, mm (L x W x H) ---
    dims_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def torque_at_nominal_nm(self) -> float:
        """DERIVED: stall torque scales ~linearly with supply voltage."""
        return self.stall_torque_nm * (self.voltage_nominal / self.stall_torque_at_v)

    @property
    def step_deg(self) -> float:
        """DERIVED: encoder resolution."""
        return self.travel_deg / self.encoder_steps

    @property
    def step_rad(self) -> float:
        """DERIVED: encoder resolution in radians.

        This is the quantization floor on what the real robot can observe about
        its own joints. Training with position-observation noise finer than
        half a step teaches the policy to rely on precision the hardware does
        not have.
        """
        return math.radians(self.step_deg)

    @property
    def max_speed_rad_s(self) -> float:
        """DERIVED: no-load speed in rad/s at the datasheet voltage."""
        return self.no_load_rpm * 2.0 * math.pi / 60.0

    @property
    def gear_ratio_estimate(self) -> float:
        """ESTIMATE: assumes ~12000 rpm no-load at the rotor."""
        return 12000.0 / self.no_load_rpm


# ST3215-HS: Waveshare's high-speed ST3215. 20kg.cm/106rpm, NOT the standard
# ST3215 (30kg.cm/45rpm) and NOT the ST3020 (25kg.cm/60rpm). The high-speed
# gearing is the reason this swap keeps the XL330's leg-swing bandwidth.
ST3215_HS = ServoSpec(
    name="st3215hs",
    stall_torque_nm=20.0 * KGCM_TO_NM,  # DATASHEET 20kg.cm@12V -> 1.961 N.m
    stall_torque_at_v=12.0,
    no_load_rpm=106.0,  # DATASHEET 0.094 s/60deg
    voltage_min=6.0,
    voltage_max=12.6,
    voltage_nominal=11.1,  # 3S LiPo nominal
    mass_kg=0.068,
    stall_current_a=2.4,
    no_load_current_a=0.24,
    travel_deg=360.0,
    encoder_steps=4096,  # 12-bit magnetic encoder, 0.088 deg/step
    protocol="feetech_sts",
    # DATASHEET: Waveshare quotes KT = 8.3 kg.cm/A.
    kt_nm_per_a=8.3 * KGCM_TO_NM,
    # ESTIMATE: no continuous rating is published. 20% of stall is the same
    # convention ROBOTIS uses for the XL330 (0.10 of 0.52 N.m), and it is the
    # number the thermal budget is judged against -- treat it as soft.
    rated_torque_nm=0.20 * 20.0 * KGCM_TO_NM,
    # ESTIMATE. BAM's measured value for the STANDARD sts3215 is armature=0.0284
    # (bam/params/feetech_sts3215_7_4V/m1.json). The HS variant spins 106/45 =
    # 2.36x faster for the same encoder, so its reduction is ~2.36x lower and
    # reflected inertia scales with ratio^2:  0.0284 / 2.36^2 = 0.0051.
    # CONFIRMED by the robot fit (2026-12-19, motors/st3215hs.json, scripts/
    # servo_kpcmp_fit.py): 0.0050, fitted free, against this 0.0051 estimate. The
    # simulation uses the json value; this one is the design reference.
    armature=0.0051,
    armature_note="scaled from BAM sts3215 fit by (106/45)^-2; robot fit 2026-12-19: 0.0050",
    dims_mm=(45.2, 24.7, 35.0),  # ESTIMATE, servodatabase; confirm from CAD
)

# SCS0009: tiny, cheap, 300deg only. Metal gears but NO bearing and a POM horn,
# so expect MORE backlash than the XL330 it replaces, not less.
SCS0009 = ServoSpec(
    name="scs0009",
    stall_torque_nm=2.3 * KGCM_TO_NM,  # DATASHEET 2.3kg.cm@6V -> 0.2256 N.m
    stall_torque_at_v=6.0,
    rated_torque_nm=0.7 * KGCM_TO_NM,  # DATASHEET 0.7kg.cm@6V -> 0.0686 N.m
    no_load_rpm=100.0,  # DATASHEET 0.1 s/60deg
    voltage_min=4.0,
    voltage_max=7.4,
    voltage_nominal=6.0,  # buck rail off the 3S pack
    mass_kg=0.0132,
    stall_current_a=1.0,
    no_load_current_a=0.15,
    travel_deg=300.0,  # HARD LIMIT -- head_yaw must be clipped to fit
    encoder_steps=1024,  # 0.293 deg/step
    protocol="feetech_scs",
    # DERIVED: 2.3 kg.cm stall at 1.0 A stall current.
    kt_nm_per_a=2.3 * KGCM_TO_NM / 1.0,
    # ESTIMATE. XL330 gives J_rotor = 0.0018/288^2 = 2.17e-8 kg.m^2 for a rotor
    # of this class. SCS0009's reduction is ~100:1, so 2.17e-8 * 100^2 = 2.2e-4.
    armature=0.00022,
    armature_note="J_rotor from XL330 back-calc x (100:1)^2; REFIT ON BENCH",
    dims_mm=(23.2, 12.1, 25.25),
)

# The servo being replaced, for reference and for scaling the old tuned values.
XL330_M288T = ServoSpec(
    name="xl330m288t",
    stall_torque_nm=0.52,  # DATASHEET @5V
    stall_torque_at_v=5.0,
    no_load_rpm=103.0,
    voltage_min=3.7,
    voltage_max=6.0,
    voltage_nominal=7.4,  # repo runs 2S: BAM vin_range=(6.5, 8.2)
    mass_kg=0.018,
    stall_current_a=1.47,
    no_load_current_a=0.1,
    travel_deg=360.0,
    encoder_steps=4096,
    protocol="dynamixel",
    armature=0.0018,  # the repo's tuned chosen_actuator value
    armature_note="repo joints_properties.xml chosen_actuator",
    dims_mm=(20.0, 34.0, 26.0),
)

# ---------------------------------------------------------------------------
# Retarget completeness gate
# ---------------------------------------------------------------------------
# The MJCF is retargeted (masses, limits, actuator classes) but the ACTUATOR
# DYNAMICS are only approximated (mjlab_microduck/motors), never bench-fitted
# on these parts. A policy trained in that state is not cleared for hardware.
#
# This flag is the machine-checked version of that sentence. `publish` refuses
# to upload while it is False, and tests/test_servo_limits.py enforces that the
# BAM config really does match the servo table once it is flipped to True.
# Flip it ONLY when every blocker below is cleared.
# ---------------------------------------------------------------------------
# Reward rescaling after the motor/CAD retarget
# ---------------------------------------------------------------------------
# The upstream policy was trained on a 737.2 g robot. This one is 1502.8 g with
# legs 1.3042x longer. Several mjlab penalties return RAW, unnormalised physical
# quantities, so the SAME physical motion scores differently on the new robot
# and the reward balance that upstream tuned would silently break.
#
# These factors are how much larger each quantity gets. Divide the upstream
# weight by the factor to hold the term's per-step contribution constant.
UPSTREAM_MASS_KG = 0.7372
MODEL_MASS_KG = 1.5028          # measured in the MJCF; keep in step with it
LEG_LENGTH_RATIO = 1.3042

_M = MODEL_MASS_KG / UPSTREAM_MASS_KG
ANGMOM_SCALE = (_M * LEG_LENGTH_RATIO**2) ** 2   # |L|^2, L ~ M*l^2   -> 12.02
TORQUE_SCALE = (_M * LEG_LENGTH_RATIO) ** 2      # tau^2, tau ~ M*l   -> 7.07

# NOT every penalty is rescaled, and the dividing line is the dead zone:
#   rescaled    -- terms that are non-zero during NORMAL operation (torque,
#                  torque rate, |L|^2). Left alone they tax the policy ~7x
#                  harder just to stand, and the optimum shifts to collapsing.
#   not rescaled -- impact penalties. They sit behind a force threshold and read
#                  EXACTLY zero while walking or standing, so there is no
#                  constant tax to rebalance. Their thresholds are properties of
#                  the printed shell and the servo housings, not of robot mass:
#                  20 N through a trunk shell is as damaging at 1.50 kg as at
#                  0.74 kg. The heavier robot genuinely hits harder, and the
#                  penalty growing is the correct signal.

RETARGET_COMPLETE = False

# Weigh the assembled robot and put the number here (kg). Until then the model's
# mass is an accounting exercise; once set, tests/test_servo_limits.py enforces
# that the simulated robot weighs what the real one does. A sim robot lighter
# than the real one produces a policy that is too weak on hardware -- and the
# mass budget is the easiest thing in this whole retarget to verify.
MEASURED_ROBOT_MASS_KG: float | None = None
MEASURED_MASS_TOLERANCE = 0.05  # 5%

RETARGET_BLOCKERS = (
    "ST3215-HS motor model is FITTED on the robot (2026-12-19: standing at P16 and "
    "P32, legs in the air at P16; motors/st3215hs.json, bench_params/st3215hs/). Not "
    "covered by that data: currents near the 1.5 A limit, the neck_pitch servo, "
    "temperature",
    "SCS0009 motor model is datasheet torque/speed with ESTIMATED friction and "
    "firmware gain; nothing published to check it against",
    "servo firmware P gain on the robot must match the model: ST3215 = 32, "
    "SCS0009 = 15",
    "command delay: training randomises 4-10 physics steps (20-50 ms, "
    "motors.DELAY_*_LAG) = servo dead time 17-25 ms (measured) + 11-20 ms of "
    "harness work per tick (measured); keep the harness tick that fast",
    "robot mass: the model is 1507 g, with the body and head electronics "
    "estimated (cad/build_mjcf.py BODY_ELEC, LUMP_G) and placed by assumption "
    "(trunk mass randomised x0.95-1.35); weigh the robot",
    "the head (cad/head) is a design, not yet printed: its mass (189 g above "
    "head_pitch) is estimated and its moment, 5.6 g.m, is over the 4.9 g.m "
    "SCS0009 budget (head_spec.md); weigh it, and the head-pitch servo's "
    "temperature on long forward tilts",
    "joint zero is the CAD assembly pose and HOME is solved from the CAD: the "
    "robot's servo offsets, directions, P gain, IMU mount and timing must "
    "match docs/robot_settings.md",
    "STAND_Z / SIT_Z / ROLLER_STAND_Z of the stand-up, sit-stand, roulade, "
    "ball-kick and roller tasks come from the pre-CAD model; only the walking "
    "tasks use the CAD HOME (trunk z 0.1489). Re-derive before using them",
)


def assert_deployable() -> None:
    """Raise unless the retarget is finished. Call before anything reaches hardware."""
    if RETARGET_COMPLETE:
        return
    blockers = "\n".join(f"  - {b}" for b in RETARGET_BLOCKERS)
    raise RuntimeError(
        "Servo retarget is incomplete -- this policy must not go on the robot.\n"
        f"{blockers}\n"
        "See docs/servo_retarget.md. Set servo_specs.RETARGET_COMPLETE = True "
        "once the BAM models are bench-fitted."
    )


# ---------------------------------------------------------------------------
# Joint -> servo assignment
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Printed structure
# ---------------------------------------------------------------------------
# The body parts are printed in ordinary PLA (user decision, 2026-12-06).
# Mesh volume x this density is the SOLID mass; a printed part is lighter by
# its infill fraction, so treat the result as an upper bound and weigh the
# real part. PLA_INFILL_FACTOR is a placeholder until a part is on a scale.
PLA_DENSITY_G_CM3 = 1.24      # DATASHEET, typical PLA 1.24 g/cm3
PLA_INFILL_FACTOR = 1.0       # ESTIMATE -- 1.0 = solid. MEASURE: weigh a print.

# Measured from "Assembly Parts.zip" (28 binary STLs, shared assembly frame):
# 17 printed parts totalling 149.2 cm3, and 11 solid blocks that are the
# ST3215-HS envelopes (24.7 x 45.2 x 37.8 mm), not printed parts.
PRINTED_VOLUME_CM3 = 149.98   # MEASURED, exact signed-volume integration
# Designed cavities ARE modelled in the STLs and the enclosed-volume integral
# already excludes them (149.98 cm3 inside a 102 cm3 bounding envelope), so
# this is not a solid-block over-estimate. What it misses is slicer infill on
# the parts solid in CAD: 10-15% of 186 g, about 2% of robot mass, because the
# servos are 81% of it. PLA_INFILL_FACTOR = 1.0 is a good default.

BIG_JOINTS = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
    "neck_pitch",
)
SMALL_JOINTS = ("head_pitch", "head_yaw", "head_roll")
JAW_SERVO_BODY = "jaw_soft"  # jaw servo mass only; not an RL joint

SERVO_FOR_JOINT: dict[str, ServoSpec] = (
    {j: ST3215_HS for j in BIG_JOINTS} | {j: SCS0009 for j in SMALL_JOINTS}
)

# Where each servo's MASS sits -- the body its CASE is bolted to, which is the
# joint's PARENT, not the child it drives. Corrected against the CAD assembly
# 2026-12-07; the leg entries used to sit one link too far down the chain.
#
#   "Body Inside M left"  -- case inside the torso, horn drives yaw2roll
#   "Knee to Foot M Left" -- spans X 42.8..80.6 with the horn at the ankle end,
#                            so the case IS the shank. That is why the printed
#                            shank part is only 6.5 g and the foot carries no
#                            servo at all.
#
# Counts total 11 ST3215-HS and 4 SCS0009, matching cad/build_mjcf.py
# (2026-12-08): the hip-pitch case ("Cover to Hip M") sits in the thigh shell,
# not hip_l; the neck servo's CASE is the neck link (the trunk shells bolt to
# both its horns); the head (cad/head) holds head_pitch in the pod
# (neck_pitch), head_yaw in yaw_roll_motion, head_roll + jaw in the head.
BODY_SERVO_COUNT: dict[str, tuple[ServoSpec, int]] = {
    "trunk_base": (ST3215_HS, 2),                                 # both hip_yaw cases
    "yaw2roll": (ST3215_HS, 1), "hip_l": (ST3215_HS, 0),          # hip_roll case; none
    "upper_leg_left": (ST3215_HS, 2), "leg": (ST3215_HS, 1),      # hip_pitch + knee; ankle
    "bearing_roll": (ST3215_HS, 1), "hip_l_2": (ST3215_HS, 0),
    "upper_leg_right": (ST3215_HS, 2), "leg_2": (ST3215_HS, 1),
    "ankle_left": (ST3215_HS, 0), "ankle_right": (ST3215_HS, 0),  # feet: none
    "neck": (ST3215_HS, 1),                                        # the neck servo case
    "neck_pitch": (SCS0009, 1), "yaw_roll_motion": (SCS0009, 1),
    "jaw_soft": (SCS0009, 2),                                      # head_roll + jaw
}

# ---------------------------------------------------------------------------
# Joint travel limits imposed by the servo (radians, symmetric)
# ---------------------------------------------------------------------------
# SCS0009 only travels 300deg. head_yaw is currently +/-170deg (340deg) in the
# MJCF, which does not fit; clip it with a 10deg safety margin off the stops.
SERVO_TRAVEL_CLIP_RAD: dict[str, float] = {
    "head_yaw": math.radians((300.0 - 10.0) / 2.0),  # +/-145 deg
}


def mujoco_actuator_params(servo: ServoSpec, ref: ServoSpec = XL330_M288T,
                           ref_kp: float = 0.55, ref_damping: float = 0.053,
                           ref_frictionloss: float = 0.0048) -> dict[str, float]:
    """XML <position> fallback gains for a servo, scaled off the repo's tuned XL330.

    Only used on the non-BAM path (``infer_policy.py --no-bam``) and as the MJCF
    default; BAM overrides these during training. ESTIMATE throughout: the
    torque-proportional scaling preserves the XL330's stiffness-to-capacity and
    friction-to-capacity ratios, which is a first cut, not a fit.
    """
    scale = servo.torque_at_nominal_nm / ref.torque_at_nominal_nm
    return {
        "forcerange": servo.torque_at_nominal_nm,
        "kp": ref_kp * scale,
        "damping": ref_damping * scale,
        "frictionloss": ref_frictionloss * scale,
        "armature": servo.armature,
    }


if __name__ == "__main__":
    print(f"{'servo':<12}{'stall@nom':>11}{'rpm':>6}{'mass g':>8}{'travel':>8}{'step deg':>10}")
    for s in (XL330_M288T, ST3215_HS, SCS0009):
        print(f"{s.name:<12}{s.torque_at_nominal_nm:11.3f}{s.no_load_rpm:6.0f}"
              f"{s.mass_kg*1000:8.1f}{s.travel_deg:8.0f}{s.step_deg:10.3f}")
    print()
    total = sum(sp.mass_kg * n for sp, n in BODY_SERVO_COUNT.values())
    print(f"servo mass, new build: {total*1000:.1f} g "
          f"(old: {14 * XL330_M288T.mass_kg * 1000:.1f} g)")
    for s in (ST3215_HS, SCS0009):
        p = mujoco_actuator_params(s)
        print(f"\n{s.name} XML params: " + "  ".join(f"{k}={v:.5g}" for k, v in p.items()))

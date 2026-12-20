# Robot-side settings: what the real robot must match

The sim is built from the CAD (`cad/build_mjcf.py`). A policy trained on it
only walks if the robot's code and servos use the **same conventions as the
sim**. This is the list. Each item says where its value lives in this repo, so
a change there must be copied to the robot.

Status (2026-12-09, Dec 9 CAD + estimated electronics): the sim side is set; nothing below is measured on the
robot yet. Items marked **MEASURE** are assumptions the sim randomises around.

## 1. Joint order and zero

14 policy-driven servos, in this order (policy action/observation index = this
index). The 15th, the jaw SCS0009, is driven by the runtime directly, not the policy:

| # | Joint | Servo | # | Joint | Servo |
|---|---|---|---|---|---|
| 0 | left_hip_yaw | ST3215-HS | 7 | head_yaw | SCS0009 |
| 1 | left_hip_roll | ST3215-HS | 8 | head_roll | SCS0009 |
| 2 | left_hip_pitch | ST3215-HS | 9 | right_hip_yaw | ST3215-HS |
| 3 | left_knee | ST3215-HS | 10 | right_hip_roll | ST3215-HS |
| 4 | left_ankle | ST3215-HS | 11 | right_hip_pitch | ST3215-HS |
| 5 | neck_pitch | ST3215-HS | 12 | right_knee | ST3215-HS |
| 6 | head_pitch | SCS0009 | 13 | right_ankle | ST3215-HS |

- **Joint zero = the CAD assembly pose.** With every servo at its zero, the
  robot must look exactly like the CAD assembly (legs as drawn: knee bent
  31.4 deg, shank vertical, foot flat). Calibrate each servo's centre/offset
  with the robot held in that pose. A few degrees of error here shift every
  joint of every pose the policy commands.
- **Direction:** positive angle must turn the same way as in the sim. Check
  each joint once: command +0.2 rad on one joint in sim
  (`scripts/infer_policy.py`) and on the robot, and compare. Left and right
  legs are mirrored: every right-leg joint has the opposite sign of its left twin
  for the same mirrored motion.

## 2. Standing pose (HOME)

The policy's actions are **offsets from HOME**: target = HOME + action
(action scale 1.0, no clipping beyond the joint limits). Observed joint
positions are also given to the policy **relative to HOME**.

| Joint | HOME (rad) |
|---|---|
| left_hip_pitch / right_hip_pitch | +0.3467 / -0.3467 |
| left_ankle / right_ankle | -0.3467 / +0.3467 |
| knees, hip yaw, hip roll, head_yaw, head_roll | 0 |
| neck_pitch, head_pitch | +0.3491 |

**OPEN (park for the runtime harness):** on the robot, every servo reads zero
(+-0.5 deg) when it "stands straight". In the sim, zero is the CAD assembly
pose (knee bent 31.4 deg) and HOME is *not* all-zero: hip_pitch and ankle are
19.9 deg off zero, neck_pitch and head_pitch 20.0 deg. Two things to settle
before the first deploy: (a) is the robot's all-zero pose the CAD assembly
pose (knees bent 31.4 deg, shank vertical)? If not, the difference is a fixed
per-joint offset the harness must add. (b) The harness must use HOME above as
the default pose (`DEFAULT_Q`), not zero: commanding zero puts the robot in
the CAD pose, 20 deg away from where the policy expects to start.

Lives in `robot/microduck_constants.py` (`HOME_HIP_PITCH`, `HOME_FRAME`),
copied in `scripts/infer_policy.py` and the scene keyframes. The trunk stands
at 0.1489 m in this pose (Dec 9 CAD).

## 3. Joint limits

From the CAD collision sweep (`cad/joint_limits_sweep.json`), 3 deg short of
first contact, the same on both legs. Set them as servo angle limits too, so a
bad command cannot drive parts into each other.

| Joint (left; right = mirrored) | Range (deg) |
|---|---|
| hip_yaw | -24.5 to +29.0 |
| hip_roll | -20.5 to +23.0 |
| hip_pitch | -130.1 to +169.9 (150 deg cap from HOME; the leg clears the body) |
| knee | -108.5 to +89.0 |
| ankle | -63.4 to +61.1 |

| neck_pitch | -138.0 to +56.5 |
| head_pitch | -55.0 to +76.5 |
| head_yaw | -145 to +145 (free; SCS0009 travel) |
| head_roll | -20.5 to +20.5 |

Dec 9 CAD, swept 2026-12-09 with the corrected depth measure (ROADMAP 3h).

Neck and head: same sweep over the head design (`cad/head_limits_sweep.json`),
each joint from HOME with the others at HOME; yaw and roll made symmetric.

## 4. Servo settings

| Setting | ST3215-HS (legs, neck_pitch) | SCS0009 (head) | Source |
|---|---|---|---|
| Position P gain | **32** (factory default; 16 until 2026-12-19) | **15** | `motors/__init__.py` `ST3215_KP_FW`, `SCS0009_KP_FW` |
| D and I gains | D 32, I 0 (as on the robot, 2026-12-19) | 0 | the fitted model absorbs the D term in its viscous friction (D is the same at P16 and P32) |
| Current limit (reg 28) | **230** (~1.5 A of 2.4 A stall) | n/a | `motors.ST3215_CURRENT_LIMIT_A` |
| Acceleration limit | **0** (no ramp) | n/a | a ramp would add lag the sim does not have |
| Goal speed / acc sent with each move | ST: speed 3000, acc 0 | speed 0 (no cap) | the drivers' demo defaults (ST 800/30, SCS 600) are far slower than the sim and would cap the policy |
| Supply | 3S pack, 9.9-12.6 V | 6 V regulator | `ST3215_VIN_RANGE`, `SCS0009_VIN_RANGE` |

**Goal speed by stage.** The speed register counts steps/s (4096 per turn):
7200 is the ST3215-HS's full no-load speed (106 rpm, ~11 rad/s); 3000 is
~4.6 rad/s, already a cap. The sim trains with no cap, and a capped servo lags
like extra command delay the policy never saw, so caps are for bring-up only:

| Stage | ST3215 speed / acc | SCS0009 speed | Why |
|---|---|---|---|
| 1. Power-up, move to HOME, direction and offset checks | 800-1000 / 30 | 600 | a wrong sign or offset moves slowly enough to catch |
| 2. First policy runs, robot hanging in a harness | 3000 / 0 | 0 | watch whether the legs keep up; walking may peak at 4-6 rad/s, so this can clip |
| 3. On the floor | **0 (no cap) / 0** | 0 | matches the sim |

From stage 2 on, safety comes from things that do not change the motion: the
servo angle limits (section 3), the servos' overload protection and a kill
switch that disables torque on every servo. TODO: log peak joint speeds of a
trained walk in the sim to set the stage-2 cap just above what the policy needs.

Look up the register address of each setting in the servo's memory table, and
write P gain and acceleration **at every power-up**: some values revert.
Read them back once to confirm.

**Evidence from a servo run (2026-12-08, `demo_combined.py`, 10 ST3215 on one
bus at 1 Mbaud, unloaded, 12.1-12.3 V, 23-29 C).** Not a bench test, but it
pins two numbers of the leg motor model:

- *P loop gain.* The load register (PWM, 0.1 % units) read exactly
  8 x position error (counts) in all 60 readings, i.e. PWM = err x P/4 with
  P = 32. So those servos ran at the **factory P = 32**, not the 16 the sim
  uses: set 16 on the robot (or tell the sim). The sim's error gain gives
  0.875 % per count at P = 32, 9 % above the firmware's 0.8 %.
- *Unloaded static friction.* Each move stopped 1-6 counts short of the
  target (mean 3.0 counts, 0.27 deg), always on the side it came from, at
  1.6-4.8 % PWM: the motor's breakaway friction. The sim's ST3215-HS model
  predicts 3.7 counts at P = 32. At P = 16 expect about twice that
  (~7 counts, 0.6 deg) standing still unloaded.
- *Not in the log:* timing (command delay), speed and torque under load,
  and the SCS0009s. Only IDs 1-10 answered; the robot has 11 ST3215.

## 5. Timing

- Policy at **50 Hz** (sim: 5 ms physics step, 4 steps per policy step).
- Command delay from the policy's observation to the servo acting: the sim trains with
  **20-50 ms**, randomised (`motors.DELAY_MIN_LAG/MAX_LAG`). Measured 2026-12-19:
  the servo's PWM reacts 17-25 ms after a target is written (median 20 ms), and the
  harness spends 11-20 ms per tick between reading the joints/IMU and writing the
  targets. **Keep the harness tick under ~20 ms of work**: more latency makes P32
  oscillate (`scripts/servo_stand_osc_check.py`). On Linux, set the USB-serial adapter's latency timer to **1 ms**
  (the 16 ms default alone uses most of this budget). Use 1 Mbaud and one
  sync-write for all leg targets.
- No action filtering (no low-pass, no smoothing) between policy and servos.

## 6. IMU

- **Position:** on the CAD's "IMU Holder" (Dec 9 export), a board-sized
  18.0 x 25.5 mm plate screwed onto the tops of the two trunk hip-yaw servos,
  centreline, behind the neck servo. The board lies flat on the plate's top face
  (trunk z 35.2 mm), held by its four corner screws. Sim IMU site: trunk frame
  (-4.3, -0.2, +37.25) mm = plate centre, + 1.6 mm GY-521 PCB, + 0.45 mm to the
  middle of the MPU-6050 (QFN 0.9 mm). **MEASURE:** where the chip sits on your
  GY-521 (the sim assumes the board's centre) and tell the sim if it is off by
  more than a few mm. Model: `imu_site` in `cad/build_mjcf.py`.
- **Orientation:** board flat, chip x forward, y left, z up (the plate is square
  to the trunk). The chip's axes on the board are the runtime's to map onto
  these. If the real mount is tilted, tell the sim (it trains for small random
  misalignment, not a fixed offset).
- **What the policy reads:** angular velocity (rad/s, body frame) and the
  gravity direction in the body frame (unit vector, about (0, 0, -1) standing
  upright). The robot must compute gravity from the accelerometer + gyro.
- **Filter:** trust the gyro; give the accelerometer a small weight, and
  ignore it when total acceleration is far from 1 g (impacts, and the IMU is
  51 mm above the robot's centre of mass, so trunk rocking adds acceleration).
  The sim currently gives the policy a perfect gravity vector, so filter error
  on the robot is a sim-to-real gap: keep it small.
- **Ranges (MPU-6050/6500 family):** gyro +-500 deg/s (GYRO_CONFIG 0x08),
  accelerometer +-4 g (ACCEL_CONFIG 0x08). A 25 cm robot falling turns at
  3.5-5.5 rad/s (200-315 deg/s), which +-250 deg/s would clip.

## 7. Still to measure (the sim randomises around these)

| What | Sim assumption | Why it matters |
|---|---|---|
| Motor behaviour | ST3215-HS fitted on the robot 2026-12-19 (`motors/st3215hs.json`, docs/servo_retarget.md); SCS0009 estimated | the largest sim-to-real gap; `docs/bam_bench.md` |
| Robot weight | 1.497 kg (Dec 9 body CAD + Dec 16 designer head CAD + estimated electronics, `BODY_ELEC`/`LUMP_G` in cad/build_mjcf.py; the two servo bus boards are now in the head); trunk mass x0.95-1.35 | balance and torque |
| Command delay | 20-50 ms, robot ~30-45 ms (servo 17-25 ms + harness tick 11-20 ms, measured 2026-12-19) | timing of every step |
| Gear backlash | +-1 deg (`-Backlash-` tasks) | foot placement |
| Sole material | friction 0.4-1.3 | slipping |
| Head | designer CAD (Dec 16, cad/designer_head.py), 200 g above head_pitch, electronics masses estimated; x0.8-1.3 | balance; head_pitch servo load (worst-case gravity moment 10.1 g.m vs 4.9 budget) |

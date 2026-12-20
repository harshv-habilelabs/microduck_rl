# Robot settings: what the sim and the robot must agree on

## Read this first: who owns which number

There is one robot: 11 ST3215-HS (legs + neck_pitch), 3 SCS0009 in the head (+ jaw),
no battery (12 V tether), backward (bird-style) knees, 1120 g.

| Source | What it gives | What it never gives |
|---|---|---|
| **CAD** (`cad/build_mjcf.py`) | geometry only: link shapes, joint axes, where things sit | masses, limits, servo behaviour |
| **The robot** | every other number: joint zeros, joint limits, servo behaviour, delay, supply, IMU mount, mass | - |
| **The sim** | nothing. It is a copy that must reproduce the robot | a number the robot disagrees with |
| **The original Microduck** | the training recipe (and, later, reference motions re-solved on our model) | numbers |

Every physical number the code uses is listed in **one file**,
`src/mjlab_microduck/robot/robot_facts_nobatt.json`, with its status
(`MEASURED`, `UNMEASURED` + the placeholder in use, `CAD`, `SETTING`), source and
date. `tests/test_facts_sources.py` fails when a constant in
`robot/microduck_constants.py`, `robot/servo_specs.py` or `motors/` is not listed
there with the same value. To change a number: measure it on the robot, change the
facts file and the code together.

A training run does not wait for a measurement. A **deployment** does: an
`UNMEASURED` number that matters for the task is measured first.

## 1. Joint order and direction

14 policy-driven servos, in this order (policy action / observation index). The
jaw SCS0009 is driven by the runtime, not the policy.

| # | Joint | Servo | # | Joint | Servo |
|---|---|---|---|---|---|
| 0 | left_hip_yaw | ST3215-HS | 7 | head_yaw | SCS0009 |
| 1 | left_hip_roll | ST3215-HS | 8 | head_roll | SCS0009 |
| 2 | left_hip_pitch | ST3215-HS | 9 | right_hip_yaw | ST3215-HS |
| 3 | left_knee | ST3215-HS | 10 | right_hip_roll | ST3215-HS |
| 4 | left_ankle | ST3215-HS | 11 | right_hip_pitch | ST3215-HS |
| 5 | neck_pitch | ST3215-HS | 12 | right_knee | ST3215-HS |
| 6 | head_pitch | SCS0009 | 13 | right_ankle | ST3215-HS |

Left and right legs are mirrored: a right-leg joint has the opposite sign of its
left twin for the mirrored motion.

**Joint zero** in the sim is the CAD assembly pose (knee bent 31 deg forward
there). The robot's zeros are **UNMEASURED** (`joint_zeros` in the facts file): the
2026-12-19 hand-held pose left the left knee 15 deg off, and hip pitch has no stop
to check against. Calibration on the robot is the next step of the plan.

## 2. What the policy sees and sends

Actions are offsets from HOME: target = HOME + action (scale 1.0). Observed joint
positions are relative to HOME. No action filter between policy and servos.

**Observation layout (2026-12-20; every policy is retrained on it):**

| Slice | Term | Size |
|---|---|---|
| 0-2 | base angular velocity, body frame, rad/s | 3 |
| 3-5 | gravity direction, body frame, unit vector | 3 |
| 6-19 | joint position minus HOME, joint order above | 14 |
| 20-33 | joint velocity | 14 |
| 34-47 | previous action | 14 |
| 48-50 | velocity command (vx, vy, yaw rate) | 3 |
| 51-52 | gait phase (sin, cos); (0, 0) at zero command | 2, phase-walk and stand tasks only |

Velocity walk and get-up: 51 inputs. Phase walk and stand: 53. There are no head /
body pose command inputs any more (they were always fed zeros); the head holds HOME.

## 3. Standing pose (HOME)

| Joint | HOME, rad (deg) | Status |
|---|---|---|
| left / right hip_pitch | +0.7658 / -0.7658 (43.9) | CAD: solved on the model, CoM over the feet; rests on the UNMEASURED mass split |
| left / right knee | +1.0716 / -1.0716 (61.4) | CAD: 30 deg backward bend |
| left / right ankle | +0.3058 / -0.3058 (17.5) | knee - hip_pitch: feet flat |
| hip yaw, hip roll, head_yaw, head_roll | 0 | |
| neck_pitch, head_pitch | +0.3491 (20.0) | UNMEASURED: the original's head pose |

Trunk origin 0.1469 m above the soles. Lives in `robot/microduck_constants.py`
(`NOBATT_HOME_FRAME`).

## 4. Joint limits

The model's ranges (deg, left leg; right = mirrored):

| Joint | Model range | Where it comes from |
|---|---|---|
| hip_yaw | -42.6 to +18.8 | 2026-12-20 hand readings minus 2 deg. **UNMEASURED**: readings not symmetric and not confirmed; re-measure powered (friend's powered stops) |
| hip_roll | -17.2 to +20.9 | MEASURED 2026-12-20 (motors off, by hand), minus 2 deg |
| hip_pitch | -130.1 to +169.9 | CAD sweep. No stop within reach on the robot |
| knee | -62.7 to +138.7 | right knee MEASURED 2026-12-20, mirrored to the left (left knee zero unconfirmed) |
| ankle | -62.1 to +55.2 | MEASURED 2026-12-20, minus 2 deg |
| neck_pitch / head_pitch / head_yaw / head_roll | -128 to +62 / -61 to +95.5 / +-145 / +-29.5 | CAD sweep of the designer head; not measured |

Raw readings: `cad/joint_limits_measured.json`; the ones we trust are copied into
the facts file (`joint_limits_deg`), the rest are `null` there.

## 5. Servo settings

| Setting | ST3215-HS (legs, neck_pitch) | SCS0009 (head) |
|---|---|---|
| Position P gain | **32** (SETTING; factory value; the sim trains at 32, the harness wrote 16 on 2026-12-19) | 15 (UNMEASURED) |
| D and I gains | D 32, I 0 | 0 |
| Current limit (reg 28) | 230 (~1.5 A), MEASURED | n/a |
| Acceleration limit | 0 (no ramp) | n/a |
| Goal speed on the floor | 0 (no cap) | 0 |
| Supply | 12 V tether. **UNMEASURED** under load; sim uses 11.4-12.6 V | 6 V regulator, UNMEASURED |

Write P gain at every power-up and read it back. For bring-up use a slow goal
speed (800-1000) so a wrong sign or offset moves slowly; a cap during policy runs
is lag the policy never saw.

The ST3215-HS model (`motors/st3215hs.json`) was fitted on this robot on
2026-12-19 from 8 deg in-air moves and small squats at P16 and P32. Not covered:
currents near the limit, walking loads, the neck servo. The SCS0009 model is
datasheet numbers.

## 6. Timing

- Policy at 50 Hz (5 ms physics step, 4 per policy step).
- Command delay, observation to servo acting: the sim randomises **20-50 ms**
  (`motors.DELAY_MIN_LAG/MAX_LAG`). MEASURED 2026-12-19: servo dead time 17-25 ms
  plus 11-20 ms of harness work per tick; 46 ms logged in the air. Keep the harness
  tick short; do not tune anything to rely on a long delay.
- USB-serial latency timer 1 ms, 1 Mbaud, one sync-write for all leg targets.

## 7. IMU

- Sim IMU site: on the CAD's IMU holder, trunk frame (-4.3, -0.2, +37.25) mm (CAD).
- The chip's axes and level trim on the robot are the robot's to measure. The
  trim taken on 2026-12-19 (5.9 deg pitch, 7.0 deg roll) was taken while the robot
  stood on uncalibrated zeros: **UNMEASURED** until redone after calibration.
- The policy reads angular velocity (rad/s, body frame) and the gravity direction
  (unit vector, about (0, 0, -1) upright).
- Gyro +-500 deg/s, accelerometer +-4 g.

## 8. Not measured yet

The full list is the `UNMEASURED` entries of the facts file. The ones that decide
whether a walk transfers: joint zeros, hip-yaw limits, supply voltage under load,
backlash (model: 2 deg play per leg joint), joint friction under load, sole
friction, the mass split and head mass (237 g guessed), neck / head HOME.

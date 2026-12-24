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
body pose command inputs any more (they were always fed zeros); the head holds the
standing pose. The stand task's last two inputs are always zero.

## 3. Standing pose (the default pose)

The friend's standing pose, read off the robot on 2026-12-20 (the pose solved on the CAD
model is gone). `robot/microduck_constants.py` `STAND_POSE_RAD`; facts file
`standing_pose_rad`. The sim spawns in it.

| Joint | left, rad | right, rad |
|---|---|---|
| hip_yaw | +0.0123 | -0.0015 |
| hip_roll | -0.0414 | -0.0245 |
| hip_pitch | +0.6446 | -0.6814 |
| knee | +0.9543 | -0.9730 |
| ankle | +0.3663 | -0.3660 |
| neck_pitch, head_pitch | +0.3491 | |
| head_yaw, head_roll | 0 | |

The robot stands in it with the trunk pitched -3.39 deg and rolled -1.48 deg (IMU,
MEASURED). The sim spawns at -3.3 deg pitch (left sole flat), trunk origin 0.1513 m up,
and settles at -2.8 / -1.2 deg.

## 3b. What the sim must reproduce (the gate for any training run)

`scripts/robot_regression.py`, `tests/test_robot_regression.py`, and the first check of
`pretrain_gate.py` for every task. Robot numbers are in the facts file.

| Measurement | Robot | Sim 2026-12-20 | Allowed |
|---|---|---|---|
| Tip points, back / forward, neck -15 deg | 9.5 / -4.5 | 10.5 / -5.5 | 1.5 deg |
| neck 0 | 6.5 / -7.5 | 8.0 / -8.5 | 1.5 deg |
| neck +15 | 4.0 / -10.0 | 5.0 / -11.5 | 1.5 deg |
| Tip window width, the three neck angles | 14 / 14 / 14 | **16.0 / 16.5 / 16.5** | 1.5 deg (KNOWN GAP) |
| Still pitch / roll | -3.39 / -1.48 | -2.67 / -1.20 | 1.5 deg |
| Trunk roll per hip roll | 0.70 | 0.61 | 0.15 |
| Servo held-out RMS, per joint | - | 0.40 to 1.99 deg (all 1.10) | under 2 deg |

The model behind it (`cad/measured_model.py`, stage 2 of `cad/build_mjcf.py`): CAD
footprint sole with fore-aft relief under 1 mm flattened; head 210 g (weighed) at 122 mm
from the neck axis; and the total CoM moved 13.8 mm forward by moving the trunk mass (the shift at which the
sim's window centres are the robot's; the note's 12.6 mm was derived with the old servo fit).
That last one is PROVISIONAL: the total CoM is measured by the tip windows, the
attribution to the trunk is assumed and is non-physical (it lands outside the trunk
shell). Every task randomises trunk CoM x by +-23 mm because of it (+-13 until 2026-12-22).

## 4. Joint limits

The model's ranges (deg, sim joint frame; each side its own value, no guard, no mirroring):

| Joint | Left | Right | Where it comes from |
|---|---|---|---|
| hip_yaw | -23.5 to +47.6 | -48.1 to +22.7 | MEASURED 2026-12-24: the friend's powered stop sweep (`joint_limits.json`), robot_map zeros. The CAD hulls collide earlier (yaw_to_roll L/R at -22.0 / +21.4; hip vs motorplate at +32.7 / -35.7) |
| hip_roll | -25.5 to +22.9 | -24.3 to +19.4 | MEASURED 2026-12-24, powered sweep. body_base_plate collides at +19.1 (L) / -20.5 (R) |
| hip_pitch | -130.1 to +169.9 | (mirror) | CAD sweep. No stop: the powered sweep ended on "max range" |
| knee | -68.5 to +148.0 | -148.0 to +68.6 | MEASURED 2026-12-24, powered sweep; bend side 148 because both knees reach 147.5-147.6 under command (the sweep stopped at 142.7 / -145.0). The 2026-12-20 hand test's left knee on today's zero reads -65.6..145.9, which agrees |
| ankle | -66.1 to +66.3 | -65.4 to +65.3 | MEASURED 2026-12-24, powered sweep |
| neck_pitch / head_pitch / head_yaw / head_roll | -128 to +62 / -61 to +95.5 / +-145 / +-29.5 | | CAD sweep of the designer head; not measured |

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
| Supply | 12 V tether. MEASURED 2026-12-20 at the servos: median 12.1 V, 11.8-12.2 V (p1-p99), 11.3 V lowest; sim uses 12.1 V, randomised 11.8-12.2 V | 6 V regulator, UNMEASURED |

Write P gain at every power-up and read it back. For bring-up use a slow goal
speed (800-1000) so a wrong sign or offset moves slowly; a cap during policy runs
is lag the policy never saw.

The ST3215-HS model (`motors/st3215hs.json`) was refitted on this robot on
2026-12-20 from the full characterisation log (steps, sweeps and loaded moves on
every leg joint and the neck): held-out RMS 8.3 -> 1.07 deg. Top speed MEASURED
7.68 rad/s unloaded; the model's no-load speed is 7.28 rad/s at 12.1 V, so the walk
gate's joint-speed cap (half of it) is **3.6 rad/s** (was 5.55). Not covered: walking
loads. The SCS0009 model is
datasheet numbers.

## 6. Timing

- Policy at 50 Hz (5 ms physics step, 4 per policy step).
- Command delay, observation to servo acting: the sim randomises **15-45 ms**
  (`motors.DELAY_MIN_LAG/MAX_LAG` = 3-9 physics steps). MEASURED 2026-12-20: servo
  dead time 12.8 ms plus 12.5 ms (median) from the harness reading the sensors to
  writing the targets = 25 ms. Keep the harness tick short; do not tune anything to
  rely on a long delay.
- At every reset the sim commands the default pose (`mdp.reset_joint_targets_to_default`).
  Without it the servos were driven towards joint zero for the length of the delay
  and the robot fell within 0.6 s of zero actions.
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

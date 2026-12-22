# Phase-walk task

> Updated 2026-12-22: **1.0 s gait clock, pose G, plain-waddle reference.** `GAIT_PERIOD_S` = 1.00 (the
> user's ~1 s rhythm, taken as given). The table is baked about pose G (`bake_phase_reference.py --pose G`,
> the default) from `data/gait_params_waddle_G_1s.json`: both hip rolls swing together as a 5 deg sine,
> the foot gets a 10 mm IK lift over 40 % of the cycle, stride 20 mm, NO feedback. Not searched, and not the
> friend's gait. In the open-loop deployment sim it stands 10 s in 6 of 6 seeds at every stride, but the soles
> barely leave the floor (lift <= 0.2 mm) and it does not move forward (<= 0.004 m/s). So the rows are keyed by
> the stride's kinematic speed (0 / 0.008 / 0.017 / 0.025 / 0.033 m/s; `--speed-key kinematic`), and the stance
> columns are the gait's own swing windows (`--stance scripted`), not the measured contact, which has no swing.
> The commanded vx range is 0 to the fastest row. No rule stops a run (user, 2026-12-22).
> The 0.50 s figures below are history.

> Updated 2026-12-20: there is one robot (no battery, tethered). The battery tasks, their reference
> table and the head / body pose command inputs were removed; the observation is 51-D (53-D with the
> gait phase). Battery figures further down are kept only as history.

`Mjlab-Velocity-Flat-MicroDuck-Phase` and `Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase`
(`tasks/microduck_phase_walk_env_cfg.py`, experiment name `phase_walk`).

Five from-scratch runs of the velocity task on the Feetech build gave stand / sit /
shuffle / shuffle / a 9 Hz one-foot flick. This task uses the recipe that works on
small servo bipeds (Open Duck Playground, `open_duck_mini_v2/joystick.py`): the
policy sees a gait clock and is rewarded for imitating a reference gait. It is
the velocity task (same robot, servos, randomization, noise, delays,
terminations) with a different observation tail, reward set and bring-up settings.

## The phase rule (a runtime must reproduce this exactly)

Actor observation = the 51-D vector (AGENTS.md), plus two
inputs appended at indices 51 and 52 (53-D). One definition:
`mjlab_microduck/phase_walk/reference.py` (numpy; used by training through
`mdp.phase_walk_*`, and by `scripts/infer_policy.py --phase-obs`).

```
phase(k)   = frac(phase0 + k * 0.02 / GAIT_PERIOD_S) GAIT_PERIOD_S = 1.00 s (was 0.50); k = policy tick
walking    = max(|vx|, |vy|, |wz|) > 1e-3          the twist fed to the policy (obs 48..50)
obs[51:53] = [sin(2 pi phase), cos(2 pi phase)]    if walking, else [0, 0]
```

- Gait period 0.50 s (2 Hz, 25 ticks per cycle, two steps per cycle): `reference.GAIT_PERIOD_S`,
  the one value the bake, the rewards and `deploy/make_constants.py` read. It was 0.35 s until 2026-12-20
  (that reference needed the knee at 99 % of the servo's no-load speed; `pretrain_gate.py`).
- The clock is free-running: it advances every tick, also while standing, and is
  never re-synchronised. `phase0` is random per episode in training; a runtime
  starts at 0.
- Zero twist command: both inputs are 0 and the reference is HOME, both feet down.

## Where the reference comes from

One table per robot, each baked on its own model about its own HOME (offsets from
that HOME; the table records it as `home`, and `mdp.phase_walk_imitation` refuses a
table whose `home` is not the robot's default joint positions):
`phase_walk/data/phase_walk_reference_nobatt.json`. Made by `scripts/bake_phase_reference.py
[--robot nobatt]` from one scripted gait (`phase_walk/scripted_gait.py`, parameters
`data/gait_params_walk_E_bk.json`: leg IK + lateral sway + roll/pitch feedback).

**Backward knees (2026-12-18).** The IK is the backward-knee branch (knee point behind
the hip-ankle line, as HOME), solved about HOME, and never bends the knee past its
upper limit - 0.05 rad. That limit leaves only 0.48 rad (about 10 mm of leg
shortening) above HOME, so walk_E (the knee-forward gait searched on 2026-12-11:
9.5 mm crouch + 30 mm lift, knee to 2.32 rad) does not fit, and cut to fit
(h 10 mm, crouch 0) it fell at stride 0.5-1.0. walk_E_bk keeps walk_E's timing and
stride (f, ds, lp, S, yaw) and re-searches the other 22 parameters (CEM in the
bake's deployment sim, both robots; provenance in the file).

- 5 rows = stride scale 0, 0.25, 0.5, 0.75, 1.0 of that gait, keyed by the forward
  speed each one measured: battery 0 (in place; measured 0.05), 0.100, 0.145, 0.188,
  0.219 m/s; no-battery 0 (0.03), 0.078, 0.127, 0.171, 0.215 m/s. The commanded vx
  picks the row (linear interpolation, clamped).
- 70 phase bins per row: leg targets (`action`), leg joint angles reached
  (`joint_pos`, offsets from HOME, what imitation compares with), and stance per
  foot. Left and right are exact mirrors half a cycle apart.
- Measured in the CPU deployment sim (Feetech BAM + command delay), 10 s from HOME,
  6 seeds, with the gait's feedback on: 0 falls (1 of 6 in place, battery), lift
  11-16 mm, swing 0.16-0.18 s, 5.6 steps/s. Left knee 0.58-1.51 rad (straight 0.548:
  late stance is nearly straight; upper limit 1.553), offsets from HOME -0.49..+0.44
  (the old knee-forward table: -1.06..-0.40, i.e. crouched). No self-collision in any
  bin (allcollisions model).
- **The gait is not a stable walk without its feedback**: as a pure function of
  phase it falls at every stride (6 of 6), and so does the baked table replayed
  open-loop (5-6 of 6; the knee-forward table walked open-loop at stride 0.25 and 0.5).
  The policy has to supply the balance; the reference only says what the legs and
  feet do when.
- **0.50 s no-battery table (2026-12-20, flat soles)**: searched with
  `scripts/search_phase_gait.py` (per-tick 10 deg limit margin), baked from
  `gait_params_walk_slow_bk.json`. With its feedback in the deployment sim: lift
  9.0-11.2 mm, 0.085 m/s at full stride, 0 falls in 6 runs per stride, 100 %
  alternating steps, joint speed <= 3.1 rad/s; the table itself stays 10.2 deg from
  the nearest CAD limit (hip roll), the feedback runs come to 9.8 deg on single ticks.
  A 0.60 s cycle does not walk on this robot (lift 3 mm, 0.02 m/s). Replayed open
  loop the table lifts 1-2 mm at strides <= 0.5 and falls in 1-2 of 6 runs at half
  and full stride. **Never replay the table on the robot: it is an imitation
  target for training, not a controller.**
- Not crouched any more: HOME is ~0.18 rad rms from the walking reference (was
  ~0.39), so holding HOME under a walk command earns imitation 0.42-0.49 of 1 (was
  0.15). The two kernel widths below were chosen for the crouched gait.

## Rewards (weight = reward per second at raw value 1)

Open Duck's set. Open Duck's own scales are tracking_lin_vel 2.5, tracking_ang_vel
6.0, alive 20, imitation 1.0 (= -15 x squared joint error + number of feet matching
the reference contact + reference base-velocity terms), action_rate -0.5, torques
-1e-3, stand_still -0.2.

| term | weight | what |
|---|---|---|
| `track_linear_velocity` | 2.5 | `exp(-\|cmd_xy - v_xy\|^2 / 0.1^2)`, v = body-frame velocity averaged over one gait cycle (EMA, tau = the gait period), vz ignored |
| `track_angular_velocity` | 1.25 | `exp(-(cmd_wz - wz)^2 / 0.35^2)`, yaw rate only, same averaging |
| `alive` | 1.0 | 1 per step until termination |
| `imitation` | 1.5 | `e = mean_j (q_j - q_ref_j)^2` over the 10 leg joints (encoder view); `0.5 exp(-e/0.12^2) + 0.5 exp(-e/0.35^2)` |
| `contact_match` | 1.0 | per foot, from the contact sensor's per-step `found`: +1.06 in the air while the reference swings it, -1 in the air while the reference has it down, 0 on the ground |
| `head_home` | 0.5 | holds the three SCS0009 head joints softly at HOME (std 0.5 rad); not the neck |
| `neck_span` | -1.0 | neck pitch is free for balance (user, 2026-12-22): L1 only outside HOME +-15 deg, the span the robot has run in (its stop is not measured) |
| `action_rate_l2` | -0.5 | fixed, no ramp |
| `dof_pos_limits` | -1.0 | servo joints |
| `foot_slip` | -0.1 | |
| `self_collisions` | -1.0 | |

Differences from Open Duck, and why:

- Yaw tracking and alive are scaled down so that no positive term can out-earn
  linear velocity tracking (the brief for this task). In bring-up yaw and alive pay
  any upright behaviour the same.
- Joint imitation is a bounded Gaussian, not `-15 x error^2`: mjlab does not clip
  the step reward at zero as Open Duck does, and a negative total rewards falling
  early.
- Contact match is stricter than "count the matching feet", which pays a standing
  robot half. Here standing earns exactly 0, a foot in the air off-schedule costs
  what an on-schedule step earns, and the reference earns ~1.
- Linear velocity is averaged over a gait cycle. Measured on the reference in the
  training env at commands 0.1 / 0.2 / 0.25: mjlab's stock term (instantaneous vx,
  vy, vz) pays it 0.30 / 0.27 / 0.23 of 1, the averaged term 0.93 / 0.84 / 0.72
  (the trunk sways and bobs every step). Yaw rate is averaged the same way: the
  instantaneous term paid the reference 0.31-0.61 of 1 against 1.00 for standing.
- Imitation has a second, wide kernel (std 0.35 rad). The reference walks
  crouched (knees ~0.65 rad from HOME); with the 0.12 rad kernel alone a robot at
  HOME scored 0.000 with no slope towards the gait. (The knee-forward reference's numbers; see the
  backward-knee note above: HOME now scores 0.42-0.49 with both kernels.)
- Not used: Open Duck's torque cost and stand_still, and its reference
  base-velocity terms (near-constant here). Removed from the velocity task:
  air_time, foot_clearance, foot_swing_height, single_support, swing_peak,
  angular_momentum, pose, body_ang_vel, upright, head_pose_bias.

## Bring-up settings and hardening toggles

Bring-up (current): vx 0-0.25 m/s, vy +-0.02, wz +-0.05 (alive, not trained), 15 %
exact-zero commands, `rel_forward_envs = 0`, no pushes, no curriculum at all (fixed:
standing fraction, head-pose range +-0.05/0.07/0.015, CoM randomization +-5 mm,
action-rate weight). Head and body command slots stay alive with tiny ranges.

Toggles at the top of the cfg, all `False`: `ENABLE_PUSHES`,
`ENABLE_LATERAL_YAW_COMMANDS`, `ENABLE_BACKWARD_COMMANDS` (needs a backward
reference row first), `ENABLE_HEAD_COMMANDS`, `ENABLE_FULL_COM_DR`. Switch on one at
a time once `Episode_Reward/imitation` and `contact_match` have plateaued.

## LightDR A/B

`Mjlab-Velocity-Flat-MicroDuck-Phase-LightDR` and
`Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-LightDR` (experiment name
`phase_walk_lightdr`) are the Phase task with every physical-parameter
randomization range at half its width, and nothing else changed (rewards,
observations, noise, delays, commands, PPO: test-locked in
`tests/test_phase_walk.py`). They exist to answer one question with two runs that
differ only in the task id: is the randomization inherited from the velocity task
wide enough to slow down learning the gait? `make_microduck_phase_walk_env_cfg(light_dr=True)`
= `apply_light_dr` on the finished cfg; the list of what it narrows is
`LIGHT_DR_EVENT_RANGES` / `LIGHT_DR_ACTUATOR_RANGES` / `LIGHT_DR_IMU_TERMS`.

Everything random in the Phase task at bring-up. "Halved" = same midpoint, half
the width (so a range that is not centred on 1.0 keeps its off-centre midpoint).

| what | term (where set) | when drawn | Phase | LightDR |
|---|---|---|---|---|
| foot / floor friction | event `foot_friction` (velocity cfg) | startup | 0.6 - 1.3 | 0.775 - 1.125 |
| encoder offset per joint (servo zero error), actor only | event `encoder_bias` (phase cfg `ENCODER_BIAS_RANGE`) | startup | +-0.04 rad | +-0.04 rad (not halved: calibration, 2026-12-16; was +-0.015 / +-0.0075) |
| trunk CoM offset, per axis | event `randomize_com` (`BRINGUP_COM_RANGE`) | reset | +-5 mm | +-2.5 mm |
| head CoM offset (neck, neck_pitch, yaw_roll_motion, jaw_soft), per axis | event `randomize_head_com` | reset | +-5 mm | +-2.5 mm |
| servo P gain scale | event `randomize_motor_gains` (`KP_RANDOMIZATION_RANGE`) | reset | 0.85 - 1.15 | 0.925 - 1.075 |
| trunk mass + inertia scale | event `randomize_mass_inertia` (`alpha_range`, scale = e^(2 alpha)) | startup | 0.90 - 1.20 | 0.967 - 1.117 |
| head mass + inertia scale | event `randomize_head_mass` | startup | 0.80 - 1.30 | 0.903 - 1.151 |
| leg links + neck mass + inertia scale | event `randomize_leg_mass` | startup | 0.95 - 1.08 | 0.981 - 1.046 |
| servo friction scale (BAM budget) | event `randomize_joint_friction` (`JOINT_FRICTION_RANDOMIZATION_RANGE`) | reset | 0.8 - 1.25 | 0.9125 - 1.1375 |
| armature (rotor inertia) scale, all joints | event `randomize_armature` | reset | 0.85 - 1.2 | 0.9375 - 1.1125 |
| supply voltage, legs + neck_pitch | actuator `vin_range` (`motors.ST3215_VIN_RANGE`) | startup | 11.4 - 12.6 V (12 V tether, UNMEASURED placeholder) | 11.7 - 12.3 V |
| battery sag gain, legs + neck_pitch | actuator `vin_drop_gain_range` | startup | 0 - 0.2 V/Nm | 0.05 - 0.15 V/Nm |
| head supply voltage | actuator `vin_range` (`motors.SCS0009_VIN_RANGE`) | startup | 5.8 - 6.2 V | 5.9 - 6.1 V |
| IMU mounting error, random axis, actor only | obs param `max_angle_deg` (`IMU_ORIENTATION_RANDOMIZATION_ANGLE`) | once per env | 0 - 6 deg | 0 - 3 deg |
| spawn height above HOME | event `reset_base`, `pose_range.z` | reset | 0 - 5 mm | 0 - 2.5 mm |
| spawn x, y, yaw | event `reset_base` | reset | +-0.5 m, +-0.5 m, +-3.14 rad | same |
| servo command delay | actuator `delay_min_lag` / `delay_max_lag` | per env | 2 - 6 physics steps (10 - 30 ms) | same |
| obs noise: gyro / gravity / joint pos / joint vel | actor obs `noise` | every step | +-0.03 rad/s / +-0.01 / +-0.0026 rad / +-0.25 rad/s | same |
| obs delay: gyro and gravity / joint vel | actor obs `delay_*_lag` | per env | 0 - 1 tick / 1 tick | same |
| gait phase at episode start | event `phase_walk_reset_phase` | reset | uniform over the cycle | same |

Mass scales are halved in `alpha` (the stored parameter), which is why the mass
figures are not exactly the midpoint-halved scale.

Not random in either task, though the names suggest otherwise:

- `base_com` (mjlab's template event, +-25 / 25 / 30 mm CoM offset): its body list
  is empty in the velocity cfg, so it moves nothing (checked on the built env:
  `body_ids == []`). Left as it is.
- `randomize_motor_gains` `kd_range` is (1.0, 1.0).
- The P gain scale is the MEAN of one draw per joint of the group (11 leg joints,
  3 head joints), so the spread across envs is much smaller than the range says:
  standard deviation about 0.026 (legs) / 0.05 (head) at 0.85 - 1.15, half that in
  LightDR.
- Backlash is fixed by the model (+-1 deg hinge per servo joint), not randomized.
- Joints start at HOME with zero offset and zero velocity
  (`reset_robot_joints` ranges are 0); the base has no start velocity; pushes are
  off (`ENABLE_PUSHES`).

One side effect that is not a randomization range: BAM sets each servo's MuJoCo
force ceiling from the top of `vin_range`, so in LightDR it is 5.4 % lower on the
legs (1.949 instead of 2.059 Nm) and 1.6 % lower on the head. The torque BAM
computes was already limited by each env's own voltage.

```bash
uv run train Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase         --env.scene.num-envs 4096   # A
uv run train Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-LightDR --env.scene.num-envs 4096   # B
```

## Tools

```bash
uv run scripts/bake_phase_reference.py [--robot nobatt] [--video sim_videos/reference_gait.mp4]   # re-bake a table
uv run scripts/phase_walk_reward_table.py [--onnx name=path.onnx]                # what each term pays a behaviour
uv run scripts/export.py Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase --checkpoint-file model_N.pt --onnx-file out.onnx
uv run scripts/phase_walk_rehearsal.py --onnx out.onnx --video sim_videos/out.mp4   # headless numbers + video
uv run scripts/infer_policy.py --walking out.onnx --new-cmd-obs --phase-obs         # interactive viewer
```

## Reward table (2026-12-11, training env, CPU, 8 envs, 5 s, backlash twin; knee-forward reference, stale since 2026-12-18)

Reward per second (total), measured forward speed m/s, falls (8 envs x 6 s), foot
height p98:

| behaviour | cmd 0.1: total / speed / falls / lift mm | cmd 0.2 | cmd 0.25 |
|---|---|---|---|
| reference | 7.18 / 0.09 / 1 / 21 | 6.84 / 0.19 / 0 / 19 | 6.30 / 0.20 / 2 / 19 |
| hold HOME | 3.89 / -0.00 / 2 / 1 | 3.04 / -0.00 / 2 / 1 | 3.00 / 0.00 / 0 / 0 |
| ref in place | 5.99 / 0.01 / 1 / 23 | 4.82 / 0.01 / 0 / 23 | 4.71 / 0.01 / 1 / 23 |
| ref half lift | 6.72 / 0.08 / 0 / 10 | 6.51 / 0.18 / 0 / 10 | 5.62 / 0.20 / 3 / 17 |
| ref low lift | 4.72 / 0.03 / 1 / 7 | 3.25 / 0.19 / 29 / 41 | 3.06 / 0.19 / 29 / 42 |
| ref off-phase | 5.69 / 0.09 / 0 / 22 | 5.26 / 0.19 / 0 / 19 | 4.87 / 0.21 / 0 / 18 |
| table open-loop | 7.01 / 0.09 / 7 / 23 | 5.95 / 0.15 / 18 / 26 | 4.21 / 0.02 / 48 / 33 |
| run3 shuffle | 4.04 / 0.02 / 0 / 2 | 4.68 / 0.16 / 0 / 5 | 4.90 / 0.23 / 0 / 5 |
| run4 flick | 2.33 / 0.11 / 0 / 36 | 1.80 / 0.13 / 0 / 37 | 1.43 / 0.13 / 0 / 38 |

By term at command 0.2 m/s:

| term (cmd 0.2) | reference | hold HOME | ref in place | ref half lift | ref low lift | ref off-phase | table open-loop | run3 shuffle | run4 flick |
|---|---|---|---|---|---|---|---|---|---|
| track_linear_velocity | 2.29 | 0.05 | 0.07 | 2.21 | 0.47 | 2.28 | 1.59 | 2.03 | 0.44 |
| track_angular_velocity | 0.75 | 1.25 | 1.18 | 0.84 | 0.60 | 0.81 | 0.67 | 0.97 | 0.66 |
| alive | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 | 0.99 | 1.00 | 1.00 |
| imitation | 1.42 | 0.24 | 1.16 | 1.13 | 0.70 | 0.68 | 1.42 | 0.24 | 0.07 |
| contact_match | 0.93 | 0.00 | 0.94 | 0.85 | 0.04 | 0.03 | 0.82 | -0.02 | -0.01 |
| head_pose_tracking | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.49 | 0.44 |
| action_rate_l2 | -0.05 | 0.00 | -0.03 | -0.02 | -0.03 | -0.05 | -0.05 | -0.04 | -0.67 |
| dof_pos_limits | -0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -0.11 |
| foot_slip | -0.00 | -0.00 | -0.00 | -0.00 | -0.00 | -0.00 | -0.00 | -0.00 | -0.01 |
| self_collisions | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -0.00 |
| TOTAL | 6.84 | 3.04 | 4.82 | 6.51 | 3.25 | 5.26 | 5.95 | 4.68 | 1.80 |

`reference` = the scripted gait with its feedback on the env's clock; `ref in place`
= the same with stride 0; `ref half / low lift` = 50 % / 25 % foot lift; `ref
off-phase` = a quarter cycle off the clock; `table open-loop` = the baked action
table with no feedback; run 3 / run 4 = the earlier shuffle and 9 Hz flick policies
(61 inputs). Reproduce: `scripts/phase_walk_reward_table.py`.

This is a sanity check of the reward, not evidence that training finds the gait.
Behaviours that could out-earn or tie the reference, cheapest first:

1. **A lower step on the clock.** The reference with half the lift (10 mm instead of
   19) keeps 94 / 95 / 89 % of the reference's reward: contact match only sees
   whether a foot is off the ground, not how high, and imitation tolerates the
   smaller knee motion. Nothing here stops lift from shrinking further as long as
   the feet still leave the floor on schedule.
2. **Stepping in place on the clock under a forward command**: 83 / 70 / 75 % of the
   reference. It keeps everything except linear velocity (at a 0.1 m/s command
   standing still already earns 0.37 of that term).
3. **A clock-blind shuffle at speed** (the run-3 policy): 56 / 68 / 78 %. At 0.25 m/s
   it out-earns the reference on linear velocity (2.25 vs 1.84: the reference tops
   out at 0.22 m/s) and loses only imitation and contact match.

Holding HOME earns 54 / 44 / 48 %; the run-4 flick 33 / 26 / 23 %.

# Run 4 walking recipe: what was kept from the stock duck, and why

> **HISTORY (marked 2026-12-20).** This file describes earlier builds and plans (battery pack, XL330 servos, old
> masses, delays and gait periods). Do not take numbers from it: the robot's numbers are in
> `src/mjlab_microduck/robot/robot_facts_nobatt.json`, the roles and the plan in `AGENTS.md`.

Written 2026-12-11 after runs 1-3 on the Feetech build all converged to standing or
a 3-5 mm shuffle. Every inherited setting of the velocity task was checked against
measured physics of both robots, and every reward change was tested with a
**reward audit** before any GPU time was spent (below).

## The two bodies, measured at their training HOME pose

| | stock duck | Feetech build | ratio |
|---|---|---|---|
| mass | 0.82 kg | 1.51 kg | 1.84 |
| centre-of-mass height | 137 mm | 140 mm | 1.02 |
| natural (pendulum) frequency | 1.35 Hz | 1.33 Hz | 0.99 |
| distance between foot centres | 85 mm | 124 mm | **1.46** |
| lean that puts the CoM over one foot | 17 deg | 24 deg | 1.39 |
| hip-roll torque in single support / stall | 0.56 | 0.42 | 0.76 |
| servo stiffness / (m g h) | 0.53 | 2.60 | **4.95** |
| leg droop in single support (servo give) | 29 deg | 8 deg | 0.29 |
| thigh + shank | 92 mm | 120 mm | 1.30 |
| foot length x width | 54 x 41 mm | 56 x 48 mm | ~1.1 |
| head share of mass | 30 % | 17 % | 0.58 |

Two differences dominate. The stance is 46 % wider at the same CoM height, so
every step needs a bigger sideways weight shift (trunk roll at the gait
frequency). And the servos are 5x stiffer relative to body weight, so the stock
duck's legs gave ~29 deg under load and produced that rocking passively, where
ours give 8 deg and the policy has to command it. Time scales (CoM height,
pendulum frequency) are the same, so step timing carries over.

## Inventory

### Kept: robot-independent, or already re-derived for this build
- PPO, network, 50 Hz control, 24 steps/env, episode 20 s, command resampling.
- 61-D observation layout (runtime contract) and obs normalisation.
- BAM servo models, 2-6 physics-step command delay, servo DR ranges (run 3).
- Obs noise (joint_pos noise re-derived for the SCS0009 encoder), encoder bias,
  IMU misalignment, NaN guards.
- init_std 0.2: derived from where the ST3215-HS saturates (19 deg vs 100 deg).
- Battery-ground termination, head-pose collision map (this build's).
- Pushes (velocity kicks, mass-independent), CoM DR (foot length unchanged).
- head_pose_tracking + head_pose_bias (head is a smaller share of mass now, so
  these cost walking less than on the stock duck).
- Backlash variant: modelled +-1 deg; ST3215 spec is +-0.5 deg (pessimistic is fine).
- air_time window 0.143-0.343 s: contains the 0.16-0.18 s swings of every gait
  that worked in sim; timing is set by CoM height, which did not change.

### Inherited, wrong for this body: changed

| setting | was | now | why |
|---|---|---|---|
| angular tracking | mjlab: yaw error **plus roll and pitch rate** in one weight-2 exponent | yaw rate only (`mdp.track_yaw_velocity`) | every step on a 124 mm stance rolls the trunk; that cost stepping 1.2-1.9/s vs standing. Roll/pitch rate stays priced by `body_ang_vel` |
| walking pose std | hip_roll 0.05, hip_pitch 0.4, knee 0.4, ankle 0.25 | 0.2, 0.5, 0.6, 0.4 | hip_roll 0.05 held the stock duck's 5 deg toe-in; a minimal step here sways ~6 deg and a 20 mm lift bends knee/ankle past the old stds |
| pose weight | 1.0 | 0.5 | motion-blocker while walking; standing stds unchanged |
| speed tracking | weight 2, std 0.25 | weight 4, std 0.15 | standing under a 0.25 m/s command kept 37 % of a weight-2 term; now 6 % of weight 4 (Open Duck Mini: std ~0.1) |
| lift | `foot_clearance` / `foot_swing_height` only | + `swing_peak` (weight 20) | the stock terms fire on landing steps or scale with foot speed, so they cost a 5 mm shuffle ~0.03/s: lift was effectively unpaid in runs 1-3 |
| alternation | air_time only | + `single_support` (weight 1, airborne foot >= 10 mm) | van Marum et al. 2024; the 10 mm gate stops the run-3 shuffle from collecting it |
| swing target | 26.1 mm (length-scaled) | 20 mm | reward-optimal audit gaits lift 18-23 mm (~17 % of leg length) |

### Checked and harmless
- mjlab's base `base_com` event (+-25 mm CoM) selects no bodies: a no-op.

## Reward audit

`scratchpad r3/audit.py` (method, kept here so it can be rerun): a cross-entropy
search over a 28-parameter scripted gait family (step frequency, lift, stride,
sway, crouch, balance feedback) run inside the training env itself (CPU, BAM
servos, command delay), scoring each candidate by the training reward per
second, with falls ending the score. The family includes standing and
low-lift shuffles. If the reward-optimal member is a real step that tracks the
command, the reward is fit to train; if it collapses to standing or shuffling,
it is not. A true hold-HOME stand is scored alongside as the baseline to beat.
A second harness replays fixed behaviours (stand, the run-3 policy, scripted
gaits) under a given reward, because the scripted family cannot express the
RL shuffle.

Results at a 0.25 m/s forward command (reward per second):

| reward | stand | best scripted gait (search) | run-3 shuffle | verdict |
|---|---|---|---|---|
| run 3 (at 0.2 m/s) | 8.01 | in-place 5.88, walk 5.25 (fixed gaits) | 7.48 | stand wins |
| A: yaw-only + loose pose + speed w3/std0.2 | ~7.6 | 7.73, 23 mm, 0.12 m/s | - | stepping barely pays, walks at half speed |
| C: A + single support + std 0.15 | 7.16 | 8.42, 18 mm, **0.05 m/s** | - | steps in place, does not go |
| D: C + speed w4 + pose w0.5 | 6.58 | 8.30, 20 mm, 0.23 m/s | **10.0** (earns single support with 5 mm lifts) | shuffle wins |
| **E: D + lift-gated single support + swing_peak** | 6.72 | 9.48 at 18 mm, 0.20 m/s, no falls | 9.13 | **step wins** |

Under E the reward rises with lift (same gait, lift scaled): 10 mm 6.69,
15 mm 8.45, 18 mm 9.48, 23 mm 9.52. The shuffle still out-tracks the scripted
step on speed (3.25 vs 1.69) and yaw (1.36 vs 1.13); those are gait-quality
gaps an RL-trained step can close, which would put stepping ~2/s ahead.

Caveats: the scripted family is a lower bound on what a step can earn, not an
upper bound; and the audit cannot prove PPO will find the step from scratch,
only that the step is what the reward asks for. Run 4 is therefore watched
with an early stop (below).

## Run 4 early stop
Kill the run if by iteration ~1000 `Metrics/peak_height_mean` is below 10 mm
and `Episode_Reward/single_support` is not rising.

## Other tasks
`microduck_velstand_env_cfg.py` builds on this config and inherits these
rewards. Re-audit velstand before training it on this build.

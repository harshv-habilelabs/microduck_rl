# Swing check (gate item D), 2026-12-21: robot vs sim with the creep fix (elliptic, impratio 10), CoM 11.8 mm
Existing logs only. The aim is to fingerprint the body (inertia, servo stiffness, damping, play). It does not set the gait period,
and nothing in the model was changed because of it.

## 1. Today's pose G glide (char_20261221_071355). The robot's own commanded joints are replayed in the regression sim
| | robot | sim |
|---|---|---|
| pitch off the straight friend->G line during the 16 s glide, max | 1.12 deg | 2.49 deg |
| pitch p-p, first 1.5 s after the glide | 0.20 | 1.57 |
| pitch, G still (10 s) mean / p-p | -2.71 / 0.06 | -3.22 / 0.81 |
| ringing after the glide (1 s detrend rms) | 0.006 deg | 0.064 deg (at 5.6 Hz) |
| sole slip over the whole replay | - | 0.1 / 0.8 mm |

The sim's extra motion is not a swing. It is a slow LAG.
- During the glide the sim's pitch trails the robot's by up to 1.8 deg (sim -0.84, robot -2.6 at the glide's end).
- It then creeps to its final value over about 5 s: -0.76 -> -2.5 (2 s) -> -3.2 (5 s) -> -3.5 (12 s).
- The robot is there within 0.3 s.
- In the G still, sim hip_pitch and ankle still creep 0.35 and 0.41 deg in 10 s.

Mean (q - cmd) of the left leg in the G still, sim | robot, deg:

| joint | sim | robot |
|---|---|---|
| hip_yaw | -0.97 | -0.26 |
| hip_roll | +0.93 | +0.35 |
| hip_pitch | +0.78 | -0.73 |
| knee | -0.73 | +0.32 |
| ankle | +0.31 | -0.87 |

Under gravity load the sim servos sit off target by a different amount, often with the opposite sign, and settle slowly.
=> This is the loaded servo model (friction / stiction and the backlash under static load), not inertia.
Trunk inertia x0.5 and x2 moved the glide rocking by less than 0.1 deg (earlier today).

## 2. Dec 20 table sines (P32, friend pose, balance_probe_1356xx/1358xx) vs the sim rerun today (same commands)
| test | robot joint gain / lag | sim joint gain / lag | robot trunk amp | sim trunk amp |
|---|---|---|---|---|
| sway_lr hip roll +-3, 0.5 Hz | 0.90 / 101 ms | 0.73 / 150 ms | roll 1.93 | roll 1.51 |
| sway_lr hip roll +-3, 1.0 Hz | 0.91 / 67 ms | 0.78 / 69 ms | roll 2.13 | roll 1.60 |
| sway_fb ankle +-2.5, 0.5 Hz | 0.94 / 112 ms | 0.50 / 123 ms | pitch 3.40 | pitch 2.61 |
| sway_fb ankle +-2.5, 1.0 Hz | 0.98 / 77 ms | 0.72 / 39 ms | pitch 6.29 | pitch 3.33 |
| squat 2-6 mm, 0.5 Hz (hip pitch) | 0.95 / 89 ms | 0.78 / 186 ms | pitch 0.54 | pitch 1.02 |
| squat, 1.0 Hz | 0.94 / 61 ms | 0.84 / 89 ms | pitch 0.67 | pitch 0.82 |
| squat, 2.0 Hz | 0.97 / 48 ms | 0.90 / 55 ms | pitch 0.66 | pitch 0.79 |

In the air at about 1.1 Hz (Dec 20 chirps vs the sim):

| joint, amplitude | robot gain / lag | sim gain / lag |
|---|---|---|
| hip_roll 2 deg | 0.81 / 98 ms | 0.91 / 45 ms |
| hip_roll 6 deg | 0.96 / 68 ms | 0.94 / 33 ms |
| hip_pitch 2 deg | 0.84 / 86 ms | 0.96 / 63 ms |
| hip_pitch 6 deg | 0.95 / 65 ms | 0.98 / 34 ms |
| knee 2 deg | 0.89 / 79 ms | 0.68 / 72 ms |
| ankle 2 deg | 0.84 / 79 ms | 0.65 / 75 ms |
| ankle 6 deg | 0.98 / 62 ms | 0.94 / 54 ms |

### Fingerprint
- **Frequency.**
  - Sideways (hip roll): flat from 0.5 to 1 Hz in both; no resonance.
  - Fore-aft (ankle sway): the robot's trunk pitch nearly doubles from 0.5 to 1 Hz (3.40 -> 6.29 deg; 1.85x)
    for the same ankle motion. That is a fore-aft rocking mode at or just above 1 Hz on the robot.
  - The sim with elliptic contact rises only 1.28x (2.61 -> 3.33). The pyramidal sim fell at 1 Hz.
  - So the robot has a lightly damped fore-aft mode near 1 Hz that the elliptic sim damps more.
    This is the "~1 s" band seen before. It is a fingerprint of the stance (sole / contact compliance with
    the loaded servos), and it is NOT a gait period.
  - After the glide (a slow ramp), neither rings: robot 0.006 deg, sim 0.06 deg at 5.6 Hz (contact chatter).
- **Damping.** Sideways, both are heavily damped. Fore-aft near 1 Hz, the robot is less damped than the elliptic sim (above).
- **Servo under load (the real gap).**
  - On the floor, sim joints reach 0.50-0.84 of the command where the robot reaches 0.90-0.98.
  - The sim settles over seconds; the robot settles within 0.3 s.
  - In the air the sim is the stiffer one at 6 deg, with 20-35 ms less lag.
  - So the gap appears under static load: the stiction / friction of the BAM model and the loaded backlash. It is not stiffness or inertia.
- **Trunk per joint motion.** The ankle sway pitches the trunk 1.45 deg per deg of actual ankle motion on the robot and 2.1 in the sim.
  - Some compliance below the ankle is larger in the sim.
  - This matches the wider fore-aft tip window, a known gap.

### What this means for the run (no change made)
- The sim's loaded servo is softer and slower than the robot's. The policy trains on a weaker leg than it will get. This is the conservative direction for falls.
- The risk is the other way: a policy that pushes harder to beat the soft servo may overshoot on the stiffer robot. Watch for it in the first robot test (low speed, glide-in).
- Before any model change, confirm a second way: the robot session's video sway test. The candidate is the loaded servo friction model (the BAM stiction fit was made in the air).
- Not a body parameter, so not a gate blocker under item D.

## Remainder after the creep fix (chief's note, agreed)
After the elliptic fix, the sim still rocks about 2x the robot in the G glide:
- 2.55 vs 1.17 deg in the earlier glide measurement;
- 2.49 vs 1.12 deg in today's exact-command replay above.

The likely remainder is servo damping or play / flex under load, consistent with the loaded-servo gap in section 2.
The robot session's video sway test measures it. Not tuned now: no model change before the walk run.

## noslip instead of elliptic? Not possible in training
mujoco-warp 3.8.1 refuses noslip in `put_model`: `NotImplementedError: noslip solver not implemented`
(mujoco_warp/_src/io.py:123-124, checked again 2026-12-21 evening). Training runs on MuJoCo Warp, so elliptic,
impratio 10 is the only creep fix available there. A CPU-only noslip timing would not transfer to the GPU run.

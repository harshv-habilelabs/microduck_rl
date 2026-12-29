# Motor file v0 (EXPLORATION), and the swap of 2026-12-28

**State after the swap (chief's instruction, user's rule: fix at the source, no second file chosen by a switch).**
- `motors/st3215hs.json` IS now the measured file (kt 0.95, R 4.5, the measured law). There is no `st3215hs_v0.json` and no `MICRODUCK_MOTOR_V0` switch any more. Everything on this branch that loads the ST3215 motor gets the measured values.
- The file it replaced is in a closed archive outside the repo. Do not use it.
- Dead band added on 2026-12-28 (DECISION): the law works on the whole-count error and gives zero duty for an error of 1 count or less (`firmware.dead_band_counts` = 1; exact in 422 290 still rows, P 32 and P 16). Stage 1 with it on the held-out blocks: position 0.89 deg pass, duty 43 % FAIL, current 2.92 pass (`bench_params/st3215hs/v0_exploration_20261228/eval_v0_deadband_valid.json`). The stage 1 numbers further down this file are from before the dead band.
- Dry friction measured and put in on 2026-12-28 (DECISION): 0.12 N.m at rest (`friction_base` + `friction_stribeck`), 0.07 N.m while moving (`friction_base`), the load-dependent terms zero; change-over speed `dtheta_stribeck` 0.05 rad/s is EXPLORATION (facts entry `joint_friction`). Stage 1 with it: position 0.89 deg pass, duty 43 % FAIL, current 2.83 pass (`eval_v0_friction_static_moving_valid.json`). The duty failure is not friction.
- The registry entry `st3215hs_sim` (the replaced law) and its constants (`ST3215_KP_SCALE`, `ST3215_DUTY_SLEW`, `ST3215_CURRENT_LIMIT_A`, `_ST_ERROR_GAIN`) are removed from the code, the facts file, the scripts and the tests.
- The pre-training gate's speed input is now the fastest speed seen on the robot (fact `st3215_fastest_seen_speed_rad_s`, 7.68 rad/s), not the motor file's no-load speed. Its cap moves from 3.64 to 3.84 rad/s.
- `scripts/robot_regression.py` `servo_heldout()` now takes its replay parameters from the motor file; it has NOT been rerun.
- **The repo's tests were NOT run** (no pytest in the venv). The three tests of the replaced law in `tests/test_feetech_motors.py` were removed and one test of the measured values was written in their place; the speed-cap test in `tests/test_robot_regression.py` was rewritten. Neither has been run. Other tests that replay the servo model against stored numbers (held-out RMS and the like) will give different numbers now.
- **Stage 1 status: position passes, supply current passes, duty FAILS its limit** (table below). Speed term, armature and friction are EXPLORATION.
- Nothing is committed, merged or pushed.

Where the text below says "v0 file", "not the default" or "select with MICRODUCK_MOTOR_V0=1", read: the current `st3215hs.json`. That text is the build record from before the swap.

---

# Motor file v0 (EXPLORATION, 2026-12-28)

EXPLORATION v0, 2026-12-28: ke, R, static gain, rate limit measured; speed term = measured table, form
not settled; friction and armature fitted with the law fixed.

**State: the fit was stopped and NOT accepted.** Two fitted values left their allowed ranges. v0 exists and
runs, but its armature and friction are unfitted starting values. v0 fails the duty limit either way.

## What changed (branch `audit-corrections`, nothing committed)

| File | Lines | What |
|---|---|---|
| `src/mjlab_microduck/motors/st3215hs_v0.json` | new | kt 0.95, R 4.5, the law's numbers (`firmware` block), unfitted armature 0.0033 and friction carried from `st3215hs.json` |
| `src/mjlab_microduck/motors/feetech_v0.py` | new | `FeetechV0Actuator`: the measured law (gain 0.008 per count x P/32, speed-term table, rate limit 7.3 x P/32 per s), numpy and torch |
| `src/mjlab_microduck/motors/__init__.py` | 33, 47-55, 214-218 | `import os`; `ST3215HS_V0_JSON`, `MOTOR_V0_SELECTED`, env switch; registry entry `st3215hs_v0` |
| `scripts/servo_replay_fit.py` | 128, 146-147 | `Replay(st_json=None)`: explicit parameter file |
| `scripts/servo_char_fit.py` | 27-31, 59-66, 211-212, 218, 233-245, 261-262, 271-272, 449-524, 543-549, 561, 578-580, 654-723 | replay records the model's duty / supply current / frictionloss; duty + current metrics; modes `fit0`, `eval0`; `--log` |
| `bench_params/st3215hs/v0_exploration_20261228/` | new | fit history and log, the three held-out evaluations (json) |

`st3215hs.json` is untouched. With v0 not selected the only differences on the default path are one extra
registry key and one tuple appended per physics step inside `CharReplay.replay_block`. Default behaviour was
checked by reading the diff and by loading the default model (the replaced file); it was
NOT checked by a before/after numeric replay.

## How to select v0

- `MICRODUCK_MOTOR_V0=1` in the environment: `motors.ST3215HS_JSON` becomes the v0 file (training cfg,
  `infer_policy`, `Replay` all read that name). Anything else, or unset: old file.
- Explicit: `load_model(motors.ST3215HS_V0_JSON)` or `CharReplay(st_json=motors.ST3215HS_V0_JSON)`.
- Evaluate: `python scripts/servo_char_fit.py eval0 --log <robot_logs>/char_20261220_144029_full.csv --motor old|v0 [--v0-params fit0.json]`

## Numbers: held-out blocks (63 blocks, 26895 rows; same split as before)

Limits fixed beforehand: position <= 1.5 deg RMS, duty error <= 15 % of the duty's own RMS, current <= 3 counts.

| Model | Position deg | Duty error / duty RMS | Supply current counts |
|---|---|---|---|
| (a) old file `st3215hs.json` | 1.02 pass | 64 % FAIL | 3.25 FAIL |
| (b) v0, unfitted start (all values in range) | 0.93 pass | 45 % FAIL | 2.97 pass |
| v0 with the rejected fit (for information only) | 0.79 pass | 40 % FAIL | 3.14 FAIL |

Held-out register RMS for scale: duty 0.100, current 4.46 counts.
Duty error by test, v0 unfitted: fs_v0 41 %, fs_v3400 36 %, fs_v1500 22 %, step 42 %, chirp2 51 %, chirp6 55 %,
backlash 71 %, p16_step 51 %, p16_chirp 60 %. No test is under 15 %.

## The fit (stopped)

Fitted: armature, friction_base, friction_viscous, one scale on all load_friction terms. Fixed: kt, R, the law,
dead time 12.79 ms (the 2026-12-20 value, not re-fitted). Loss: position, duty, current, each divided by its
limit. 50 evaluations on 4 train blocks (train[::5]: 2 step, 1 chirp2, 1 chirp6). The second 50 were not run.

| Value | Start | Fit at stop | Allowed | Inside |
|---|---|---|---|---|
| armature kg.m^2 | 0.0033 | 0.00047 | 0.001-0.006 | NO |
| friction_viscous N.m.s/rad | 0.0164 | 0.0615 | < 0.05 | NO |
| friction_base N.m | 0.0214 | 0.0262 | < 0.15 | yes |
| load friction scale | 1.0 | 0.70 | none given | - |

Total coulomb-type friction the model applied on the held-out blocks (base + load terms): p95 0.065, max 0.127
N.m unfitted; p95 0.056, max 0.092 with the rejected fit. Both under 0.15.
Train loss on the 4 blocks: position 1.11 -> 0.67 deg, duty 57 % -> 41 %, current 4.8 -> 3.2 counts.
The armature was still falling when the fit stopped (search floor 0.0003).

## Choices the given law does not state (mine, flagged)

- The target is clipped to +-1 before the rate limit.
- No current limit in v0 (the old model clamps at 1.5 A).
- The goal-speed register blocks (fs_v3400, fs_v1500) keep the old setpoint rate limit.
- Load register sign: joint-frame duty = -(servo direction) x load, direction from the speed register against
  dq/dt. Read off this log, on all 11 servos; with it the duty has the sign of goal - position.
- Model supply current = duty x motor current when same sign, else 0; no idle current added.
- Duty error has no mean removed; position keeps the script's per-block mean removal.

## Could not do / not done

- Accept a fit: stopped by the range rule.
- Full 100 evaluations: only 50. That job took 28 min wall on the throttled laptop; its CPU time was not
  measured and is probably over the 5 min limit (the 63-block evaluations measured 69 s CPU in 4.6 min wall).
- Tests: no pytest in the venv, none run. With `MICRODUCK_MOTOR_V0=1`, tests that pin the old file's numbers
  (`tests/test_feetech_motors.py`, `tests/test_robot_regression.py`) are expected to fail.
- v0 inside mjlab training: not run. Only checked: the law against a hand calculation, the per-step rate
  limit, and torch = numpy on random inputs.
- v0's numbers are not in `robot_facts_nobatt.json` (they live in the json, which the facts test does not scan).
- The `st3215hs_v0` registry entry always reads the `firmware` block of `st3215hs_v0.json`, also when another
  json names that actuator.

## Looked wrong in the existing code

- `scripts/servo_char_fit.py` default log path is `<repo>/robot_logs/...`; this worktree has no `robot_logs`,
  so every mode needs `--log` (added).
- Its default `--params` / `--init` is still `m6_robot_fit_20261219.json`, not the shipped model.
- `Replay` sets the actuator force range to +-vin x kt / R. Motor torque when the duty opposes the motion can
  exceed that and would be clipped. Not measured whether it ever bites.
- Seen on one train block (left_knee step): the real duty register reads exactly 0 at rest with 0.05-0.12 deg of
  position error left. Neither model has such a dead band; both give a small non-zero duty there.

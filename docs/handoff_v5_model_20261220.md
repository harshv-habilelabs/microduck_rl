# Handoff: sim model v5 and servo refit (robot session → walk session), 2026-12-20

Owner of `src/` on `refs/heads/one-robot` (519a0d0c): the walk session. Nothing below has been applied to
`src/` or the generated XMLs (never hand-edit them: change `cad/build_mjcf.py` and re-run it).
Everything here exists as scratch files on this Mac (v5b supersedes v5):

- `/private/tmp/claude-501/s/112941465602/scratchpad/model_fix/build2.py` makes the model edits on top of `robot_walk_backlash_nobatt.xml` with MjSpec.
- `/private/tmp/claude-501/s/112941465602/scratchpad/model_fix/v5/` holds the v5 model (`robot_mod.xml`, `scene_mod.xml`).

The scratch area can be wiped, so port the model edits into the generator soon.

## 1. Model changes (v5), each with its source

Build command: `build2.py out --flatten --trunk-shift-mm 12.6` (model dir `v5b/`; the earlier `v5/` moved a buck into the head and is superseded). The base is the new-servos `robot_walk_backlash_nobatt.xml`.

**Sole.** Source: the CAD foot mesh, plus the tip windows of 2026-12-20.
- The hull sole collision is turned off: `contype` and `conaffinity` set to 0.
- In its place go 51 spheres per foot (r = 1 mm, `contype`/`conaffinity` 3, friction, solref and solimp copied from the hull geom, mass 0). They sit on the **lowest CAD foot vertices**:
  - points within 6 mm of the lowest point, in the foot frame at HOME
  - one point per 2 mm of fore-aft x and per lateral half (inner/outer)
  - each sphere's bottom placed on the CAD surface
- **Flatten:** the fore-aft relief is removed where it is under 1 mm. Each point is moved down by the lowest CAD height at its x.
  - Flat span (foot x, mm, about equal to x from the ankle axis): **-18.9 to +32.1**.
  - The inner rail from +26 to +28 mm (1.1–1.3 mm up) stays raised.
  - The CAD **lateral shape is kept**: the outer edge is 2.2 mm above the inner rail.
- Why flatten: on the raw CAD rocker (heel radius about 53 mm, under the 131 mm CoM height) the sim rolls off at once. The window was 9° wide against the measured 14°. With the relief under 1 mm flattened, the predicted width is 14–15°.
- Replaces `FOOT_SOLE_CUT_MM` (the flat cut 2.5 mm into the hull, 21° wide).

**Head.** Source: the user weighed the head at 200–220 g on 2026-12-20, including the Radxa and the power board. The moment comes from the tip windows.
- Head bodies past the neck link (`neck_pitch`, `yaw_roll_motion`, `jaw_soft`): mass scaled ×1.3825, 151.9 → **210 g**. Inertia is scaled the same.
- Each body's CoM is moved radially out from the neck-pitch axis by ×1.182, so the head CoM lever is **103.5 → 122.3 mm**. That reproduces the measured head moment: the measured 2.75° of window centre per 15° of neck is 1.57× the CAD model's head moment.
- The `neck` link (neck servo case) is unchanged: 85.06 g.
- Resulting body values:

  | body | mass g | ipos mm |
  |---|---|---|
  | neck_pitch | 5.57 → 7.70 | (0.02, 8.2, -16.85) → (3.72, 19.84, -16.85) |
  | yaw_roll_motion | 16.09 → 22.24 | (0.17, -5.08, 16.71) → (-3.5, -5.08, 33.5) |
  | jaw_soft | 130.28 → 180.06 | (12.87, 2.42, -24.08) → (32.21, 2.42, -23.13) |

**Electronics.** Source: user 2026-12-20, relayed by the chief.
- No buck goes into the head (the earlier v5 step is undone). The torso holds the leg servos, the IMU board, wires and **two buck converters next to the IMU**: one 12 V to 5 V for the Radxa, one for the SCS0009 head servos. Nothing else.
- The model's trunk lumps (300 W buck 65 g, 2 x UBEC 21 g, wiring 30 g, at an assumed centroid) are still the old estimates. They should become the two bucks from the user's bill of materials, placed at the IMU. The BOM was not found in the workspace, so this is not done yet.
- Size of the effect: moving the modelled 75 g of buck + UBECs from their centroid to the IMU moves the total CoM by about -0.5 mm.
- The head's extra 58.1 g (152 to 210 g) comes out of `trunk_base` at its own CoM.

**Trunk CoM shift.** Label: "total CoM measured by tip windows 2026-12-20; attribution to trunk assumed".
- The total CoM in the friend steps is measured at about **+5.8 mm** ahead of the ankle axis; the model above gives -6.8 mm.
- The 12.6 mm difference is applied as a `trunk_base` CoM shift (world +x at the friend pose):
  - `trunk_base` 270.16 → 212.1 g
  - ipos (-5.34, -0.01, 19.41) → **(61.19, -0.01, 19.41)** mm
- **Warning:** the trunk shell spans x -61.8 to +41.2 mm in the trunk frame. A trunk CoM at +61 mm is outside the trunk, so this shift is a placeholder, not something physical.
  - The real error is probably shared, for example by the head lever, the legs or the electronics.
  - A crouch cannot separate the candidates: the gap is 0.08° at knee +25 and 0.6° even at knee +60.
  - Separating them needs a large-rotation test, such as the robot hung with legs straight vs folded.
  - Until then, train with domain randomisation of the CoM covering at least ±13 mm in x, or keep the shift and treat it as provisional.
- Total mass stays **1120 g**.

**Standing pose.** The friend's steps are the default joint angles. The old solved HOME is dropped (chief ruling 2026-12-20).
- `deploy/pose_friend_steps.json` (radians, policy order), converted with robot_map md5 `eb560ae0537d4447e64f918568ac7bec`:

  | joint | left | right |
  |---|---|---|
  | hip_yaw | +0.70 | -0.09 |
  | hip_roll | -2.37 | -1.41 |
  | hip_pitch | +36.93 | -39.04 |
  | knee | +54.68 | -55.75 |
  | ankle | +20.99 | -20.97 |

  Neck 20, head 20/0/0 (degrees).
- The sim must **spawn in this pose** with the feet flat (base pitch -3.3°).
  - Ramping in from the old HOME tips the v5 model forward: its CoM there is about +12 mm, past the flat part of the sole.
  - The scratch `predict.py` `spawn_friend()` shows how.

## 2. Servo refit

- File: `bench_params/st3215hs/m6_robot_fit_20261220_char.json` (in microduck_rl, new-servos checkout).
- Fit script: `scripts/servo_char_fit.py`.
- Data: `robot_logs/char_20261220_144029_full.csv` (robot in the air, 50 Hz, P32).
- One parameter set for all 11 ST3215.
- Loading: the `"replay"` dict is applied on top of `motors/st3215hs.json` by `servo_replay_fit.Replay.apply(p)`.
  - It sets the BAM params (`kt`, `R`, `armature`, `friction_*`, with `load_friction_*` × `load_friction_scale`).
  - It also sets the actuator `kp` (= P register 32 × `kp_scale`), `max_pwm`, `vin`, `max_current`, `duty_slew` and the force range.
  - The command dead time is `delay_ms`, counted from the goal write.
  - Port the same values into `motors.FeetechActuator` defaults, or load them in the env cfg. Then re-check `DELAY_MIN_LAG/MAX_LAG`.
- Parameter changes (old 12-19 → new):

  | parameter | old | new |
  |---|---|---|
  | kt | 1.097 | 1.663 |
  | R | 2.75 | 2.71 |
  | armature | 0.0050 | 0.0032 |
  | friction_base | 0.051 | 0.054 |
  | friction_viscous | 0.034 | 0.041 |
  | load_friction_scale | 1.0 | 1.44 |
  | kp_scale | 1.0 | 0.842 |
  | duty_slew | 4.57 | 7.71 /s |
  | dead time | 17.4 | 12.8 ms |
  | max current | 1.5 A | 1.5 A |
  | vin | 12.1 V | 12.1 V |

- Model no-load speed (vin/kt) goes 11.0 → 7.3 rad/s, so the walk gate's half-no-load cap becomes **3.6 rad/s**, not 5.55. Recheck the gate.

## 3. Measured numbers that should become regression tests

1. **Tip windows**, friend steps, map eb560ae0, P32: ankle angle that tipped, symmetric lean, 0.5° steps (`robot_logs/char_20261220_152615`). v5 predicts all six within 1.5°.

   | neck | back: real | back: v5 | forward: real | forward: v5 |
   |---|---|---|---|---|
   | -15 | +9.5 | +9.0 | -4.5 | -5.0 |
   | 0 | +6.5 | +6.0 | -7.5 | -8.0 |
   | +15 | +4.0 | +3.5 | -10.0 | -11.0 |

   Width is 14° at every neck angle. The window centre moves -2.75° per +15° of neck (v5: -3.0).
2. **Still pose** in the friend steps: IMU pitch -3.39°, roll -1.48° (v5b: -2.12 / -1.04; `char_20261220_151135`).
3. **Trunk roll per hip-roll command:** 0.70°/° (sim 0.7), linear to ±10° (`char_20261220_151135`).
4. **Servo held-out RMS (deg)** with the new parameters. The held-out set is the right leg, the full-speed moves, the backlash triangles and P16.

   | joint | left | right |
   |---|---|---|
   | hip_yaw | 0.95 | 0.72 |
   | hip_roll | 0.40 | 0.56 |
   | hip_pitch | 1.19 | 1.18 |
   | knee | 1.13 | 0.88 |
   | ankle | 1.17 | 1.04 |

   neck_pitch 1.82 (its full-speed and backlash tests); whole held-out set 1.07, old parameters 8.34.
5. **Top speed, real (deg/s):** 440 at goal speed 0, 316 at 3400, 148 at 1500. The model gives 385 / 348 / 141; at goal speed 0 it is 12 % slow.

## 4. Open items (also in `robot_facts_nobatt.json` → `open_items`)

- **P16 gain scaling:** `kp_scale` fitted at P32 does not carry to P16. On P16 the step error goes 0.55 → 0.84° and the chirp error 0.80 → 1.21°. Train at P32 only.
- **Dead band:** the refit under-predicts it by 0.3–0.9°.
- **Backlash band:** the sim has 2.0° of total play, but its encoder shows only 0.6° of reversal band. The robot has 0.9–1.5°. Not fitted.
- **CoM attribution:** see the warning in section 1. Also open: which power parts exist and where they sit.

## 5. deploy/ (robot session; in microduck_rl `new-servos`, uncommitted)

- `harness.ObsBuilder` now follows `obs_layout` from the constants: 63, 51 or 53.
- The ONNX metadata check expects a gait phase only when the layout has one.
- `make_constants.py` gains:
  - `--layout {63,51,53}`
  - `--home {model,friend}`
  - `--out`
  - `MAKE_CONSTANTS_ROOT=<checkout>` to read the model from another checkout.
- New files: `deploy/policy_constants_onerobot{51,53}_friend.json`. They were built from one-robot 519a0d0c, so they carry its measured knee stops. `"onnx": null`; pair each with the first policy trained on that layout and pose.
- Tests: `tests/test_deploy_harness.py` + `test_selfcal` + `test_joint_limits`: 86 passed, 1 skipped, 1 xfailed.
- The policy must export `default_joint_pos` = the friend pose above, or the harness refuses it.

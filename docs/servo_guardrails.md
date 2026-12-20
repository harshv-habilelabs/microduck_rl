# Guardrails for the Waveshare/Feetech retarget

> **HISTORY (marked 2026-12-20).** This file describes earlier builds and plans (battery pack, XL330 servos, old
> masses, delays and gait periods). Do not take numbers from it: the robot's numbers are in
> `src/mjlab_microduck/robot/robot_facts_nobatt.json`, the roles and the plan in `AGENTS.md`.

What has to be true for this design to survive contact with a real robot, and
which of those things are machine-checked.

The organising idea: **a guardrail is only real if something fails when it is
violated.** A comment in a config file is not a guardrail — the retarget
already had one saying "do not deploy this", and nothing would have stopped a
`publish`. Now something does.

---

## Tier 1 — Enforced by tests

`tests/test_servo_limits.py`, CPU-only, runs with the normal suite.

| Invariant | The failure it prevents |
|---|---|
| Joint range ⊆ servo travel (5° margin) | A joint driven onto its mechanical stop. It reports position error forever, draws stall current and cooks. **This already caught head_yaw at ±170° on a 300° servo.** |
| `forcerange` == datasheet stall at the nominal rail | A sim servo stronger than the one you bought. PPO finds a gait the hardware cannot produce, and it fails on step one. |
| Limb mass ≥ the servos inside it | A half-applied mass retarget. Checked per limb, not per body — see "mass attribution" below. |
| Inertia triangle inequality + positive moments | A tensor describing no physical rigid body. MuJoCo checks positive-definiteness but *not* the triangle inequality, so bad CAD exports load silently. |
| `nu == 14`, no jaw actuator | The jaw becoming a 15th action and breaking the 61D observation contract that lets walk/stand/trick policies hot-swap. |
| `assert_deployable()` raises while incomplete | The whole point of the gate below. |

Two more that are **deliberately not green yet**:

- `test_bam_motors_match_the_servo_table` — skipped until `RETARGET_COMPLETE`.
  Flipping that flag without actually fitting BAM makes this fail.
- `test_joint_pos_noise_is_at_least_encoder_quantization` — `xfail(strict=True)`.
  It documents a real gap *and* fires the moment someone fixes it (a strict
  xfail that passes is a failure), so the marker cannot be forgotten.

## The deployment gate

`uv run publish` is the last point before hardware — it uploads to the Hub,
which is where the robot's daemon loads policies from. It now refuses while
`servo_specs.RETARGET_COMPLETE` is `False`, printing every blocker:

```
[publish] error: Servo retarget is incomplete -- this policy must not go on the robot.
  - BAM has no ST3215-HS model (closest: feetech_sts3215_7_4V, wrong voltage and wrong gearing...)
  - BAM has no SCS0009 model at all
  - split power rails unresolved...
```

`MICRODUCK_ALLOW_UNFITTED_PUBLISH=1` overrides it, for design-validation
policies that will not be run on hardware.

---

## Tier 2 — Needs a rollout: `scripts/servo_budget.py`

**Static torque is the wrong question.** The static check says every joint can
hold its pose, and that is true and not what breaks small bipeds. What breaks
them is *duty cycle*: a joint at twice its continuous rating walks beautifully
for thirty seconds, thermal-protects, and the robot drops.

Stall torque is a transient rating. The number governing a ten-minute walk is
**RMS torque against the continuous rating**; the number governing the battery
and wiring is **RMS current**.

```bash
uv run python scripts/servo_budget.py --hold        # static envelope, no policy needed
uv run python scripts/servo_budget.py --traj walk.csv   # full dynamic duty
```

Both read `data.actuator_force` from a forward simulation, so ground contact is
included and there is no inverse-dynamics ambiguity about what the floor holds
up. `--traj` accepts a CSV of joint targets over time — **including a log from
the real robot**, which makes it a sim2real comparison as well as a budget.

Static-hold result on the current model:

| | peak | % stall | RMS | % rated |
|---|---|---|---|---|
| ankle / knee / neck_pitch | ≤0.15 N·m | ≤8% | ≤0.10 | ≤26% |
| **head_pitch (SCS0009)** | 0.098 N·m | **43.5%** | 0.046 | **67%** |
| pack current | 1.6 A peak | | 1.0 A RMS | |

head_pitch is the only joint without comfortable margin, exactly as the static
analysis predicted. **These are holding numbers; walking will be several times
higher**, so rerun with `--traj` against the first real gait before building
the production head.

---

## Tier 3 — Needs the robot

Cannot be automated from here. In rough order of how badly each one bites:

1. **Weigh the assembled robot** → set `servo_specs.MEASURED_ROBOT_MASS_KG`.
   A test then enforces the model matches within 5%. This is the cheapest
   sim2real check in existence and the one most often skipped. A sim robot
   lighter than the real one trains a policy that is too weak.
2. **Measure the servo bolt pattern** with calipers → fix the `ESTIMATE`
   constants in `cad/servo_cad.py`. Datasheet section 9 is a flat image; the
   numbers genuinely cannot be read out of it.
3. **Bench-fit BAM** for ST3215-HS @11.1 V and SCS0009 @6 V
   (`robot/xl330_test_bench/`, `scripts/validate_bam_testbench.py`). Do not
   guess these — fabricated actuator parameters are precisely what produces a
   policy that walks in the viewer and falls on hardware.
4. **Measure backlash per joint.** The datasheet says ±0.5° for the STS3215
   family, better than the ±1° currently modelled. The SCS0009 has no bearing
   and a POM horn, so expect worse. Measure, do not assume.
5. **Measure bus command delay** and update `delay_min_lag`/`delay_max_lag`.
   AGENTS.md is explicit that the delay is part of the policy's world: without
   it velstand stands still in the CPU rehearsal.
6. **Brownout test.** Walk while logging each servo's reported input voltage —
   both families report it, so this needs no extra hardware. If the head's 6 V
   buck dips when the legs draw current, the head servos reset mid-gait. This
   is the specific risk the split rails introduce.
7. **Thermal soak.** Walk for ten minutes, then read temperature off the bus —
   both families report it (ST address 63; factory limit 70 °C at address 13).
   What to watch for is not a shutdown but a **derate**: sustained torque above
   80% for 2 s drops the servo to 20% holding torque. Log the servo status byte
   (address 65) next to temperature, or a derate reads as a policy failure.

### Pre-flight, before the first policy run

Each of these has dropped somebody's robot:

- **Bus scan**: exactly 15 servos, 15 unique IDs. Duplicates on a half-duplex
  bus produce garbage that looks like a flaky connector.
- **Direction check**: command each joint +5° alone and confirm the encoder
  reads +5°. One inverted joint is an instant faceplant, and it looks like a
  policy bug.
- **Zero offsets**: command HOME, measure each joint, compare against the
  model's HOME. The ST3215-HS has a one-key mid-point calibration; use it.
- **Rail voltages** under load, measured at the servo, not at the battery.
- **Travel check**: drive each joint slowly to both commanded limits and
  confirm it arrives without the servo reporting a position error — the
  physical confirmation of the Tier 1 travel test.

---

## Known gaps

- **Encoder quantization vs observation noise.** Training adds ±0.001 rad to
  joint positions, but the SCS0009 quantizes at 0.0051 rad — the head joints
  train on position data ~5× finer than the robot can produce. The legs are
  fine (ST3215-HS steps at 0.0015 rad). Fixing it properly needs per-joint
  observation noise. Tracked by the strict-xfail test.
- **Servo collision geoms are still XL330-sized.** The new servo is 45×25×35 mm
  against 20×34×26, so self-collision in sim is optimistic. The CAD envelopes
  in `cad/servo_cad.py` exist to check this against the real assembly.
- **Mass attribution is cruder than the CAD's.** The retarget adds each servo's
  mass delta to the body its joint actuates, but the real CAD splits a servo
  across the joint — its case on the parent, its horn on the child. `hip_l` is
  6.2 g in the stock model and plainly never held a whole 18 g XL330. Totals
  are right; the distribution is slightly distal-heavy, which makes the torque
  numbers *conservative* — the safe direction. Resolved by regenerating from
  CAD.

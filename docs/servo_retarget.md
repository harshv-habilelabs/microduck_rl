# Servo retarget: XL330 -> Waveshare ST3215-HS + Feetech SCS0009

> **HISTORY (marked 2026-12-20).** This file describes earlier builds and plans (battery pack, XL330 servos, old
> masses, delays and gait periods). Do not take numbers from it: the robot's numbers are in
> `src/mjlab_microduck/robot/robot_facts_nobatt.json`, the roles and the plan in `AGENTS.md`.

> **Motor models (2026-12-08).** Training and the viewer now simulate ST3215-HS
> and SCS0009 by default, built from published data and datasheets, not from a
> bench fit of these parts. Sources and scaling: `src/mjlab_microduck/motors/__init__.py`.
> `MICRODUCK_XL330=1` (training) or `--motors xl330` (viewer) restores the old
> motors. Statements below that training still models XL330 are out of date.

## ST3215-HS robot fit (2026-12-19)

The leg/neck model is now fitted on the robot (`scripts/servo_kpcmp_fit.py`,
result + losses in `bench_params/st3215hs/m6_robot_fit_20261219.json`, applied in
`motors/st3215hs.json` and `motors/__init__.py`). ONE physical parameter set; only the
P register differs between P16 and P32.

**What the robot showed** (`deploy/calibrate_20261219_110540.csv`, 'load' register = PWM duty):
duty = 2.15 x error [rad] at P16 (0.755 x the STS3215 gain; `_ST_ERROR_GAIN`); after a
step the duty starts moving 20 ms after the command (p10 17, p90 25 ms) and then
ramps at ~5.7 duty/s, which is why the 8 deg / 4 Hz sine loses a third of its
amplitude. The old model had neither the slew nor that dead time.

**Model changes:** `FeetechActuator` gained the firmware current limit (1.5 A,
register 28 = 230; BAM's duty-window limiter) and a PWM slew limit (4.57 duty/s
fitted). The slew makes it stateful: `reset_slew` (called by
`FrictionDRBamActuator.reset` per env in warp; on CPU a step with dt <= 0 after
`mj_resetData` resets it). Command delay 20-50 ms (`DELAY_*_LAG` 4-10). Fitted:
kt 1.097, R 2.75, armature 0.0050 (servo_specs' 0.0051 estimate confirmed; the old
json had 0.0042), friction_base 0.051, friction_viscous 0.034 (includes the D=32
term), load friction x1.10, dead time 17.4 ms.

| RMS error, deg (segment means removed) | old model | fit |
|---|---|---|
| standing, train (P32 + P16 batteries, joints) | 0.41 | 0.21 |
| standing, valid: kpcmp P16 / P32 / P16 | 0.73 / 0.33 / 0.73 | 0.20 / 0.14 / 0.20 |
| standing, valid: P16 squat sines (131135) | 0.72 | 0.33 |
| in air, left leg (train) | 2.59 | 0.59 |
| in air, right leg (valid) | 2.44 | 0.65 |

In air, mean over 8 joints (real / old / fit): 4 Hz gain 0.69 / 0.98 / 0.66, lag
120 / 63 / 115 ms; step dead time 46 / 27 / 37 ms, top speed 2.0 / 2.3 / 1.8 rad/s.
The current limit does not bind anywhere in these logs (duty stays < 0.34); it
caps the torque at 1.5 A x kt = 1.65 N.m, which matters because the fitted R
alone would allow 4.8 N.m at stall. Without it the data cannot pin R.

**Stand-policy check** (`scripts/servo_stand_osc_check.py`, the P16-trained stand
ONNX, 3 seeds x 90 s): at the old 10-30 ms delay neither the old nor the fitted
model oscillates at P32. With a fixed 35-40 ms obs-to-servo delay (servo 17-25 ms
+ 11-20 ms of harness work per tick, both measured) P16 stays calm and P32 goes
into bursts (up to 12 deg leg p2p, 4.9 deg/tick target jumps, in 1-2 of 3 seeds),
the robot's pattern but milder than on the robot (49 deg, 14 deg/tick).

**Why a PWM slew and not something else:** same data and loss, best found: BAM
params + dead time only 1.23 (it pushes the armature to 0.028, 6x, to fake the
slew), a rate-limited internal setpoint (BAM's STS3215 style) 0.95, a first-order
lag on the duty 1.24, the PWM slew 0.46.

**Consequence for existing policies:** a slew of ~4.6 duty/s means a full PWM
reversal takes ~0.4 s. The deployed no-battery phase walk (knee targets 56 deg
p2p) falls within 0.7 s on the refit model (`scripts/servo_walk_check.py`; it
walks without the slew), and the battery lightdr walk does too
(`test_closed_loop_walks_and_ramped_stop_holds` is xfail until a retrained
policy replaces it). Every policy must be retrained on this model. If the robot
walks clearly better than that with those policies, the slew is overstated at
large amplitudes (the fit only saw 8 deg in the air and small squats).

**Not fitted / open:** the foot hull (`scripts/servo_flat_foot.py`): in the sim each
foot touches the floor on its inner edge with a 0.7 mm crown about 2 mm behind
the CoM, so front/back ankle sway tips the sim back (held out of the fit). The
neck_pitch servo (no neck data). Currents near the limit.

> Part of the retarget. For the consolidated plan, the critical path and
> what is still unmeasured, see [`ROADMAP.md`](ROADMAP.md).

Status of the move off Dynamixel XL330. **This model is for design validation
only. Do not put a policy trained on it onto the robot** until the BAM section
below is done — the masses are right but the actuator dynamics are still XL330's.

## The build (15 servos)

| Joints | Servo | Count |
|---|---|---|
| 10 leg joints + `neck_pitch` | Waveshare **ST3215-HS** | 11 |
| `head_pitch`, `head_yaw`, `head_roll`, **jaw** | Feetech **SCS0009** | 4 |

The jaw is **not** an RL joint. The runtime drives it directly; it would
otherwise become a 15th action and break the 61D obs contract that makes
policies hot-swappable. Its 13.2 g sits on the `jaw_soft` body.

| | XL330-M288-T | ST3215-HS | SCS0009 |
|---|---|---|---|
| Stall torque | 0.52 N·m @5V | **1.96 N·m** @12V | 0.226 N·m @6V |
| Rated torque | ~0.10 N·m | ~0.39 N·m | **0.069 N·m** |
| No-load speed | 103 rpm | **106 rpm** | 100 rpm |
| Mass | 18 g | **68 g** | 13.2 g |
| Supply | 3.7–6 V | **6–12.6 V** (3S) | **4–7.4 V** (6 V buck) |
| Travel / steps | 360° / 4096 | 360° / 4096 | **300°** / 1024 |
| Stall current | 1.47 A | 2.4 A | 1.0 A |

Speed is the headline: 106 rpm vs 103. The leg-swing bandwidth the gait depends
on is unchanged, which is why this swap is viable at all. (The ST3020 — 25 kg·cm
but 60 rpm — would not have been.)

## Done

`scripts/retarget_servos.py` (re-runnable; edit `robot/servo_specs.py` and rerun):

- `chosen_actuator` class -> ST3215-HS; new `chosen_actuator_small` -> SCS0009.
- The three head joints and their `<position>` actuators use the small class.
- `head_yaw` clipped **±170° -> ±145°**. The SCS0009 only travels 300°; the old
  range needed 340° and would have driven the joint into its hard stop.
- Body masses and inertias updated. Total **737 g -> 1286 g**.

Verified: all 9 scenes compile, `nu=14` preserved, 284 tests pass, smoke test runs.

### Static torque headroom (HOME pose, patched model)

| Joint | Worst case | % of stall | Headroom |
|---|---|---|---|
| hip_roll (stance) | 0.301 N·m | 16.6% | 6.0× |
| knee (stance) | 0.225 N·m | 12.4% | 8.1× |
| head_pitch (swing) | 0.028 N·m | 12.5% | 8.0× |
| everything else | < 0.03 N·m | < 2% | > 80× |

Comfortable. Walking adds dynamic load of roughly 3× static, so the legs still
sit near half of stall at worst. The one caveat: at **full 90° head pitch**
`head_pitch` needs 0.088 N·m = **1.3× the SCS0009's rated torque** (39% of
stall). It holds, but it will heat up if parked there. Either cap head pitch in
the command ranges or take mass out of the 189 g `jaw_soft` body.

## Blocked on the new CAD

The generator cannot touch geometry, and these are wrong until it comes from
`onshape-to-robot`:

1. **Link lengths and joint origins.** ST3215-HS is 45.2×24.7×35 mm against the
   XL330's 20×34×26. The brackets and therefore the kinematics must change.
2. **Inertia tensors.** Currently the old tensor scaled by the mass ratio. That
   is right only if the added mass is distributed like the body already was —
   it is not, a servo is a dense block.
3. **`*_servo_collision` geoms** on the allcollisions model are still
   XL330-sized. VelStand's servo-impact sensor reads these.
4. **The rollers model** retargeted only 12 of 14 bodies — its ankle assemblies
   differ. Treat the skate tasks as not retargeted.

Design guidance for the CAD: the robot is now **1.75× heavier with the same
foot size**, and the head is 280 g of a 1286 g robot (22%, down from 38%).
Keep the ankle-to-CoM horizontal offset at least as small as it is now, since
ankle torque scales directly with it.

## Blocked on bench measurement — the BAM actuator model

**This is the gating item for sim2real.** `robot/microduck_constants.py` still
configures BAM as XL330:

```python
_BAM_ACTUATOR_KWARGS = dict(
    motor_name="xl330", model="m6",
    per_joint_motors=METAL_GEAR_PER_JOINT_MOTORS,   # XL330 metal/plastic mix
    kp_fw=200.0,                                     # Dynamixel firmware P gain
    vin_range=(6.5, 8.2),                            # 2S LiPo
    delay_min_lag=3, delay_max_lag=6,                # Dynamixel bus timing
)
```

Every one of those is now wrong. BAM ships `feetech_sts3215_7_4V/m1.json` and an
`STS3215Actuator`, which is the closest starting point, but it is the **standard**
STS3215 (30 kg·cm / 45 rpm) at **7.4 V**, fitted only to the `m1` friction model —
not the HS gearing at 11.1 V, and the repo uses `m6`. There is **no SCS0009 model
at all**. These must be fitted on the test bench (`robot/xl330_test_bench/`,
`scripts/validate_bam_testbench.py`), not guessed: fabricated actuator parameters
are exactly the failure mode that produces a policy which walks in the viewer and
falls over on hardware.

Datasheet-derived starting points are in `robot/servo_specs.py`, each tagged
DATASHEET / DERIVED / ESTIMATE. The `armature` values are ESTIMATE and matter a
lot — ST3215-HS is ~0.0051 against XL330's 0.0018, roughly 3× the reflected
inertia, which makes the joints materially more sluggish.

### The two-rail problem

AGENTS.md says, correctly for the old hardware:

> **Servo models are per joint, in ONE actuator group.** Never split them into
> two BAM actuator groups: each group samples its own battery voltage and sag,
> so the joints would run on two different batteries.

**The new build really does have two rails.** The ST3215-HS legs run off the 3S
pack (9.9–12.6 V, sagging under load); the SCS0009 head runs off a 6 V buck,
which is *regulated* and therefore does not sag with leg current. Modelling both
from one `vin` is now the physically wrong choice, in a way it was not before.

Two options, neither free:
- **Two actuator groups** — physically right, but contradicts the invariant and
  the group-level voltage DR was written assuming one battery.
- **Per-joint `vin`** — keeps one group; needs a BAM change, since `vin_range`
  is sampled per group.

Resolve this before fitting, because the fit depends on which voltage each servo
sees. Also re-measure `delay_min_lag` / `delay_max_lag`: the Feetech bus at
1 Mbps is not the Dynamixel bus, and AGENTS.md notes the command delay is part
of the policy's world.

## CAD routes

There is **no CAD MCP connector available** — the registry has nothing for
Onshape, FreeCAD or anything equivalent. Two routes that do work:

### Route A — Onshape + onshape-to-robot (production path)

The stock CAD is a public Onshape document, already wired up:

```
https://cad.onshape.com/documents/804927696f06d877f3f1803e/w/5b75db19292e71970de02dee/e/ef6e972847fec8d82570b35e
```

`config_mjcf_*.json` drives `onshape-to-robot`, which pulls meshes **and mass
properties** straight from the CAD and emits the MJCF. Onshape is free for
public documents. This is the right path for the real redesign: edit the
assembly, run the exporter, and the inertia problem solves itself.

`onshape-to-robot` is not currently installed (it was a build-time tool, not a
runtime dep). It needs free API keys from Onshape's developer portal. The
model-editing itself is UI work that has to be done by hand.

### Route B — build123d code-CAD (scriptable end to end)

`cad/servo_cad.py`, verified working here (build123d 0.13.0, OpenCASCADE
kernel, installs clean on macOS arm64). Parametric Python in, STEP + STL out,
**plus exact MJCF `<inertial>` elements** — which is the same gap Route A
closes, reachable without the Onshape round trip:

```bash
uv run --with build123d python cad/servo_cad.py --out cad/out
```

Produces servo envelopes for both parts (useful immediately for clearance
checks against the existing assembly) and an example bracket. Measured output:

| Part | Volume | Mass | Watertight |
|---|---|---|---|
| ST3215-HS envelope | 40,650 mm³ | 68 g (datasheet-pinned) | yes |
| SCS0009 envelope | 7,692 mm³ | 13.2 g (datasheet-pinned) | yes |
| example U-bracket | 1,771 mm³ | 2.2 g PETG | **no** — example only |

`mjcf_inertial()` takes a solid plus either a known mass (a bought servo) or a
material density (a printed part) and emits the MJCF element directly. The
tensors were checked against the closed-form box result and agree.

**Practical split:** Route B for the new brackets, Route A for the assembly.
The shells, feet and head mostly carry over; it is the servo mounts that have
to change, and those are exactly the parts code-CAD handles well.

### Dimensions confirmed from the Feetech datasheet

Section 6 of the STS3215 product specification (the ST3215-HS shares the shell):

| | Value |
|---|---|
| Body | 45.2 × 24.7 × 35 mm |
| Horn spline | 25T, OD 5.9 mm |
| Screws | M3×6 |
| Gear ratio | **1/345** (standard STS3215) |
| Backlash | **±0.5°** |
| Bearing | ball bearings |
| Case / gears | PA+GF / copper |
| Mass | 55±1 g standard; Waveshare lists 68 g for the HS |

Two things fall out of this:

- **The 1/345 ratio independently confirms the armature estimate.** At 15,525
  rpm rotor speed the HS variant's 106 rpm implies ~146:1, giving
  0.0284 × (146/345)² = **0.00509** — essentially the 0.0051 in
  `servo_specs.py`, which was derived a different way.
- **Backlash is ±0.5°, better than the ±1° currently modelled**, so the
  Backlash task variants are now pessimistic for the legs rather than
  optimistic. The SCS0009 is the opposite case: no bearing and a POM horn, so
  expect worse than ±1° on the head.

**Still needs calipers:** the mounting hole pattern. Section 9 "Outside
Dimension" of the datasheet is a flat image with no text layer, so the bolt
positions cannot be read out. Everything in `cad/servo_cad.py` tagged ESTIMATE
(`shaft_from_end`, `ear_thickness`, `ear_width`) is waiting on that
measurement; they are named constants at the top of the file, so correcting
them is a one-line change plus a rerun.

## Checklist

- [x] Servo spec table with provenance (`robot/servo_specs.py`)
- [x] MJCF masses, inertias, actuator classes, `head_yaw` clip
- [x] Scenes compile, tests pass, smoke test runs
- [x] CAD toolchain working (`cad/servo_cad.py`, build123d -> STEP/STL + MJCF inertials)
- [ ] Measure the servo bolt pattern with calipers -> fix the ESTIMATE constants
- [ ] New CAD -> regenerate MJCF (geometry + true inertias + collision geoms)
- [ ] Decide one-group vs two-group BAM for the split rails
- [ ] Bench-fit BAM `m6` for ST3215-HS @11.1 V
- [ ] Bench-fit BAM for SCS0009 @6 V
- [ ] Re-measure bus command delay
- [ ] Re-measure backlash (SCS0009 has no bearing + a POM horn — expect more)
- [ ] Retune `action_scale`, torque/energy penalties, air-time targets for 1.29 kg
- [ ] Power wiring: 11 × 2.4 A stall worst case

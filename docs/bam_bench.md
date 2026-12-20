# BAM bench: identifying the ST3215-HS and SCS0009

> **HISTORY (marked 2026-12-20).** This file describes earlier builds and plans (battery pack, XL330 servos, old
> masses, delays and gait periods). Do not take numbers from it: the robot's numbers are in
> `src/mjlab_microduck/robot/robot_facts_nobatt.json`, the roles and the plan in `AGENTS.md`.

Produces the actuator models that `docs/servo_retarget.md` lists as the gating
item for sim2real. Until this is done, the retargeted model has correct masses
but XL330 actuator dynamics, and **no policy from it should go on the robot**.

Fabricated actuator parameters are the classic way to get a policy that walks in
the viewer and falls over on hardware. Measure; do not guess.

## What you need

- 1x ST3215-HS and 1x SCS0009 (spares — these get hot and worn)
- A serial bus adapter. Waveshare's "Bus Servo Adapter (A)" covers both; any
  half-duplex TTL adapter works.
- **Two supplies**: 11.1 V (3S or a bench supply) for the ST3215-HS, 6 V for the
  SCS0009. A bench supply with a current readout is much better than a battery —
  it holds voltage steady, and `vin` in the log must be the voltage the servo
  actually saw.
- A rigid arm and a known mass. Mass on a kitchen scale, length measured axis to
  mass centre. Both go straight into the gravity term, so a 5% length error is a
  5% torque error in every fit.
- A clamp. The servo body must not move; any flex is read as joint compliance
  and absorbed into the friction parameters.

> **Never put the SCS0009 on the 11.1 V rail.** Its absolute maximum is 7.4 V.
> Wire and label the two rails separately before powering anything.

## Sizing the arm

The self-test doubles as a sizing tool — try a geometry before you build it:

```bash
uv run --extra bench python scripts/bench_selftest.py --servo scs0009 --mass 0.07 --length 0.10
```

It prints the horizontal gravity torque as a percentage of stall, then simulates
a servo with known parameters, fits it, and reports how well they came back.

**Record two geometries per servo.** They identify different things, and one
alone leaves part of the model unconstrained:

| Arm | Purpose | Target |
|---|---|---|
| **Heavy** | friction (`friction_base`, `friction_viscous`, `armature`) | 20–35% of stall |
| **Light** | `kt` and `R` | 5–10% of stall |

Why: `kt` and `R` only separate when back-EMF (`kt · dq`) is a large fraction of
the supply, which needs speed, which needs a light arm. On synthetic data the
ST3215-HS recovers all parameters to ~0.2% — its back-EMF reaches ~10.5 V of an
11.1 V supply. The SCS0009 only reaches ~2 V of 6 V, and `kt`/`R` stay 30–70%
off even though the trajectory itself fits to 0.35°. A heavy arm alone makes
that worse, not better.

Starting points:

| Servo | Heavy arm | Light arm | Rail |
|---|---|---|---|
| ST3215-HS | 250 g @ 15 cm (~0.37 N·m, 20%) | 100 g @ 10 cm (~0.10 N·m, 5%) | 11.1 V |
| SCS0009 | 70 g @ 10 cm (~0.07 N·m, 30%) | 30 g @ 5 cm (~0.017 N·m, 7%) | 6 V |

## Step 0 — probe

Read-only. Moves nothing. Do this before anything is allowed to swing.

```bash
uv run scripts/bench_record.py --servo st3215hs --port /dev/ttyACM0 --probe
```

Check that `present_position` is in **radians**. If it reads like raw steps
(0–4096) or degrees, your rustypot build is not converting and every recording
will be silently wrong. Check `input_volts` matches the intended rail.

## Step 1 — record

Each run writes one BAM log. Record **every trajectory at two kp values** so the
fit has a held-out validation set, otherwise the score is in-sample only and
tells you nothing about generalization.

```bash
for traj in lift_and_drop sin_time_square sin_sin up_and_down; do
  for kp in 8 32; do
    uv run scripts/bench_record.py --servo st3215hs --port /dev/ttyACM0 \
      --mass 0.25 --length 0.15 --arm-mass 0.03 --vin 11.1 --kp $kp \
      --trajectory $traj --logdir data/st3215hs/raw
  done
done
```

Then repeat the whole block with the light arm, updating `--mass`/`--length`.

- `lift_and_drop` — gravity drop with torque off. The main friction signal.
- `sin_time_square` — accelerating sinusoid. Excites velocity terms and back-EMF.
- `sin_sin`, `up_and_down` — mixed frequencies and slow sweeps.

### Thermal protection

Both servos report temperature and both have firmware overload protection.
Waveshare's [ST-series memory table][st-mem] gives address 63 (0x3F) as a
read-only current temperature in °C, with a read/write **maximum temperature
limit at address 13, factory-set to 70 °C**. The recorder's 65 °C abort arms on
both families; `--probe` confirms it before anything moves.

If a servo does *not* answer address 63, something is wrong — firmware, wiring,
or a clone — and the recorder refuses the run rather than arm a guard that is
measuring nothing. `--no-temp-sensor` overrides that and makes *you* the
thermal protection: IR thermometer, stop by hand at 60 °C.

**The protection you will actually hit is torque, not temperature.** Address 36
trips overload protection at 80% of maximum torque sustained for the 2 s at
address 35, and the servo then *derates to the 20% holding torque at address
34* — it does not cut out. A leg that quietly drops to 20% torque mid-gait
looks exactly like a policy failure. Protection current (address 28) defaults
to ~3.3 A, above the 2.4 A stall, so that path rarely trips first.

Record the as-shipped values of addresses 13, 28, 34, 35 and 36 before changing
anything: they are the envelope the policy has to live inside.

[st-mem]: https://docs.waveshare.com/Memory_Map_Explanation/ST_Servo_Memory_Map_Explanation

Torque is disabled on exit. **Let the servo cool between runs** —
friction drifts with temperature, and a hot servo produces parameters that do
not describe the cold one the policy will actually meet.

## Step 2 — fit

```bash
uv run --extra bench python scripts/bench_fit.py --servo st3215hs \
    --raw data/st3215hs/raw --logdir data/st3215hs/processed \
    --model m6 --trials 20000 --validation-kp 8
```

`--extra bench` pulls in optuna and cmaes, which are deliberately not in the
default install so HF Jobs stays lean.

Use `m6` — it is what the repo's actuator config expects. It has 18 parameters,
so it needs a real trial budget: 2000 trials converged `m1` (8 parameters) to
0.2% on synthetic data; `m6` on noisy real data wants 20k+. Run it overnight.

Output lands in `bench_params/<servo>/m6.json`.

## Step 3 — install

Point the BAM actuator cfg in `robot/microduck_constants.py` at the fitted file
and remove the STALE banner. Both the `vin` and `kp` used at record time are
baked into each log, so one fitted model covers every voltage you recorded at.

**Resolve the two-rail question first** (see `docs/servo_retarget.md`): the
legs sag with the 3S pack under load, the head sits behind a regulated 6 V buck
and does not. One BAM actuator group samples one battery, so modelling both from
one `vin` is now physically wrong. Decide between two groups and per-joint `vin`
before wiring the fits in, because it changes which voltage each fit represents.

Also re-measure `delay_min_lag` / `delay_max_lag`. The Feetech bus at 1 Mbps is
not the Dynamixel bus, and AGENTS.md is explicit that the command delay is part
of the policy's world.

## Step 4 — validate

```bash
uv run scripts/testbench_sim2real.py   # compare sim against the recordings
uv run scripts/infer_policy.py --walking out.onnx --new-cmd-obs --debug --save-csv cmp.csv
```

Judge by **mean position error in radians**, not by whether individual
parameters look plausible. Parameters trade off against each other; the
trajectory is what the policy actually experiences.

## Checking the harness itself

No hardware needed. Simulates a servo with chosen parameters, writes it out as a
recording, fits it back, and reports recovery:

```bash
uv run --extra bench python scripts/bench_selftest.py --servo st3215hs --model m1 --trials 2000
```

A green run means the registration, log schema and fit plumbing are correct. It
does **not** mean BAM models your real servo well — only a bench shows that.

## Gotchas

- **The SCS0009 has no `mode` register.** The recorder skips it; that is normal.
  It also reports no current, so `load` is whatever `present_load` gives.
- **`error_gain` for the SCS0009 is derived, not measured.** BAM's 0.166 for the
  STS3215 came from an oscilloscope; ours is scaled by encoder resolution
  (1024 steps/300° against 4096/360°, so ×0.300). The free `error_gain_ratio`
  absorbs the remainder during the fit, but if the fit pins it at a bound,
  measure the real gain.
- **`armature` matters more than it looks.** The ST3215-HS estimate is ~0.0051
  against the XL330's 0.0018 — roughly 3× the reflected inertia, which makes the
  joints materially more sluggish. Getting this wrong shows up as a policy that
  is too twitchy on hardware.
- **Backlash is a separate measurement.** The Backlash task variants assume ±1°,
  measured on XL330 metal gears. The SCS0009 has metal gears but no bearing and
  a POM horn, so expect more.

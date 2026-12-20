# Bracket design for the ST3215-HS / SCS0009 build

> **HISTORY (marked 2026-12-20).** This file describes earlier builds and plans (battery pack, XL330 servos, old
> masses, delays and gait periods). Do not take numbers from it: the robot's numbers are in
> `src/mjlab_microduck/robot/robot_facts_nobatt.json`, the roles and the plan in `AGENTS.md`.

Companion to `docs/servo_retarget.md`, which covers the model side. This one
answers: **does the new servo fit the existing skeleton, and what has to be
redrawn?**

Tools: `cad/fit_check.py` (interference), `cad/brackets.py` (parts), both on
build123d. Neither touches the MJCF.

## The answer

**The legs survive. The hip cluster does not.**

`cad/fit_check.py` reads joint anchors and axes out of the MJCF, puts a servo
envelope on each joint, and measures overlap. Each servo may spin freely about
its own joint axis, so the tool searches those angles (coordinate descent)
before declaring anything impossible.

| | baseline | after orientation search |
|---|---|---|
| total interference | 39,399 mm³ over 14 pairs | **12,725 mm³ over 7 pairs** |

Rotation alone fully resolves:

- `hip_pitch -> knee` (2,362 mm³ -> 0) — **the thigh is fine as-is**
- `knee -> ankle` (842 -> 0) — **the shin is fine as-is**
- `neck_pitch -> head_pitch` (1,050 -> 0)
- `hip_yaw x knee` (250 -> 0)

That matters more than it sounds: the thigh and shin are the long links that
set leg length, stance and the whole walking geometry. They do not have to
change.

### What has to grow

Solved numerically — the separation at which overlap reaches zero with both
servos free to rotate:

| link | now | needs | grow by |
|---|---|---|---|
| `hip_yaw -> hip_roll` | 20.7 mm | **36.7 mm** | **+16.0** |
| `hip_roll -> hip_pitch` | 31.1 mm | **37.1 mm** | **+6.0** |
| `head_yaw -> head_roll` | 23.0 mm | 25.0 mm | +2.0 |

The hip is the problem: three mutually perpendicular 45.2 × 24.7 × 35 servos
packed inside ~31 mm. The XL330 is 20 × 34 × 26, less than half the volume, so
the stock hip simply has no room.

Consequences to carry into CAD:

- `hip_yaw -> hip_roll` runs mostly **+X and -Z** (anchors 6.0,17.5,115.0 ->
  22.5,17.5,102.5). Growing it 16 mm pushes hip_roll forward and down, which
  changes effective leg length — budget for it in the thigh or trunk height.
- `hip_roll -> hip_pitch` runs mostly **+Y** (lateral). Growing it 6 mm widens
  the stance about 10 mm overall.
- `head_yaw -> head_roll` at 13 mm³ is barely touching; 2 mm of clearance or a
  slightly slimmer bracket wall clears it.

### Caveat worth knowing

`servo_envelope()` centres the servo body on the joint plane. Where the body
sits **along** its own axis is a further design freedom this search does not
explore, and using it could reduce the hip numbers. So **+16.0 mm is an upper
bound**, not a hard requirement. Worth a second pass once the hip layout is
drawn.

## Parts

`cad/brackets.py`. Every part is checked against the servo it mates with before
export, so a clashing part fails loudly rather than producing a bad STL.

| part | volume | mass (PETG) | fit | watertight |
|---|---|---|---|---|
| `st3215hs_cradle` | 18,621 mm³ | 23.6 g | ok | yes |
| `st3215hs_horn_plate` | 1,109 mm³ | 1.4 g | ok | yes |
| `scs0009_cradle` | 7,028 mm³ | 8.9 g | ok | yes |
| `scs0009_horn_plate` | 457 mm³ | 0.6 g | ok | yes |
| `shin_knee_to_ankle` (49.4 mm) | 24,307 mm³ | 30.9 g | ok | yes |

The four primitives are general and verified. The composite `link()` only
models **parallel joint axes**, so it is valid for the shin and not for the hip,
whose axes are mutually perpendicular — the other links report a clash because
the next servo's cradle runs into the previous servo's body, which is the same
interference the fit check found. The real hip bracket needs the solved 3D
orientations, not a 1-D offset.

### Mass warning

A 23.6 g cradle is a third of the servo it holds. Ten of them is ~236 g on a
robot already at 1286 g. These are solid-walled first cuts: add lightening
cutouts, or drop `wall` from 2.6 mm, before committing. `cad/servo_cad.py`
reports exact mass for any variant, so this is cheap to iterate.

## Calipers first

Structure is right; several hole positions are not. All ESTIMATE, all named
constants at the top of their file:

- `BOLT_CIRCLE` in `brackets.py` — horn bolt circle diameter and hole count
- `shaft_from_end`, `ear_thickness`, `ear_width` in `servo_cad.py`

The Feetech datasheet's section 9 "Outside Dimension" is a flat image with no
text layer, so these cannot be read off it. Measure one servo, change the
constants, rerun both scripts.

## Reproducing

```bash
uv run --with build123d --with mujoco python cad/fit_check.py --optimize --step 20
uv run --with build123d python cad/brackets.py --out cad/out
```

`fit_check.py --export cad/out/layout.step` writes the whole placed-servo
layout as a single STEP for viewing in Onshape or any CAD tool.

> Implementation note: measure overlap with the `&` operator, never
> `Shape.intersect()` — the latter returns a `ShapeList` with no `.volume`, so
> reading volume off it silently yields 0 and every pair looks clear. That bug
> made the first run of this analysis report a perfectly clean robot.

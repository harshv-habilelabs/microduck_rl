# Head + neck brief (above `neck_pitch`)

> **Status 2026-12-08: designed** in `cad/head/` and built into the sim. Kept
> from the original: the joint chain and axes, and the look (the Pollen shell
> at 0.95 scale). New: the neck servo's case is the neck link (the trunk shells
> bolt to both its horns); an arm on its top holds the head_pitch horn 60 mm up;
> the head_pitch SCS0009 lies in a pod under the head, whose top carries the
> head_yaw horn; the head_yaw SCS0009 stands in the head with an L bracket for
> the head_roll horn; head_roll and jaw SCS0009s, Pi Zero 2 W (flat under the
> crown), camera board, speaker in the head. 181 g above head_pitch, CoM 29.5
> mm from its axis: **5.3 g.m, over the 4.9 g.m budget below** (77 % of the
> continuous rating with the head tipped 90 deg; small when upright). Picture:
> `docs/img/head_design.png`. The rest of this file is the original brief.
>
> **Update 2026-12-09 (electronics):** Radxa Zero 3W replaces the Pi Zero 2 W
> (same 65 x 30 footprint); a Radxa Camera 8M 219 (IMX219, own lens, PCB
> 32 x 32) sits right behind the face camera opening, optical axis +x at y 0,
> z 136 (the Pollen M12 holder and lens are gone); a 24 x 40 mm 4 ohm 2 W slim
> speaker with a WeAct I2S PCM5100A amp board on it; an INMP441 mic behind the
> face on the +y side. **No ToF**: the face's second window has no sensor
> behind it (the `tof` site stays for sim/tof.py). No buzzer. Masses are
> ESTIMATES (`LUMP_G` in cad/build_mjcf.py). Now **188.8 g above head_pitch,
> CoM 29.8 mm from its axis: 5.62 g.m** = 0.055 N.m with the head tipped 90 deg,
> **80 % of the 0.0686 N.m continuous rating** (115 % of the 4.9 g.m budget,
> which is set at 70 % of continuous). `cad/head/check_head.py`: fit OK; one
> motion hit that predates this change (pod_sleeve into the bottom shell,
> 6 mm2, only at head_yaw -75 with head_roll -20 together).

The assembly archive stops at `neck_pitch`. Everything above it — three
SCS0009 servos, their brackets, the shell, the jaw — still has to be designed.
This is the envelope it has to land inside. It is a constraint sheet, not a
design: the shape is the CAD person's call.

Source of every number here: `cad/extract_kinematics.py` (geometry, from the
STLs) and `robot_walk.xml` + `servo_specs.py` (masses and servo ratings).

## 1. Mounting interface

The head bolts to the `neck_pitch` servo horn.

| | value |
|---|---|
| `neck_pitch` axis point | (8.87, −2.83, 159.22) mm, assembly frame |
| axis direction | X (pitch) |
| horn | outboard end, ⌀19.9 mm disc |
| servo below it | ST3215-HS — plenty of torque, not a constraint |

Assembly frame: X left-right, Y fore-aft, Z up.

The X value above is where the *horn* sits, not where the joint is. `head_pitch`
rotates about X, so the whole X line is the axis and a point on it carries no
position information — the servo can be mounted anywhere along it. Only Y and Z
constrain the design. (This is the trap `axis_dist()` in the extraction
script exists to avoid. It is also why the hip_yaw gap was worth chasing and
this is not: yaw rotates about Z, so *its* X carried real information — and
chasing it showed the gap was a misplaced placeholder, not a robot defect.)

## 2. Joint chain the policy expects

Fixed by the trained policy — the order and the axes cannot change without
retraining:

```
neck_pitch (ST3215)  ->  head_pitch  ->  head_yaw  ->  head_roll
                         (SCS0009)       (SCS0009)     (SCS0009)
```

Plus a 4th SCS0009 for the jaw, which is **not** actuated by the policy
(`nu == 14`). It is cosmetic/voice-driven and can be wired and commanded
independently.

Travel limits — SCS0009 is a 300° servo, hard-limited:

| joint | policy range | fits in 300°? |
|---|---|---|
| head_pitch | ±90° | yes |
| head_yaw | ±145° (clipped down from ±170°) | only after clipping |
| head_roll | ±25° | yes |

SCS0009 envelope: 23.2 × 12.1 × 25.25 mm, 13.2 g each.

## 3. The actual constraint: head_pitch is over its continuous rating

SCS0009: **0.0686 N·m continuous** (0.7 kg·cm @ 6 V), 0.2256 N·m stall.

The current model's head is 241.9 g with its CoM 39.3 mm from the
`head_pitch` axis. Holding torque through the pitch range:

| head_pitch | hold torque | % of continuous |
|---|---|---|
| 0° | 0.0281 N·m | 41% |
| +15° | 0.0502 N·m | 73% |
| +30° | 0.0688 N·m | **100%** |
| +45° | 0.0827 N·m | **121%** |
| +60° | 0.0910 N·m | **133%** |
| ±90° | 0.0889 N·m | **130%** |

Past about +25° of pitch the servo is holding more than it is rated to hold
continuously. It will still get there — that is only 40% of stall — but it
will heat, and sustained overload on these parts ends in a derate or a
stripped POM horn. The other two are fine: head_yaw peaks at 41%, head_roll
at 13%.

This is a regression introduced by the servo swap, not a CAD problem. The
XL330-M288T it replaces has 0.52 N·m stall against SCS0009's 0.2256 — less
than half the torque in the same place.

### What the design has to hit

Budget to **70% of continuous** across the whole commanded range, which
leaves margin for the dynamic term (small — about 0.002 N·m — and for impact
when the robot falls, which is not small):

> **mass × CoM-offset ≤ 4.9 g·m**  (0.0049 kg·m)

| CoM offset from the head_pitch axis | mass ceiling |
|---|---|
| 20 mm | 245 g |
| 25 mm | 196 g |
| 30 mm | 163 g |
| 35 mm | 140 g |
| **39.3 mm (current)** | **124 g** |
| 50 mm | 98 g |

Current design is 242 g at 39.3 mm — roughly 2× the budget. Three ways out,
in order of preference:

1. **Shorten the arm.** Pulling the CoM from 39.3 to 20 mm fixes it outright
   with no mass loss. Mostly this means moving the camera, speaker and ToF
   back toward the pitch axis rather than out in the snout.
2. **Lose mass.** 124 g at the current offset. Thinner shell, lower infill,
   lighter speaker.
3. **Clip head_pitch travel** to about ±25°. Cheapest, but it costs the
   policy its head range, so it needs retraining and it's the last resort.

### Caveat on the 242 g — verify before designing to it

That mass comes from mesh volume × material density with **no infill
correction**, same as `PLA_INFILL_FACTOR` in `servo_specs.py` (currently 1.0 =
solid). A printed shell is lighter than this by its infill fraction, so 242 g
is an **upper bound**, possibly a loose one.

**Before anyone designs to the 124 g ceiling: put the existing head on a
scale.** If the real head is 150 g, the arm only needs to come in to 32 mm and
the redesign is minor. If it really is 242 g, option 1 is mandatory. This one
measurement decides how much work the head needs.

## 4. Fixed hardware the shell must carry

From the current model's head body: camera on an M12 lens holder, speaker, ToF
sensor, top and bottom shells, jaw. Sites the model places and that the new
design has to keep reachable:

| site | purpose |
|---|---|
| `head_camera` | camera optical centre |
| `tof` | ToF sensor face |
| `mouth_tip` | jaw tip |
| `head_imu` | **unused — see below** |

## 5. The IMU goes in the body, not the head

`head_imu` exists as a site in all eight MJCFs but nothing reads it: no
sensor, no Python, no config. All five IMU sensors
(`framequat orientation`, two gyros, velocimeter, accelerometer) attach to the
**body** `imu` site at (−0.021, 0.0000664, −0.0147) m.

There is one physical IMU and it belongs there. The head does not need a
mount, and the policy never wanted two.

## 5b. Compute goes in the head

Confirmed 2026-12-07, as on the original. That makes section 3 harder, not
easier: `head_pitch` is already at 133% of its continuous rating, and a board
plus its wiring adds mass at the far end of the lever. Put the board as close
to the pitch axis as the layout allows -- every mm of CoM offset costs budget
at `mass x offset <= 4.9 g.m`.

Torso note while you are at it: the 21 x 44 x 133 mm / 240 g battery does not
fit the torso in any orientation. Largest contiguous bay is ~76 x 33 x 48 mm
behind the hip motors, which holds ~180 g at that cell density.

## 5c. The battery pack is in the way of the head — measured from Battery.stl

The pack is no longer guesswork: `Battery.stl` and `BatteryHolder.stl` arrived
on 2026-12-07 and both are in the assembly frame. Measured:

- **Battery** 43.0 x 21.0 x 136.0 mm, bbox X -21.5..21.5, Y 55.4..76.4,
  Z 21.2..157.2. A perfect box (mesh volume is 100.0% of its bbox), so 240 g
  gives 1.954 g/cm^3.
- **BatteryHolder** printed, 8104 mm^3 -> 10.0 g of PLA.

It sits tucked INSIDE the rear bay in fore-aft terms, not bolted proud of the
back, and hangs 100 mm below the torso behind the legs.

**What this costs the head.** Driving every joint through its full range against
MuJoCo's contact detection, the only thing that reaches the pack is neck pitch:

| joint | travel | contact with the pack |
|---|---|---|
| neck_pitch | -90..+60 deg | **first touch at +54 deg, 4.7 mm deep at +60** |
| head_pitch / head_yaw / head_roll | full range | none |
| every hip, knee and ankle joint | full range | none (see below) |

So the head loses the last 6 degrees of neck pitch, and only the last 6. That is
a much smaller bite than it first looked — an earlier estimate of mine said
22.9 mm, but that was against a guessed pack position, before the STLs arrived.

**The legs are clear, and this was worth checking properly.** MuJoCo reports the
shank striking the pack from only 9 deg of hip yaw and 6.6 deg of hip roll. That
is NOT real: rotating the actual CAD leg parts about the actual hip axes through
their full travel, no leg vertex ever enters the battery's box. The leg
COLLISION MESHES in the model are still the original duck's shapes, and those
are what intersect. The contacts are excluded in the MJCF with a comment saying
why, and should be revisited when the leg collision meshes come from CAD.

**What we need from you.** Either shape the head so it clears the volume above
and behind the torso's rear wall at high neck pitch, or tell us to cap
neck_pitch at +54 deg in the model. 6 degrees is a cheap thing to give up, so
the cap is a perfectly reasonable answer — we just need it decided rather than
discovered after printing.

## 6. What we need back

1. Head mass once it exists, **weighed, not computed**.
2. CoM offset from the `head_pitch` axis.

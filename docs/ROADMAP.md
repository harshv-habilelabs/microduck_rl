# Retarget roadmap — the one plan

> **HISTORY (marked 2026-12-20).** This file describes earlier builds and plans (battery pack, XL330 servos, old
> masses, delays and gait periods). Do not take numbers from it: the robot's numbers are in
> `src/mjlab_microduck/robot/robot_facts_nobatt.json`, the roles and the plan in `AGENTS.md`.

Consolidates work done in five parallel sessions on branch `new-servos`. Read
this first; the documents it points at hold the detail.

**Status (2026-12-08): the sim is built from the CAD; nothing on the robot is
measured.** Geometry, joint axes, masses, inertia, collision shapes, leg joint
limits, the standing pose and the IMU site all come from the CAD now
(`cad/build_mjcf.py`, section 3g). Still not real: the motor (BAM) models, bus
timing, the total mass (no electronics in the CAD) and the neck/head (old
Microduck parts). A policy trained on this branch must not go on the robot, and
`uv run publish` refuses to let one. What the robot must match:
`docs/robot_settings.md`.

---

## 1. Where the work lives

Branch `new-servos` on `harshv-habilelabs/microduck_rl` (committed and pushed;
the Kaggle notebook trains from it). The table below is the original retarget
work; section 3g lists the CAD rebuild that superseded parts of it.

The whole tree, together: **332 passed, 5 skipped, 1 xfailed.**

| Area | Files | What it does |
|---|---|---|
| **Spec** | `robot/servo_specs.py` | Single source of truth. Datasheet / derived / estimate tagged per field. Holds `RETARGET_COMPLETE`, `RETARGET_BLOCKERS`, `assert_deployable()`. |
| **MJCF retarget** | `scripts/retarget_servos.py`, 9 × `robot/microduck/*.xml` | Single-pass generator (refuses a second run): new actuator classes, head joints reassigned to the SCS0009, head_yaw clipped to ±145°, masses and inertias rewritten. |
| **Bench (BAM)** | `bench/actuators.py`, `scripts/bench_{record,fit,selftest}.py`, `docs/bam_bench.md` | Registers `st3215hs` + `scs0009` with BAM; records on rustypot; fits; self-tests with no hardware. |
| **Guardrails** | `tests/test_servo_limits.py`, `publish/cli.py`, `scripts/servo_budget.py`, `docs/servo_guardrails.md` | Test-enforced invariants, the publish gate, duty-cycle/current budget. |
| **CAD** | `cad/{servo_cad,brackets,fit_check}.py`, `docs/bracket_design.md` | Servo envelopes, bracket interference search, fit checking. |
| **Design notes** | `docs/servo_retarget.md` | The build table, torque headroom, the two-rail problem, CAD routes. |

---

## 2. What is actually established

- **The swap is viable because speed survived.** ST3215-HS gives 3.8× the
  torque of the XL330 at essentially unchanged no-load speed (106 vs 103 rpm).
  A 25 kg·cm ST3020 at 60 rpm would not have worked.
- **Mass went 800 g → 1286 g** (+60%). Add ~236 g of brackets and it is ~1.5 kg
  — nearly double the robot the reward weights were tuned for.
- **The legs have ~6× margin.** Worst leg joint (hip_roll, stance) is 16.6% of
  stall; every leg joint is ≤25% of its continuous rating while holding.
- **head_pitch is the only marginal joint**: 43.5% of stall peak, 67% of rated
  RMS *while merely holding*. Walking will be several times that.
- **head_yaw was over-travel and is now clipped.** ±170° requested against a
  300° servo; a Tier 1 test caught it, and it is clipped to ±145°.
- **The bench pipeline works end to end.** On synthetic data the ST3215-HS
  recovers every parameter to ~0.2% with 0.00004 rad rollout error.
- **The jaw is the 15th servo and is deliberately not an actuator.** 15 servos,
  `nu == 14`; a jaw actuator would break the 61D observation contract that
  makes walk/stand/trick policies hot-swappable. Test-locked.

### Two things that will bite, both known

- **The SCS0009 cannot be fully identified on one pendulum.** Its back-EMF
  reaches only ~2 V of 6 V, so `kt` and `R` stay 30–70% off no matter how well
  the trajectory fits. The fix is two arm geometries per servo (heavy for
  friction, light for `kt`/`R`), already written into `docs/bam_bench.md`.
- **Firmware overload protection derates rather than cutting out.** Both
  servos report temperature (ST address 63; factory limit 70 °C at address 13),
  so thermal telemetry is fine — better than the XL330's, in fact. The risk is
  address 36: torque sustained above 80% for 2 s drops the servo to the 20%
  holding torque at address 34. A leg at 20% torque mid-gait looks exactly like
  a policy failure. Record the as-shipped protection values, then model that
  cap in training — imposing it only at runtime is the trained-without /
  deployed-with sim2real break AGENTS.md warns about.

---

## 3. The one unresolved design decision

**The build now has two power rails, and BAM models one.**

The legs run off a 3S pack that sags under load; the head sits behind a
regulated 6 V buck that does not. AGENTS.md forbids splitting BAM into two
actuator groups — each group samples its own battery voltage, so the joints
would run on two different batteries. That rule is correct for one rail and
wrong for this build.

This blocks nothing until the fits are installed, but it decides **which
voltage each fit represents**, so settle it before Step 4 below, not after.
Options, in rough order of preference:

1. **Per-joint `vin`** inside one actuator group — keeps one sampled battery
   for the legs, pins the head at 6 V. Needs a change in
   `actuator/friction_dr_bam.py`; the invariant's intent (one battery, one sag)
   survives.
2. **Two groups, correlated sag** — physically honest, but needs the sampling
   to be coupled or the invariant is genuinely broken.
3. **Measure first, decide after.** Tier 3's brownout test says whether the
   buck actually holds under leg current. If it dips, the head is on the
   sagging rail in practice and one group is right after all.

---

## 3b. Settled from the CAD (2026-12-06)

**Kinematics recovered.** `cad/extract_kinematics.py` reads all 11 joint axes
off the servo-envelope STLs. Left/right link lengths agree to 0.000 mm, which
is the validation: symmetry was never imposed, each side was measured from its
own mesh. Legs grew thigh 42.00 -> 57.18 mm (+36%) and shank 42.00 -> 52.37 mm
(+25%) over the XL330 model. **Every torque and duty-cycle number computed on
42 mm links is void** and must be rerun once the new MJCF exists.

**The 3 mm hip_yaw gap was a file error, not a robot error (closed
2026-12-07).** Raised with the CAD person; he sent a second archive
("Assembly Parts 1.zip"). Diffing the two settled what it had been. Exactly
ONE part moved beyond a global rigid translation of (+9.574, -7.698, 0) mm --
the right hip_yaw servo placeholder, by 2.690 mm. **No printed part changed.**
And in the new archive every printed left/right pair mirrors to 0.000 mm,
`Hip_MotorPlate` included, which is the part that physically locates that
motor. Motor-to-plate offset is 0.000 mm on the left at every joint in both
archives; on the right it was 3.013 and is now 0.323.

So the printed robot was symmetric the whole time. The 3 mm lived only in the
assembly file: a placeholder dropped off its own mounting plate. Nothing had
to be reprinted, and nothing in the torque or kinematic budget changes.

Method consequence, now in `cad/extract_kinematics.py`: a servo envelope gives
the axis DIRECTION reliably, but where its POSITION disagrees with the printed
part that bolts it down, the printed part wins. The script mirrors the LEFT
side onto the right (`--as-built` disables it) because the left is the side
that agrees with the plates. `TOLERANCE_MM = 0.5`, justified by FDM print
tolerance and ST3215 horn backlash; the surviving 0.323 mm sits under it.

Also use the SECOND archive from here on. It is recentred on the midline
(X = 0.000 rather than -9.574), which removes a step from the MJCF transform.

One cosmetic non-issue, for the record: `Knee to Cover M Left` is 39.9 mm long
against 37.8 for its mirror. Same low end, 824 extra triangles -- it is one of
three servo placeholder MESH variants in the archive, not a geometry
difference. `Body_Left`/`Body_Right` are also asymmetric by 2.3 mm, which is
the lap joint where the two halves meet; Body carries no joint.

**Head is the live problem, not the missing geometry.** `docs/head_spec.md`
has the brief. `head_pitch` (SCS0009, 0.0686 N.m continuous) holds 133% of
that rating at +60 deg pitch, because the head is 241.9 g at a 39.3 mm CoM
offset. Budget is `mass x offset <= 4.9 g.m`; the design is ~2x over. Caveat:
the 241.9 g is solid-mesh, no infill correction, so it is an upper bound --
**weighing the existing head decides whether this is a minor or a major
redesign.** head_yaw (41%) and head_roll (13%) are fine.

## 3c. Model updated from CAD (2026-12-07)

**Link lengths are in, all 8 MJCF variants.** thigh 42.00 -> 57.18 mm, shank
42.00 -> 52.37 mm. Applied by rescaling only the two offset components
PERPENDICULAR to the parent's joint axis, so the along-axis lateral offsets,
every body quat, every joint axis sign and every joint range are untouched.
Verified by reloading each variant and re-measuring axis-to-axis distance:
57.18 / 52.37 on both legs in all eight. The two rollers variants needed a
separate patch (`ankle_l_v1` / `ankle_r_v1`).

**Masses are measured, per link.** From `cad/build_links.py` (self-tested
against an analytic cube before it emits anything):

| link | g | | link | g |
|---|---|---|---|---|
| torso | 253.9 | | thigh | 76.5 |
| hip_yaw | 75.0 | | shank | 74.5 |
| hip_roll | 78.7 | | foot | 30.4 |

Model total 1286 -> 1252.8 g. Per-body corrections were large even though the
total barely moved: foot 80.0 -> 30.4 g (x0.38) and hip_roll 56.2 -> 78.7 g
(x1.40). **Each leg is 335 g, 36% of the structure** -- roughly 2.8x the XL330
robot's leg mass, which is the real reason `action_scale` and the reward
weights need retuning.

**`BODY_SERVO_COUNT` was wrong and is fixed.** It put each servo's mass on the
body it DRIVES; the case is bolted to the joint's PARENT. The CAD is explicit:
"Body Inside M left" sits inside the torso, and "Knee to Foot M Left" spans
X 42.8..80.6 with its horn at the ankle end, so that case IS the shank -- which
is why the printed shank part is only 6.5 g and the foot carries no servo.
Caught by `test_limb_mass_covers_its_servos`, which is exactly what it is for.

**Still approximate: inertia tensors.** Scaled by mass x (length ratio)^2,
which is dimensionally right and preserves principal-axis orientation (so no
risk of permuting a limb's long axis), but it is not computed from the new
meshes. `cad/build_links.py` already has exact tensors in assembly axes; what
is missing is the per-body rotation into MJCF body frames. Cleanest fix is to
load the STLs as MuJoCo mesh geoms and let MuJoCo compute inertia itself.

**Do not read relative joint positions off the assembly.** Both the assembly
and the MJCF zero pose are non-neutral, and they are DIFFERENT poses -- the
thigh directions differ by 89.9 degrees. Only pose-invariant quantities
(perpendicular axis-to-axis lengths, hip width) transfer. Hip width happens to
be unchanged: +/-17.34 mm against the old +/-17.5.

**The STAND/SIT/FOLD keyframes are stale.** They were written for 42 mm links,
so the same joint angles now give a different posture. Note that the OLD model
also falls from STAND in `scene_walk.xml` (through the floor, z = -105 mm), so
that scene is not a standing test at all -- `scene.xml` is, and it includes
`robot_groundcontact.xml`, not `robot_walk.xml`.

## 3d. Inertia and battery (2026-12-07)

**Principal moments are now exact**, from `cad/apply_inertia.py`, replacing the
mass x length^2 rescalings. The eigenvalues of a measured inertia tensor are
frame-invariant, so they transfer with no coordinate reasoning. Each body keeps
its existing principal-axis ORIENTATION and CoM direction; the magnitudes --
mass, CoM distance, principal moments -- are measured. Verified by reloading
and reading back what MuJoCo computes; left and right agree exactly.

Exact tensor orientation is NOT done and needs the leg body frames regenerated
from CAD, which changes every quat and therefore every joint range and sign.
Deliberately deferred: it is a large change and a training run should say
whether it matters first.

**Battery: the pack does not fit.** Measured pack is 21 x 44 x 133 mm, 240 g
(1.953 g/cm3). The torso envelope is 77 x 103 x 48.5 mm and the two hip_yaw
motors occupy Y 4.7..49.9 with the neck motor at Y -22.9..1.8, leaving one
contiguous bay of about 76 x 33 x 48 mm behind the hips. 133 mm fits no bay in
any orientation. Modelled instead as 70 x 30 x 44 mm at the same density =
180.5 g, placed in that rear bay. **The real pack is an open hardware
decision** -- tell the CAD person before the torso is printed.

Model total is now **1.4332 kg** (1.4511 for the rollers variants).

**Compute lives in the head** (user, 2026-12-07), as on the original. The head
chain already carries 328.7 g of placeholder mass, so no mass was added -- but
it makes `docs/head_spec.md` worse, not better: head_pitch was already at 133%
of its continuous rating, and a Radxa Zero 3W adds ~15 g at the far end of the
lever. Weigh the head.

**Not applied: the battery's CoM shift.** About 19 mm rearward, and its
direction in the trunk body frame needs the same frame question as the exact
tensors. Mass and moments include the battery; the offset does not.

## 3e. Reward and keyframe retune (2026-12-07)

The policy upstream was trained on a robot of 737.2 g with 129.0 g legs. The new
one is 1433.2 g with 335.2 g legs and legs 1.3042x longer. Three scaling factors
follow from that, and they are not the same number:

| quantity | scales as | factor |
|---|---|---|
| lengths (clearances, swing height) | l | x1.3042 |
| times (step/air-time windows) | sqrt(l), the pendulum period | x1.1420 |
| squared angular momentum | (M*l^2)^2 | x10.93 |

**What moved.**

- `angular_momentum` weight /10.93 in all 8 task cfgs. mjlab's
  `angular_momentum_penalty` returns raw |L|^2 with no mass normalisation, so the
  same physical gait now scores 10.93x worse. Left alone, that one penalty would
  have crushed the gait on its own.
- `air_time` window x sqrt(l): 0.125/0.300 -> 0.1428/0.3426 s.
- `foot_clearance` / `foot_swing_height` target x l: 0.020 -> 0.0261 m.
- 32 live scene keyframes lifted so each pose puts its feet back where upstream
  had them. Upstream STAND sat with its lowest geom at +0.7 mm, i.e. calibrated
  on the floor; the new geometry put it at -21.4 mm. Verified by reloading all 8
  scenes and matching ground clearance pose by pose against upstream.

**Heights: three different deltas, each measured, not one factor applied twice.**
A trunk height is not a scaled length -- it is a leg span plus a trunk thickness
and a foot thickness, and only the span grew. So each pose got the delta measured
for *that pose*, by finding the trunk z at which its lowest geom touches the floor
on the old and the new model:

| pose | upstream | new | delta | what it governs |
|---|---|---|---|---|
| STAND keyframe | 119.3 | 141.4 | **+22.1** | `STAND_Z`, upright gates, upward-velocity cutoffs |
| HOME joints, upright | 107.3 | 125.6 | **+18.3** | `standing_z_*` reset bands |
| SIT keyframe | 74.9 | 88.3 | **+13.4** | `SIT_Z`, `sitting_z_*` bands |
| face-up (back down) | 52.3 | 65.2 | **+12.9** | `midroll_z_*` (provisional) |
| face-down (belly down) | 97.7 | 97.7 | **0.0** | `prone_z_*` -- unchanged |

Face-down does not move because the belly rests on *trunk* geometry, which did
not change. That is why `prone_z_min`/`prone_z_max` were deliberately left alone,
and the file now says so, so nobody "fixes" them later.

This caught a real miss: the first pass retuned the reward *targets* but left the
reset-event bands and upright gates at their old values. A `standing_z_min` of
0.11 would have respawned a supposedly standing robot 18 mm inside the floor every
reset, and a gate with `height_high = 0.11` saturates while the robot is still
crouched. 31 values across 7 cfgs plus `sim/body_server.py`.

**Checked, not assumed.** 332 tests pass; all 26 task cfgs construct; 27 height
ordering invariants hold (every band ordered, every sitting band below its
standing band, every upward-velocity cutoff above its stand target); every
standing reset band sits above its measured resting height with the same +2.7 mm
(feet) / +5.0 mm (rollers) margin upstream had.

Two tests had pinned the old numbers as literals (`ROLLER_STAND_Z == 0.138`), so
they passed on a stale model and failed on a correct one. Rewritten to assert the
relationship -- roller height above walker height, band width 10 mm -- which is
what they were actually guarding.

**Left alone deliberately.** `action_scale = 1.0` is kinematic and dimensionless:
it maps policy output to joint angle, and joint angles do not scale with mass or
link length. Changing it would shift the pose reward and the HOME offsets with no
physical justification. Likewise `foot_slip`, `action_rate_l2`, the tracking
sigmas and `upright`, all of which are already normalised or dimensionless. The
actuator classes needed nothing: they were retargeted with the model
(`forcerange` 1.81423 N*m = ST3215-HS stall at 11.1 V, `armature` 0.0051).

**Still on faith.** `STAND_Z`, `SIT_Z` and `ROLLER_STAND_Z` are marked
PROVISIONAL in the source. Upstream's values were *measured equilibria* -- where
a trained policy actually settles at zero command -- not geometric predictions.
Mine are geometric predictions. They must be re-measured from the first trained
run and the constants corrected; the comments in the files say so at each site.


## 3f. The real battery pack, from its STL (2026-12-07)

The pack stays at its real size: **21 x 44 x 133 mm nominal, 240 g**. It does
not fit inside the torso, and the decision was to keep it and retrain around the
consequences rather than design them away. `Battery.stl` and `BatteryHolder.stl`
then arrived, both already in the assembly frame, so none of this is assumed:

| | measured from the mesh |
|---|---|
| Battery bbox | X -21.5..21.5, Y 55.4..76.4, Z 21.2..157.2 mm (43.0 x 21.0 x 136.0) |
| fill | mesh volume 122808 mm^3 = **100.0%** of its bbox -- a perfect box |
| implied density | 240 g / 122808 mm^3 = 1.954 g/cm^3 |
| BatteryHolder | 8104 mm^3 -> 10.0 g of PLA |

Both are now read as MESHES by cad/apply_inertia.py (holder as a printed PLA
part, battery as a mass-override part at 240 g), so the synthetic box and its
hand-placed centre are gone.

**Two things I had wrong before the STLs, worth recording so they are not
repeated.** I placed the pack twice and missed twice:

1. First as a lateral slab across the rear bay (+-28 mm stub wings), because
   that is the only orientation that FITS the cavity. A CAD photo showed it
   vertical on the back. Fitting the cavity was the wrong thing to optimise.
2. Then vertically but bolted proud of the rear wall (Y 82.6..103.6) with its
   top flush to the torso top (Z 170.3). Both wrong: it is at Y 55.4..76.4,
   INSIDE the torso footprint, and its top is at 157.2. My estimate off the
   photo (top ~150 mm) was closer than my tidy "flush with the top" assumption
   -- the evidence beat the convenient guess, which is the lesson.

Final mass **1502.8 g** (trunk 504.0 g). And a pleasant surprise: the robot CoM
relative to the trunk origin is (-8.5, -0.1, +0.4) mm against the old model's
(-8.1, 0.0, +2.3). Tucking the pack into the bay rather than hanging it off the
back, and hanging it LOW, very nearly cancels out. The balance problem is much
smaller than the "it will hang and create problems" expectation.

**What it does change is reach downward.** The pack's bottom is 102.0 mm below
the trunk origin, so upright the trunk cannot drop below 102 mm at all:

- **SIT** was 18.6 mm inside the floor. Raised to 102.0 mm, where the pack just
  touches. The duck now sits ON ITS BATTERY, not on its feet.
- **FOLD** raised to 122.5 mm, keeping the +20.5 mm hover its lowest geom had
  upstream.
- INIT (+12.7) and STAND (+0.7) are untouched -- walking never goes near it.
- `SIT_Z`, `SIT_UPRIGHT_Z` and every `sitting_z_*` reset band moved with it, and
  the sitting bands are floored at 0.102 so no reset spawns inside the ground.

**A false contact that would have corrupted training.** MuJoCo reports the shank
striking the pack from only 9 deg of hip yaw and 6.6 deg of hip roll -- well
inside normal walking, and penetrating 14-19 mm. It is not real. Rotating the
actual CAD leg parts about the actual hip axes through full travel, no leg
vertex ever enters the battery's box. The leg COLLISION MESHES are still the
original duck's shapes; those are what intersect. The pack therefore lives on
its own massless body (the trunk inertial already carries its mass) so it can be
excluded from the ten leg bodies without touching the real trunk-leg
self-collisions, which do exist and would have been destroyed by excluding
trunk_base directly. Drop the excludes when the leg meshes come from CAD.

The head is NOT excluded, deliberately: there is no CAD head to clear it
against. It reaches the pack above +54 deg of neck pitch (4.7 mm at the +60 deg
limit), which is a constraint on the head being designed -- see head_spec.md 5c.

**Reward rescaling.** Factors are now `servo_specs.ANGMOM_SCALE` = 12.02 and
`TORQUE_SCALE` = 7.07, derived from one place so configs and tests cannot drift
apart. 27 rescaled weights were checked to trace back to a round upstream value.
What gets rescaled and what does not is set out in servo_specs.py: the dividing
line is whether the penalty is non-zero during normal operation (torque, torque
rate, \|L\|^2 -- rescaled) or sits behind a dead zone (impacts -- left alone,
because their thresholds are properties of the printed shell, not of mass).

**Checked.** 332 tests pass; 26 task cfgs construct; 20 height invariants hold;
all 8 variants load at 1502.8 g with identical trunk inertials; keyframes verify
pose by pose; a 1 s hold from STAND stays finite with worst actuator use 37.4%
(head_pitch, already the known marginal joint).

## 3g. Sim rebuilt from the CAD (2026-12-08)

`cad/build_mjcf.py` is now the single source for the six walk / groundcontact /
allcollisions (+ backlash) models. Re-run it after any CAD change:
`python -I cad/build_mjcf.py <assembly_stl_dir> <battery_stl_dir>`.

| What | From | Result |
|---|---|---|
| Visual + collision meshes | every CAD part (`assets/cad/`), hulls for contact | feet collide with the floor; all parts in allcollisions |
| Joint axes and anchors | assembly kinematics | all bodies within 2e-6 deg of the CAD axes |
| Masses and inertia | part shapes: 0.85 mm walls + 15% infill PLA; 68 g ST3215-HS; 240 g battery | 1291 g; trunk 492 g |
| Servo placement | penetration check of the solids | hip-pitch servo is in the thigh shell, not the hip |
| Leg joint ranges | `cad/sweep_joint_limits.py` -> `cad/joint_limits_sweep.json`: first contact of the real solids, minus 3 deg, same both legs | hip roll -19.5/+15 deg (tighter than before); hip pitch -116/+148 |
| Joint zero | CAD assembly pose | robot servos must be calibrated in that pose |
| HOME | CoM over the feet with the CAD knee bend | hips 20.2 deg back; trunk z 0.1498; holds in 8/8 noisy trials on the Feetech model |
| IMU site | free space nearest the CoM: trunk (-2.8, 0, +34) mm | the old spot is inside the hip-yaw parts; picture `docs/img/imu_positions.png` |
| Reset height | absolute, from HOME | the old 0.12-0.13 m spawned the robot into the floor |

Randomisation was re-sized for this robot in the same change (KP +-25% on;
trunk mass x0.95-1.35, head x0.8-1.3, legs and neck x0.95-1.08; joint friction
x0.6-1.5; armature x0.7-1.4; foot friction 0.4-1.3; joint_pos noise
+-0.0026 rad; command delay 10-30 ms, from the measured <20 ms bus response).

**Neck and head (same day).** The neck servo's case is the neck link: the
trunk shells bolt to both of its horns (it had been counted as trunk mass).
The head is designed in `cad/head/` (`design_head.py` -> STLs, `check_head.py`
-> fit, motion, torque budget) around the SCS0009s, keeping the original
Pollen look at 0.95 scale; picture `docs/img/head_design.png`, summary at the
top of `docs/head_spec.md`. Neck/head ranges come from the same sweep
(`cad/head_limits_sweep.json`): neck -139/+56, head pitch -49/+75.5, yaw
+-145, roll +-22 deg. Model 1329 g. Open: the head is 5.3 g.m against the
4.9 g.m SCS0009 budget, and it is not yet printed or weighed.

A servo run (2026-12-08, docs/robot_settings.md section 4) checked the leg
motor model: load = 8 x position error at the factory P = 32 (the sim's error
gain is within 9 %), and the 3-count unloaded stop error matches the model's
3.7 counts. Those servos were still at P = 32, not the 16 the sim uses.

## 3h. Dec 9 CAD (designer export v3) and the electronics (2026-12-09)

(Asked for as "3g"; 3g is taken by the Dec 8 rebuild above.)

The designer's Dec 9 export, regenerated with `cad/build_mjcf.py` and every step
downstream re-run: joint-limit sweep, HOME, heights, keyframes. Changed parts:
Body_Left/Right, Body_Base_Plate, Hip_Left/Right, Hip_MotorPlate_Left/Right,
Shell_Left/Right, BatteryHolder, and the feet (the designer's "Foot Trial Right"
and its mirror). New: "IMU Holder". Unchanged: battery position, every servo
case, knees, Yaw_To_Roll brackets, covers. Inputs as prepared (asm_v3 / batt_v3:
the duplicate Shell_Left1 and a 2 mm "Support Neg" cube dropped).

Same day, by the user's decision, the electronics went in: body boards as
lumped trunk masses, and the head's parts replaced (below). Every mass of a
bought part is an ESTIMATE unless a vendor figure is named.

| | before (Dec 8, committed) | after |
|---|---|---|
| total mass | 1329.2 g | **1506.9 g** |
| of which CAD (legs, trunk, neck) change | | -2.7 g (1326.5 without the new electronics) |
| trunk_base | 423.8 g | 601.5 g (CAD +5.4 incl. IMU Holder 1.2 g; body electronics +172.3 g) |
| each foot (ankle body) | 24.8 g | 14.7 g |
| each thigh (upper_leg) | 148.3 g | 153.0 g |
| each hip_l / yaw2roll | 6.3 / 73.8 g | 7.0 / 74.2 g |
| head (jaw_soft) | 143.8 g | 151.9 g |
| robot CoM rel. trunk, joint zero | (3.3, -0.4, -13.5) mm | (3.0, -0.1, -6.6) mm |
| robot CoM rel. trunk, HOME | (-3.2, -0.4, -15.7) mm | (-2.2, -0.1, -8.5) mm |
| HOME_HIP_PITCH | 0.3521 rad (20.2 deg) | **0.3467 rad (19.87 deg)** |
| HOME_TRUNK_Z | 0.1498 m | **0.1489 m** |
| INIT keyframe z (joint zero) | 0.1457 m | 0.1448 m |
| foot sole, trunk frame at joint zero | z -145.69 mm | z -144.77 mm |
| battery bottom above floor at HOME | 47.8 mm | 46.9 mm (pack bottom 102.0 mm under the trunk origin, unchanged) |
| lowest non-foot collision geom at HOME | 11.3 mm (shank servo) | 10.4 mm |
| IMU site (trunk frame) | (-2.8, 0, 34.0) mm, chosen | (-4.31, -0.16, 37.25) mm, from the IMU Holder |
| leg ranges (left; right mirrored), deg | | |
| hip_yaw | -22.5 / +28.5 | -24.5 / +29.0 |
| hip_roll | -19.5 / +15.0 | -20.5 / +23.0 |
| hip_pitch | -115.9 / +147.6 | -130.1 / +169.9 (150 deg cap from HOME) |
| knee | -107.5 / +92.5 | -108.5 / +89.0 |
| ankle | -60.2 / +57.8 | -63.4 / +61.1 |
| neck_pitch / head_pitch | -139.0..+56.0 / -49.0..+75.5 | -138.0..+56.5 / -55.0..+76.5 |
| head_yaw / head_roll | +-145 / +-22.0 | +-145 / +-20.5 |

**HOME** is solved the same way as on Dec 8: trunk upright, feet flat, knee at
zero, hip pitch such that the robot's CoM is over the middle of the foot's
fore-aft extent. Note on the old number: solved again on the committed Dec 8
model it comes out 0.3557, not 0.3521 -- the head was added after HOME was
solved and HOME was not re-solved. On the Dec 9 CAD alone HOME was 0.3540
(20.28 deg, trunk z 0.1488); the electronics raise the CoM ~5 mm and give
0.3467.

**IMU.** The holder is an 18.0 x 25.5 x 2.0 mm plate (trunk z 33.2-35.2) with
four 1.7 mm corner screw holes and two hollow standoffs underneath that land on
the tops of the two trunk hip-yaw servos. The underside is taken by the
standoffs and nothing in the CAD is within 15 mm above the plate, so the board
(a GY-521, ~21 x 16, fits the plate) lies flat on top. Site = plate centre in
x/y, z = plate top + 1.6 mm PCB + 0.45 mm (half the MPU-6050's 0.9 mm QFN).
Axes = trunk axes. Unknowns: where the chip sits on the GY-521 (photos put it
near the centre, +-3 mm) and how the board is rotated on the plate (the runtime
maps chip axes onto trunk axes).

**Body electronics (ESTIMATES, `BODY_ELEC` in cad/build_mjcf.py).** Waveshare
servo driver board 21 g (Waveshare, "Servo Driver with ESP32"; Bus Servo
Adapter (A) would be 16 g), Feetech FE-URT-1 12.5 g (vendor), 2 x UBEC 5 V 5 A
21 g each (Hobbywing UBEC 5A; a generic HKU5 is 11.5 g), 300 W 12 A buck with
heatsinks 65 g (listings 52-78 g), GY-521 1.8 g (vendor), torso wiring 30 g
(estimate): 172.3 g. **They do not fit in the Dec 9 torso.** A 1 mm free-space
map of the torso in front of the battery holder (shells, servos, holders, the
IMU board, the neck servo swept over the head-pose command range) has 44 cm3
free in total and no pocket thicker than ~10 mm; the boards are ~150 cm3, the
buck alone 70 cm3. So they are modelled mass-only, overlapping, at the centroid
of that free space (trunk (3, 0, 26) mm), mirrored in y, away from the battery
bay; the GY-521 is the only one with a real place. **The designer needs to
give the electronics a bay**; when that exists, put the real positions into
`BODY_ELEC`.

**Head electronics (cad/head/design_head.py, masses in `LUMP_G`).** Radxa Zero
3W 13.5 g (no official mass; a retailer lists 13.6) replaces the Pi Zero 2 W
(11 g) in the same 65 x 30 spot. Radxa Camera 8M 219 with its own lens, 5 g
estimate: PCB 32 x 32 x 1.6 and lens block 13.2 x 13.2 x 14.4 (Radxa drawing),
optical axis +x at (y 0, z 136.06), lens front at x 80, right behind the face
opening; the Pollen M12 lens holder and lens part are removed from geometry and
mass. 2440 4 ohm 2 W speaker, 24 x 40 x 7, 8 g estimate (replaces the 25 x 35 x 7,
5 g placeholder), WeAct I2S PCM5100A amp board (18.24 square, 2 g) on top of it
(no room beside it inside the shell), INMP441 mic board (14 x 14, 1.2 g)
upright behind the face at +y. No ToF: the second face window has no sensor
behind it; the `tof` site stays (sim/tof.py reads it). No buzzer.
`cad/head/check_head.py`: every part fits. **Head moment: 188.8 g above
head_pitch, CoM 29.8 mm from the axis, 5.62 g.m** (was 181 g, 5.3 g.m) = 0.055
N.m with the head tipped 90 deg, **80 % of the SCS0009's 0.0686 N.m continuous
rating**; 115 % of the 4.9 g.m budget (which is 70 % of continuous). Upright the
moment is much smaller (at joint zero the CoM is 7.5 mm ahead of the axis and
28.8 mm above it). Not
redesigned. One motion hit in check_head predates this change: the pod sleeve
touches the bottom shell (6 mm2) only with head_yaw -75 and head_roll -20 at once.

**Two fixes to the collision measures, found on this CAD.** (1) The distance
transform in `cad/sweep_joint_limits.py` (and `cad/head/check_head.py`) ran on
a voxel grid cropped to each part's bbox; scipy does not count outside the array
as empty, so a 2 mm plate read up to 7.5 mm deep at its faces. On this CAD that
put the hip-yaw bracket (0.16 mm under the new base plate, not touching it)
27 mm2 "inside" the plate at HOME and clamped hip yaw to +-4 deg. Fixed by
padding the grid. (2) With the depth now correct, DEEP = 1.0 mm made two
crossing printed walls (1.5-2.5 mm) invisible: Hip_Left through Body_Base_Plate
at 28.5 deg of hip roll read 0 mm2. DEEP is now 0.5 mm (one voxel; near-contacts
within ~0.25 mm still never count). Both change how every limit is measured, so
part of the range differences in the table is method, not CAD. Hip pitch is the
big one: its old limit was the knee's flat face sliding past the body's side
with under 0.5 mm of gap (the same artefact as the hip-yaw bracket); the leg in
fact clears the body until the foot reaches the head. Leg limits are
also capped at FREE_LIMIT_DEG (150 deg) from HOME when first contact is further
out, as free directions already were.

**Checked (2026-12-09, final model).**
- HOME held by the servos (Feetech BAM, constant target, no policy) for 3 s from
  8 starts (joints +-0.05 rad, tilt <= 2 deg, drop <= 5 mm): 8/8 stay up; trunk
  pitch settles 0.2-2.2 deg forward (Dec 8 model: 0.1-1.0), height 147.5-148.4 mm
  (nominal 148.9; 149.0 on Dec 8), drift <= 11 mm, worst actuator 9 % of its
  limit. Same result on the allcollisions scene.
- At HOME only the two foot geoms touch the floor (8/8 trials, walk and
  allcollisions scenes). Battery 46.9 mm above the floor; lowest other collision
  geom 10.4 mm.
- Self-collision (MuJoCo hulls, allcollisions and walk): none at HOME. Across
  each leg joint's range: the hip-yaw brackets touch each other in the last
  2 deg of hip yaw (1.2 mm; was 0.6), and Hip_Left's hull touches the base plate
  and the hip-yaw servo from 19 deg of hip roll to the 23 deg limit (<= 1.8 mm;
  the hull is bigger than the part, which first touches at 26.5 deg). Hip pitch,
  knee, ankle: nothing over the whole range.
- 341 tests pass (5 skipped); no test pinned an old literal. Smoke run
  (Velocity-Flat-Backlash, 64 envs, 5 iterations): NaN-free, `battery_ground`
  terminations logged every iteration.

**Not done / open.** The other tasks' pre-CAD heights (STAND_Z, SIT_Z, standing
bands of stand-up, sit-stand, roulade, ball-kick, roller) are still the pre-CAD
values flagged in `servo_specs.RETARGET_BLOCKERS`; only the walking path is
derived from the CAD HOME. Trunk mass DR stays x0.95-1.35, skewed up for the
electronics that were missing; revisit after weighing. The standing pose
settles pitched forward (see the checks): the printed sole is a shallow rocker
whose lowest zone is under the ankle, behind the middle of the foot.

---

## 4. Critical path

Ordered by dependency, not by effort. Steps 3–5 are the long pole and need
hardware.

| # | Step | Needs | Unblocks |
|---|---|---|---|
| 0 | ~~Commit the tree.~~ Done (pushed to `new-servos`). | — | — |
| 1 | **Resolve the two-rail question** (§3) | a decision, or step 5's brownout test | step 4 |
| 2 | **Calipers on a servo** → fix the `ESTIMATE` bolt-pattern constants in `cad/servo_cad.py`. Datasheet §9 is a flat image. | 1 servo in hand | step 3 |
| 3 | ~~Brackets → CAD → regenerate MJCF.~~ **Done 2026-12-08 for legs + trunk** (section 3g); neck/head still wait for their CAD. Original text: **Brackets → CAD → regenerate MJCF.** The hip cluster does not fit: hip_yaw→hip_roll needs +16.0 mm, hip_roll→hip_pitch +6.0 mm, head_yaw→head_roll +2.0 mm. **+16 mm changes effective leg length**, so this regenerates geometry, inertia tensors and collision geoms — and invalidates every torque number above. | step 2 | steps 5, 6 |
| 4 | **Bench-fit BAM**, both servos, two arm geometries each, two kp values each. `m6`, 20k+ trials, overnight. | 1 of each servo + 2 supplies + pendulum; step 1 | the only thing standing between sim and hardware |
| 5 | **Assemble, then measure**: weigh it → `MEASURED_ROBOT_MASS_KG`; bus scan (15 unique IDs); direction check; zero offsets; rail voltages under load; travel check; backlash per joint; bus command delay; brownout. | the robot | step 6 |
| 6 | **Retune for 1.29–1.5 kg.** `action_scale` and the reward weights were tuned for 800 g. Rerun `servo_budget.py --traj` against the first real gait. | steps 3, 5 | a policy worth deploying |
| 7 | **`RETARGET_COMPLETE = True`** — opens the publish gate. Flipping it without step 4 makes `test_bam_motors_match_the_servo_table` fail, by design. | steps 1–6 | hardware |

Nothing in steps 1–3 needs training time. Training can continue on this branch
in parallel as *design validation* — set `MICRODUCK_ALLOW_UNFITTED_PUBLISH=1`
only for policies that will not touch the robot.

---

## 5. Open gaps

Each of these is a known, deliberate inaccuracy, listed so nobody rediscovers
it as a bug.

- ~~Encoder quantization vs observation noise.~~ **Fixed 2026-12-08** (noise
  +-0.0026 rad; the xfail marker is removed). Original note: Training adds ±0.001 rad to
  joint positions; the SCS0009 quantizes at 0.0051 rad — the head joints train
  on data ~5× finer than the robot can produce. Legs are fine (0.0015 rad).
  Needs per-joint observation noise. Tracked by a `xfail(strict=True)` test, so
  fixing it fails the suite until the marker is removed.
- ~~Mass attribution is distal-heavy.~~ **Resolved 2026-12-08**: masses come
  per part from the CAD. Original note: Each servo's mass delta goes onto the
  body its joint actuates; real CAD splits a servo across the joint. Totals are
  right, the distribution is slightly too far out, which makes the torque
  numbers **conservative** — the safe direction. Resolved by step 3.
- ~~Collision geoms are still XL330-sized~~ **Resolved 2026-12-08** for legs and
  trunk (CAD hulls); the neck/head are still the old parts. Original note: (45×25×35 mm servo in a 20×34×26
  envelope), so sim self-collision is optimistic. Resolved by step 3.
- **Backlash is assumed, not measured.** `-Backlash-` variants model ±1° from
  XL330 metal gears. The STS3215 datasheet claims ±0.5°; the SCS0009 has no
  bearing and a POM horn, so expect worse. The two claims point opposite ways
  for legs and head — measure both, assume neither.
- **`armature` is scaled, not fitted.** ST3215-HS ~0.0051 against the XL330's
  0.0018 — roughly 3× reflected inertia, derived by gear-ratio scaling from
  BAM's sts3215 fit. Wrong here shows up as a policy that is too twitchy on
  hardware. Step 4 replaces it.
- **`error_gain` for the SCS0009 is derived from encoder resolution**, not
  measured on a scope as BAM's STS3215 value was. The fit's free
  `error_gain_ratio` absorbs the remainder; if it pins at a bound, measure it.
- **`scripts/retarget_servos.py` is single-pass, not re-runnable.** The mass
  patch subtracts the XL330 and adds the new servo, so a second pass subtracts
  a servo that is no longer there. It now refuses with a clear message instead
  of dying on "mass would go non-positive". Step 3's regeneration is the
  intended way to re-run it: fresh CAD gives unpatched XML.

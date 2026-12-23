# Audit answers, 2026-12-22 (model a03d7d23 = one-robot d3d81d28 model; v-next = model-rev-elec-friction)
Scripts and raw output: /private/tmp/claude-501/s/137930389786/scratchpad/audit/ (legtrunk.py, sweep1d.py, combo.py,
polygon.py, spawnfalls.py).

## (1) Leg through the trunk
REAL in the training model, NOT reachable in the walking band, NOT fixed in v-next.
- The walk task loads robot_walk_backlash_nobatt.xml with FULL_COLLISION (geom_names_expr ".*_collision",
  disable_other_geoms). Only three robot geoms match: left_foot_collision, right_foot_collision, batteryholder_collision.
  So hip, thigh (upper_leg_*), shin (leg, leg_2) and ankle bodies collide with NOTHING, the trunk included; the feet
  collide only with the floor, each other and the holder box.
- Real geometry (robot_allcollisions_nobatt.xml, every part a hull), 4000 uniform samples per leg, other leg at G:
  - walking band (G +-15 yaw/roll, +-25 pitch, +-30 knee, +-25 ankle): 0 % of samples overlap the trunk by > 1 mm;
  - full joint ranges (what an action can command): left 27 %, right 41 %, worst 33 / 39 mm, mostly upper_leg.
  - Hip pitch outside its band is in 91-99 % of the overlapping samples; holding hip pitch in band cuts the rate to
    10 % / 22 %, holding hip roll in band to 21 % / 27 %.
  - One joint at a time from G: only hip roll reaches the trunk (L +22.9 deg, R -20.8 deg from G); hip pitch is free to
    ~170 deg alone.
- Reconcile with the joint scan: its "zero self-contacts in the walking band" is right (same result here) and its own
  wording is "no real-part overlap THAT THE SIM COLLIDES". Outside the band nothing stops a leg in the walk model.
- Whether the policy leaves the band is a rollout question (no trained walk here). Fix options, NOT applied (training model
  frozen until the friend answers): add the thigh/shin hulls vs trunk to the walk collision set, or log the band
  excursion in eval_walk.

## (2) Spawn falls
NOT reproduced at a03d7d23. Zero actions, NO pushes, standing split, 128 envs x 1000 steps (20 s), iteration 0 and 2000:
0 of 128 fell each time; peak trunk tilt median 3.6, p90 4.5, max 5.1 deg (fall line 70 deg), over the whole trunk CoM x
draw (44.4..69.5 mm). With pushes the same zero-action robot fell in 32-39 of 64 envs (baselines). So the spawns that
fall are the PUSHED ones (push_by_setting_velocity +-0.3 m/s), not a spawn-pose or CoM-draw problem. If "1 in 10"
was seen with a policy, it needs that checkpoint to say more. Also found: mjlab's startup `base_com` event (+-25/25/30 mm) has
body_names=() here, so it resolves to NO body and does nothing; trunk CoM randomisation is only reset +-3 mm (all axes)
and +-13 mm (x).

## (5) Support polygon "skewed or broken"
Not broken. After a 2 s hold (servo model) both soles carry load (left share 0.48 friend / 0.49 G) and each sole's whole
outline is within 0.5 mm of the floor. MuJoCo reports only 2-3 contact points per sole (G: left 2, right 3), so a
polygon DRAWN FROM CONTACTS is a skewed quadrilateral (CoM 3.3 mm from its nearest edge). From the sole outlines the CoM
is 21-25 mm from the heel edges and 25-28 mm from the toe edges. A viewer should draw the sole outline, not the contacts.

## Supply
The servo supply is the 12 V tether: ST3215_VIN 12.1 V, range 11.8-12.2 V (1st-99th percentile of the 2026-12-20 logs,
54k rows), sag gain 0-0.2, no 3S range anywhere in the walk task.

## Abrupt stop
Was missing (eval_walk had standing / moving / turning). Added in v-next: `--split stop --stop-from 0.10|0.15`.

## (3) Electronics placement
See old_vs_new.md "Electronics lumps". In the head from the designer's head CAD: Radxa (Controller), both bus boards
(Driver 1 Waveshare 16 g, Driver 2 FE-URT-1 12.5 g, which outline is which board is open), camera, mic. Speaker 8 g and
I2S module 2 g: NEW in v-next, put in the head at an ASSUMED spot (not in the CAD; head vs trunk is an open user
question). Trunk: 2 UBECs in the rear bay (user), GY-521 on the IMU Holder, buzzer 2 g and wiring 30 g (assumed spots).
Stage 2 forces the head to 210 g at the measured moment, so head lumps change only the head calibration factor.

## (4) Budget uncertainty
The 11 ST3215 at 68 g are the largest single lever (11 x 13 g = 143 g if they weigh 55). The friend's printed weights
add ~130 g over the model (feet +38, body sides +12, hips +11, head cover +21, battery holder +7). Friend + 68 g
servos = ~1283 g (163 over the scale); friend + 55 g servos = ~1140 g (20 over). The tip fit still wants ~14 mm of CoM
shift in both cases (RMS 1.77 / 1.47 deg), so neither case explains the forward CoM. One ST3215 on a scale decides the
servo question.

## Leg-through-trunk: proposed fix (NOT applied)
Smallest fix that stops it, all inside cad/build_mjcf.py (the walk XMLs are generated) + one termination:
1. In the walk models, keep the allcollisions hulls of trunk_base (7) and of hip_l/_2, upper_leg_* (4 each),
   leg/leg_2 (2 each), ankle_* (1 each), named "*_collision" so FULL_COLLISION picks them up, with a separate
   contype/conaffinity bit so they collide ONLY trunk <-> leg (not leg <-> floor, not leg <-> leg).
2. Add an `illegal_contact` termination "leg_trunk" on any trunk-leg contact (same mechanism as trunk_ground).
   Why a termination and not just the physics: on the robot that contact is a crash into a printed part, not
   something to push against.
Measured cost (CPU MuJoCo, pose G walking band, legcost.py): possible geom pairs 5 -> 115; physics step 58.6 -> 70.7 us
(+21 %, measured with other jobs running, so rough). In the band no extra contacts appear (0.06 -> 0.07 per step, the
same as before within noise), so the narrowphase work only grows when a leg actually nears the trunk.
GPU training cost (mujoco-warp broadphase over 115 pairs) is NOT measured; that needs a 5-iteration GPU smoke on
both models. Expected behaviour cost: none in the band (0 % overlap there); it only removes 27-41 % of full-range poses.
Alternative without geometry (a joint-space box) does not work: holding hip pitch inside its band still leaves 10 % /
22 % of full-range samples overlapping (roll + yaw + knee combinations).

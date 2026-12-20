# Get-up task

> Updated 2026-12-20: there is one robot (no battery, tethered). The battery tasks, their reference
> table and the head / body pose command inputs were removed; the observation is 51-D (53-D with the
> gait phase). Battery figures further down are kept only as history.

`Mjlab-GetUp-Flat-MicroDuck-NoBatt` (+ `-Backlash-` twin, + `-LightDR` variants of both),
`tasks/microduck_getup_env_cfg.py`, experiment names `getup_nobatt` / `getup_nobatt_lightdr`.
Actor observation: the 51-D vector (no gait clock), like velocity.

One policy that stands the robot up from face-down, face-up and side starts and
ends in the phase-walk HOME stance (trunk z 0.1489 m, every servo at HOME),
held still. The runtime hands over to the walking policy once the robot has been
upright and still for ~0.5 s (|z - 0.1489| < 15 mm, tilt < 10 deg, trunk
angular velocity < 0.5 rad/s: `mdp.getup_upright_still`).

## No-battery tasks (the robot runs tethered; these are the ones to train)

`Mjlab-GetUp-Flat-MicroDuck-NoBatt` and `Mjlab-GetUp-Flat-Backlash-MicroDuck-NoBatt`
(+ `-LightDR` of both), experiments `getup_nobatt` / `getup_nobatt_lightdr`,
`make_microduck_getup_env_cfg(nobatt=True)`. Same task; swapped: robot
(`MICRODUCK_GETUP{,_BACKLASH}_NOBATT_ROBOT_CFG`: `robot_allcollisions{,_backlash}_nobatt.xml`,
1120 g, GETUP_COLLISION, no-battery supply constants), HOME = `NOBATT_HOME_FRAME`
(backward knee: hip 0.7658, knee 1.0716, ankle 0.3058; trunk z 0.1469 with the flat collision sole of 2026-12-20, was 0.1494), and everything
derived from it (goal height in both stand scores and the hand-over metric,
height_progress ceiling, standing spawn). HOME joint targets come from the robot's
default_joint_pos. The battery tasks were removed on 2026-12-20.

Measured 2026-12-18 (GETUP_COLLISION, sampled exactly like `getup_reset_state`,
4000 samples per kind; plain and backlash agree within 4 mm):

| start | need, HOME joints | need, + 0.05 rad joint noise + 15 deg tilt noise | band | settled, HOME joints held |
|---|---|---|---|---|
| face-down | 0.076 | 0.134 (median 0.079) | 0.142-0.150 | z 0.050, tilt 83 deg (jaw + feet) |
| face-up | 0.062 (battery: 0.117) | 0.128 (median 0.073) | 0.136-0.144 | z 0.056, tilt 75 deg (back + feet) |
| side | 0.086 | 0.134 | 0.142-0.150 | z 0.080, stays on its side |
| lying, random joints | | 0.206 | 0.214-0.224 | |
| random orientation + joints | | 0.213 | 0.221-0.235 | |
| standing | 0.1494 (now 0.1469) | HOME z + 11.5 mm | HOME z + 12..15 mm | z 0.149, tilt 1-5 deg |

The noise columns are new: the battery bands (and their 0.141 random-joint figure,
sampled about HOME rather than over the range centre as the sampler does) ignore the
tilt noise and the real joint sampler, so by the same geometry measurement some
battery starts begin up to ~55 mm inside the floor (battery task left as is). In the env, 256 resets per kind on the
no-battery backlash LightDR task: no robot-floor penetration.

Random-joint starts sample the central 50 % of each servo range here (battery: 60 %).
At 60 % the robot starts intersecting itself (ankles / lower legs through the jaw):
1.8-2.2 % of random-joint resets by > 5 mm, 0.7-0.8 % by > 15 mm, up to 44 mm, so
parts spring apart at reset. At 50 %: 0.15-0.24 % > 5 mm, 0.05-0.15 % > 15 mm
(2048 resets in the env, plain and backlash LightDR). The battery task keeps 60 %.
The spawn needs above were measured at 60 %, so they are upper bounds.

Lying at HOME joints scores 4e-5 - 3e-4 (wide) and 0 (sharp); standing at HOME 0.94-1.00
(wide) and 0.40-0.94 (sharp; backlash settles 7-8 deg forward). Start mix
face-down 45 %, face-up 20 %, side 15 %, random 5 %, standing 15 % (face-down first;
face-up and side kept so the roll can still be found). Lying height for the
height_progress scale: 0.050 (face-down).

HOME hold, no-battery GETUP_COLLISION model, BAM, 3 s x 8 noisy starts: 8/8 upright,
max tilt 4.9 deg. Scripted face-down get-up (the 2026-12-16 sequence, rise to the
knee-0 stand, then knee 0 -> 1.0716 along CoM-over-feet poses to HOME): 6/6 stood
at HOME (friction 0.3/0.5/0.8, 11.1 and 9.9 V, 3 delay seeds), peak trunk |a_z|
11-14 m/s^2, head 11-16 N, servo housings 0 N, legs <= 47 % of ceiling; head_pitch
still at its ceiling (1.5-2.1 s above 85 %). That script takes ~18.5 s (the knee-0 stand
at ~12 s), longer than the 12 s episode. The roll from the back was not rerun on this model.

## Why one policy, and what it has to find

Feasibility (CPU deployment sim, Feetech BAM model, 10-30 ms command delay,
2026-12-16): a scripted face-down get-up (fold the legs under the belly, push the
head into the floor with neck_pitch to tip onto the feet, rise with IMU pitch
feedback) stood 70/72; a sit-up from the back is impossible (trunk + head + hips
1027 g against 480 g of legs), and rolling onto the belly first then doing the
face-down get-up stood 36/36. Side starts settle onto the back. So from the back
the policy has to discover the roll. If it does not, the fallback is two
policies (roll, then get up).

## Contact model (the collision fix)

`cad/build_mjcf.py` now names every collision hull `*_collision` (servo housings
stay `<body>_<k>_servo_collision`). Before, mjlab's `CollisionCfg` kept only
named geoms, so trunk shells, hips, leg shells, knees and the head shells never
touched the floor: a face-down robot rested on the neck servo. The walk model
(feet only) is byte-identical, so phase-walk is unaffected.

The get-up robot uses `GETUP_COLLISION` (`robot/microduck_constants.py`): every
hull condim 3, priority 1, feet friction 1.0, every other hull 0.5 nominal,
randomized per env 0.3-0.8 (printed shell on a hard floor is ~0.3-0.5). The
older `FULL_COLLISION` (non-foot hulls frictionless) is unchanged for the legacy
tasks, which now also see the named hulls.

Regenerating: the generator needs the designer's Dec 9 export as prepared in
ROADMAP 3h ("asm_v3": `Assembly Parts 2.zip`, drop `Shell_Left1` and
`Support Neg`, feet = `Foot Trial Right` and its mirror in assembly x as
`Foot_Left`) and `Battery.stl`. With those inputs the committed model reproduces
exactly (the left foot STL differs only in triangle order).

## Measured on this model (2026-12-16, CPU, GETUP_COLLISION)

Spawn heights (lowest trunk z with no hull under the floor):

| start | HOME joints | random joints (HOME +- 0.6 x half-range), max | settled z, HOME joints |
|---|---|---|---|
| face-down | 0.074 | 0.140 | 0.047 (belly) |
| face-up | 0.117 | 0.141 | 0.060 (on the battery) |
| side | 0.086 | 0.120 | 0.060 (rolls onto the back) |
| standing | 0.1489 | | 0.148 |

Scripted get-ups, every one stood (16/16 at friction 0.3 / 0.5 / 0.8, 11.1 V, and
0.5 at 9.9 V). Peaks, face-down vs rolled from the back: trunk |a_z| 7 vs 41-67
m/s^2; head on floor 11-17 vs 19-81 N; servo housings 0-6 vs up to 41 N. Leg
servos never above 95 % of their torque ceiling. **head_pitch (SCS0009) is at
its ceiling in every run, 1.3-2.5 s above 85 %, about 1 s of it back-driven.**
At friction 0.3 and 0.5 the scripted roll itself fails; those runs flip forward
by accident when the legs return to HOME. The roll is the fragile part.

Full numbers: shared notes `getup_measure_2026-12-16.md` (not in the repo).

## Starts

`mdp.getup_reset_state`, random yaw: face-down 35 %, face-up 30 % (rolled up to
60 deg toward a side), side 15 %, random orientation 5 %, standing at HOME 15 %
(holding the stance is trained too). Lying starts +-15 deg of tilt noise; half
of them with random servo joints (post-fall poses), the rest HOME +- 0.05 rad.
Episode 12 s, no fall termination.

## Rewards (weight = per second at raw value 1)

| term | weight | what |
|---|---|---|
| `stand_wide` | 2.0 | height x upright x leg pose, wide stds (0.05 m, 0.6 rad, 0.6 rad rms) |
| `stand_sharp` | 4.0 | the hand-over state: 12 mm, 0.15 rad, all 14 servos 0.2 rad rms, still |
| `upright_progress` | 150 | d cos(tilt) per step (potential): a full rise pays 3 once, a fall charges 3 |
| `height_progress` | 1687 | d trunk z per step, capped at HOME z: a full rise pays 3 |
| `action_rate_l2` | -0.1, -0.5 from iter 1000 | |
| `dof_pos_limits` | -1.0 | |
| `trunk_az_spike` | 0, -0.05 from iter 1000 | per m/s^2 of trunk |a_z| above 20 |
| `head_impact` | 0, -0.05 from iter 1000 | per N of head-on-floor force above 20 N |
| `servo_impact` | 0, -0.05 from iter 1000 | per N of servo-housing force above 15 N |
| `servo_effort` | 0, -1.0 from iter 1000 | per servo above 85 % of its ceiling (vin*kt/R), head_pitch x3 |

Half weight from iter 600. Lying (face-down or face-up, HOME joints) scores
< 1e-3 on both goal terms (test-locked); standing at HOME > 0.8 / > 0.3. The
potentials start after a 0.5 s settle so the spawn drop is not billed. The head
resting on or pushing off the floor costs nothing; only impacts above the
scripted face-down's peak do.

W&B metrics: `stood_at_end`, and `start_<kind>` / `stood_<kind>` (success rate
per start = stood_kind / start_kind), plus each safety cost raw (`raw_*`), also
while its weight is 0.

## Encoder offset

Per-joint servo zero error the actor sees: +-0.04 rad (2.3 deg) here and in
phase-walk (both twins; LightDR no longer narrows it). It models a hand-held
calibration pose (about +-2 deg); lightdr_749 walked with 0 falls at +-3 deg of
random zero error in sim.

## Caveat

The servo models are scaled from datasheets, not bench-fitted to these servos;
a hardware calibration run may change torque margins, the head_pitch strain and
what the policy learns.

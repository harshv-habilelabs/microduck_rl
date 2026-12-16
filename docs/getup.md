# Get-up task

`Mjlab-GetUp-Flat-MicroDuck` (+ `-Backlash-` twin, + `-LightDR` variants of both),
`tasks/microduck_getup_env_cfg.py`, experiment names `getup` / `getup_lightdr`.
Actor observation: the family's 61-D vector (no gait clock), like velocity.

One policy that stands the robot up from face-down, face-up and side starts and
ends in the phase-walk HOME stance (trunk z 0.1489 m, every servo at HOME),
held still. The runtime hands over to the walking policy once the robot has been
upright and still for ~0.5 s (|z - 0.1489| < 15 mm, tilt < 10 deg, trunk
angular velocity < 0.5 rad/s: `mdp.getup_upright_still`).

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

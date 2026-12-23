# Waddle in place: proposal (analysis only, nothing built), 2026-12-21

Only needed if the original-recipe walk in pose G (the run this commit sets up) comes out WITHOUT a
hip-roll weight shift at a sane period. How that is judged is section 4.

## 1. What the original does (measured, waddle_period_20261221/)
- Stock walk 441tzs6d_3750 in its own CPU sim: cycle 0.48-0.50 s at vx 0.3-0.4, trunk roll at 2 Hz (once per
  step), 8.7-9.0 deg peak to peak. It does not step at vx <= 0.2: its "standing" is standing, not stepping.
- Chief's reading of its reference: both hip rolls swing about +-4 deg together, timed with touchdown;
  CoM sway only +-5 mm.

## 2. What our robot needs in pose G (walk_fit_numbers.py --robot nobatt_g, measured model)
Hip-roll amplitude to put the pressure point on the stance sole's inner edge / its centre:

| cycle | CoM sway | hip roll (inner edge) | hip roll (sole centre) | peak hip-roll speed (centre) |
|---|---|---|---|---|
| 0.44 s | +-8.6 / 12.4 mm | +-4.1 deg | +-5.9 deg | 1.47 rad/s |
| 0.50 s | +-10.4 / 15.0 mm | +-4.9 deg | +-7.1 deg | 1.56 rad/s |
| 0.60 s | +-13.2 / 19.0 mm | +-6.3 deg | +-9.1 deg | 1.66 rad/s |
| 0.90 s | +-20.2 / 29.0 mm | +-9.6 deg | +-13.9 deg | 1.70 rad/s |

- Hip-roll room with the measured stops, 10 deg margin kept: 10.9 deg usable. So 0.44-0.60 s fits
  (centre needs <= 9.1); 0.90 s does not reach the sole centre (13.9 > 10.9).
- Joint speed: all far under the gate's 3.64 rad/s (half the refit servo's no-load speed).
- Servo: robot hip roll at 1 Hz (table sine, P32) gain 0.91, lag 56-67 ms; air chirps 1.0-1.25 Hz gain
  0.95-1.0. NOT measured on the robot at 2 Hz (the 0.50 s cycle's roll frequency): at a ~60 ms lag the
  roll is ~43 deg behind its command there. This is the one number the period choice leans on that we
  do not have; it is a diagnosis log, not a calibration step (the existing chirp could be extended to 2 Hz).
- The ~1 s sweep the user saw (memory "waddle sweet spot") is a 1 Hz roll = a 1.0 s cycle: it needs
  +-10-14 deg, at or past the usable room. It is a good test motion, but too slow for a walk cycle.
- Our sim has no sideways rocking mode (roll response flat 0.4-3 Hz, no foot lift up to +-10 deg): any
  weight shift has to be driven by the hip rolls; it will not come from a natural rocking resonance.
- Front/back: the deploy sim falls under a +-2.5 deg ankle sine at 0.9 Hz and above (pitch resonance near
  0.9-1 Hz). The waddle must not excite pitch: hip pitch / ankle stay near pose G while rolling.

**Chosen period: 0.50 s cycle** (the original's, its +-4 deg ~ our inner-edge +-4.9 deg; inside the room
and the joint-speed cap; 2 Hz roll, away from the 0.9-1 Hz pitch resonance).

## 3. Two ways to build it, and how each hands over to the walk
A. Gait clock + reference (RECOMMENDED if needed). Generate the original's reference motions with the
   original's method, re-solved on our model in pose G at 0.50 s (the reference arm the chief already
   named as the next run). The zero-speed row of that table IS waddle in place: hip rolls +-5 deg, feet
   lifting in turn, no forward travel. Hand-over: none needed; the same policy, same clock, same table:
   commanding vx > 0 moves to the next rows. Existing code: phase_walk/ (clock rule, reference table,
   the -Phase- task that does not build until its reference is re-baked).
B. Reference-free step-in-place: the velocity task with a step-in-place command (a clock in the obs at
   zero command, reward for contact timing on that clock). That adds rewards to the recipe, i.e. reward
   design between runs, which the user ruled out ("no reward patching"); hand-over would be a second
   policy or a mixed command set. Not recommended.

## 4. How the current run decides whether step 5 is needed (read off the deterministic evals)
From a checkpoint that passes the stop rules, in the CPU deployment sim (walk_kill_criteria.py --robot
nobatt_g --commands 0.10,0.15): per command, cycle (lift-off to lift-off) and the hip-roll amplitude and
its frequency. A walk "with weight shift at a sane period" = alternating steps, cycle 0.40-0.60 s, hip
roll moving at the step frequency with >= +-3 deg. If it shuffles (no alternation, flight, or a hip roll
that does not move with the steps), the reference arm (A) is the next run. walk_kill_criteria already
measures cycle and alternation; the hip-roll amplitude/frequency is a few lines to add when that time comes.

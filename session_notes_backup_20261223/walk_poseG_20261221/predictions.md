# Predictions, written before each check (2026-12-21)

## P1. Two-pose regression gate, new model (CoM 11.8 mm, elliptic impratio 10, per-side measured ranges)
From the fork's two-pose fit (current + CoM -2 mm, elliptic), expected sim tips (robot in brackets):
- friend back: 10.0 (9.5), 7.0 (6.5), 4.0 (4.0); forward: -6.5 (-4.5), -9.5 (-7.5), -12.5 (-10.0)
- G back: 11.0 (9.0), 8.0 (6.5), 5.0 (3.5); forward: -6.5 (-6.0), -10.0 (-9.0), -13.0 (-12.5)
- outside 1.5 deg: friend forward x3 (2.0-2.5 off), G neck -15 back (2.0 off); widths 16.5-18 vs 14-16.
- still pitch: friend about -3.3 (-3.39), G about -3.15 (-2.71); roll unchanged (-1.2..-1.3).
- roll per hip roll 0.61-0.62 (0.70), unchanged by the ranges (10 deg of hip roll is inside both).
- servo held-out RMS: unchanged (contact does not enter the air replay), all < 2 deg.
The hip-roll widening cannot change any tip (sagittal) or still number by more than the 0.5 deg step.

### P1 result (gate, 2026-12-21): matched the fork's numbers point for point.
Misses as predicted: friend forward x3, G neck -15 back, all six widths (G widths 17.5-18, a bit above my 16.5-18 guess's middle). Still pitch friend -3.27, G -3.17. Recorded as KNOWN_GAPS with evidence.

## P2. Zero-action baselines, pose G walk task, elliptic 10, CPU warp, 256 envs x 1000 steps (20 s)
Training randomisation; pushes +-0.3 m/s every 3-6 s (the original's, the only push stage); CoM DR stage by iteration (0 / 500 / 1000 / 1500).
- standing split, pushes, it 0: ~20 % of envs fall in the first episode (the friend-pose stand task, pyramidal, lighter pushes, lost 14/64 = 22 %); mean first-episode length ~850.
- the same at it 1500 (widest CoM DR): a few more falls, ~25 %.
- standing, no pushes, it 1500: <= 5 % fall (only the CoM DR tails); drift < 10 mm (no creep now).
- moving split, pushes, it 1500: falls as standing (the zero-action robot does not care about the command); lin_err ~0.075 m/s (= mean |cmd_xy| for vx +-0.15, vy +-0.08, 15 % turn-in-place), yaw_err ~0.4 rad/s.

### P2 (256 envs) was lost: the app restart cleared the scratchpad after 2.5 h, before any run finished.

## P3. CPU cross-check, 64 envs x 1000 steps, zero actions, pose G task WITH head look (2026-12-21, evening)
The same four baseline runs the notebook will run on the GPU at 256 envs:
- standing_1000: 15-25 % of envs fall (10-16 of 64); drift of the survivors < 15 mm.
- standing_2000: about the same as 1000 (zero actions: the head command does nothing; CoM DR a bit wider).
- moving_2000: falls as standing; lin_err 0.07-0.08 m/s (mean |cmd| at vx +-0.15, vy +-0.08, 15 % turning);
  head_err 0.35-0.45 rad (mean |cmd| over neck +-0.26, head pitch +-1.10, head yaw +-1.40, 25 % zeros).
- turning_2000: yaw_err 0.55-0.6 rad/s (mean |wz| for |wz| uniform in 0.32-0.8); lin_err < 0.01.

### P3 result (64 envs x 1000 steps, zero actions, CPU, seed 0; about 94 min each, 4 running in parallel on a loaded Mac)
| run | envs fell (of 64) | lin_err | yaw_err | head_err | drift of the survivors |
|---|---|---|---|---|---|
| standing_1000 | 32 (50 %) | 0.0155 | 0.109 | 0.115 | 9.5 mm |
| standing_2000 | 37 (58 %) | 0.017 | 0.126 | 0.300 | 10.3 mm |
| moving_2000 | 37 (58 %) | 0.0865 | 0.464 | 0.300 | 10.3 mm |
| turning_2000 | 39 (61 %) | 0.0205 | 0.577 | 0.336 | 5.2 mm |

Against the predictions:
- Falls: predicted 15-25 %, measured 50-61 %. WRONG by 2-3x. With the training pushes (+-0.3 m/s every 3-6 s) and the
  CoM randomisation, a robot that does nothing in pose G goes over in half the envs within 20 s.
  (Dec 21 morning: 12/64 in the friend-pose stand at stage 1, a different pose and push schedule.)
- moving lin_err 0.0865: predicted 0.07-0.08 (slightly above).
- turning yaw_err 0.577: within the predicted 0.55-0.6.
- head_err 0.30: predicted 0.35-0.45 (lower: the 25 % exact-zero samples and the uniform caps give a smaller mean).
- standing_2000 and moving_2000 are identical except for the errors: with zero actions the command changes nothing
  physical, and the seed is the same. As expected.

What the lines become at these numbers (the notebook recomputes them on the GPU at 256 envs). Fall lines in % of envs:

| from iteration | standing falls | moving falls | moving lin_err | turning yaw_err | head_err | drift |
|---|---|---|---|---|---|---|
| 1000 | <= 50 % | | | | | |
| 1500-2000 | <= 58 % (1500), <= 29 % (2000) | <= 58 % | <= 0.069 | <= 0.46 | | 50 mm floor (from 2000) |
| 3000 on | <= 14 % | <= 29 % | <= 0.043 | <= 0.29 | <= 0.15 | 50 mm floor |

These are loose early lines: they kill a run that is worse than doing nothing. From 3000 they demand a policy that
survives the pushes and tracks within about 0.04 m/s.

## 2026-12-22 scripted waddle in place, pose G (waddle.py, deployment-style sim), written before the sweep
- At T = 1.0 s some setting clears the floor: sway 8-12 deg, lift 10-15 mm, lift centred just after the sway peak
  toward the stance side; clearance 2-6 mm, peak roll 6-10 deg, stays up 20 s.
- T = 0.8 s clears less (the hip-roll and knee lag eat the window); T = 1.2 s similar to 1.0.
- Knee lag p95 5-9 deg, hip-roll lag p95 2-4 deg.
Result (waddle/G.json, k10.json, k20.json; 144 runs each, 20 s judged): NO setting in any pose lifts a foot cleanly
(worst lift >= 2 mm): 0/144 in G, k10, k20. Prediction "some setting at T = 1.0 clears 2-6 mm" WRONG.
Best G: T 1.2, sway 16, lift 15: median 7.3 mm but worst 0.1, roll 20 deg, drift 251 mm. At T 1.0 every 15 mm lift falls.
Taller crouches are worse (stay-up 87 -> 75 -> 65 of 144). Knee lag p95 8-15 deg on the floor (8.4 in the air).

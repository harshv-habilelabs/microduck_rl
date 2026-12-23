# Model revision 2026-12-22: predictions written before any measurement
Change: the 300 W buck (65 g) is removed; the two UBECs (21 -> 18 g each) move from the torso centre (x about +3 mm)
to the rear bay (x about -48 mm). Stage 1 rescales the "rest" parts back to 1120 g. Stage 2 re-fits
TOTAL_COM_SHIFT_MM to the same 12 tip points.
- P1. Rest scale factor: 0.70 -> about 0.74 (71 g fewer estimated grams to absorb).
- P2. The fitted shift grows by 2-5 mm (to 14-17 mm). The tips pin the total CoM, so the shift absorbs the
  electronics moving back.
- P3. At the best shift, fit RMS 1.4-1.6 deg (old 1.44). Every tip point moves 0.5 deg or less vs the old model:
  same total CoM; the trunk inertia changes by a few %.
- P4. Trunk pitch inertia (Iyy about the trunk CoM) changes by less than 10 %. The trunk mass changes little
  (-71 g of electronics plus printed parts scaled up), because the shift moves only the CoM, not the mass.
- P5. Sway (roll per hip roll and the 0.5 / 1 Hz table sines): every number moves by less than 0.3 deg.

## 2026-12-22 audit (2): zero actions, NO pushes, standing split, d3d81d28 (= a03d7d23 model), 128 envs x 1000 steps
Written before the runs.
- Falls in the first episode: 5-20 % at iteration 0 and at 2000 (pushes were the bulk of the 50-58 % seen with pushes).
- The fallers share a trunk CoM x draw at the far end (startup +-25 mm plus reset +-13 mm), most likely the BACK end
  (the CoM sits 12 mm ahead of the ankle, the flat sole spans -19..+32 mm, so the heel margin is the small one).
- Foot friction and initial joint offsets do not separate fallers (joint reset offsets are zero).
Result: 0 of 128 fell at iteration 0 and 0 of 128 at 2000 (all time-outs at 20 s); peak trunk tilt median 3.6, p90 4.5,
max 5.1 deg (the fall line is 70 deg). Trunk CoM x draws covered 44.4..69.5 mm. Prediction (5-20 % fall) WRONG: without
pushes the zero-action robot never falls; the 50-58 % falls of the baselines all come from the pushes (+-0.3 m/s).
Iteration 0 and 2000 gave identical rows: the com_range curriculum did not change the draws in this script.

## 2026-12-22 load-friction refit (external load friction x0.6): zero actions WITH pushes, standing, iteration 2000, 64 envs
Written before the runs. v-next 0fba934c before vs after the refit, same seed.
- before: 30-45 of 64 fall (a03d7d23 gave 37/64; v-next moved the trunk slightly).
- after: MORE falls, +3 to +10 envs: less load friction means the held pose gives way more easily under a push
  (the zero-action robot only has the servo's P loop plus friction to resist).
Result (CPU, seed 0): before 34/64 fell (all-episode falls 43, mean first episode 789 steps); after 35/64 (46, 736).
Prediction "+3 to +10 falls" WRONG: +1, inside the noise (binomial sd ~4 envs). Regression: still pitch friend
-3.30 -> -3.41 (robot -3.39), G -3.18 -> -3.26 (robot -2.71); tips and held-out servo RMS (1.1, in-air moves) unchanged.

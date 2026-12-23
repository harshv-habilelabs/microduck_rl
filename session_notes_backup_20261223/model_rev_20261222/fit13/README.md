# 13-point balance fit, 2026-12-22 (sim only)

Measurements: the 12 ankle tip points (friend 2026-12-20, pose G 2026-12-21) + the neck-only forward tip from G
(-47 deg, robot_logs/char_20261222_105206). Each variant runs the robot's own procedures in the CPU deployment sim
(scripts/robot_regression.py StandSim; the neck lean as deploy/charrun.py necktip). Knobs (ev.py): sole contact edge
in at the toe (front) / heel (back), total-CoM height dz and fore-aft dx (on the trunk), head lever scale (total CoM
held). Grid: all_rows.json / all_variants.txt. Base = commit c28cb10a model.

Best per family (RMS over 13 points, deg; neck tip; widths friend / G):
- none (base)      4.01  neck -60  17,17,17 / 18.5,19,19
- toe+heel 6/4     0.93  -47       14.5,13.5,15 / 16,16,15       <- applied (in the build: 0.67)
- sole sym 5 + dx1 0.96  -47
- toe 6 + dz 5     0.98  -47
- toe 7 + dx -1    1.07  -47
- sole sym 5       1.14  -50       (single)
- heel 6 + dx 2    1.22  -49
- toe 6            1.25  -47       (single)
- sole sym 6 + dz5 1.42  -44
- toe 7 + head .9  1.48  -49
- dz 30 + dx 4     1.58  -46
- dx 3             2.25  -47       widths unchanged 17-18.5
- head .9 + dx 4   2.68
- heel 6           3.23  -58
- head 1.01        3.74  -59       (head moment held 17-22 g.m; lower moment moves the neck tip LATER: -70 at 0.9, none by -80 at 0.78)
- dz +10           4.05  -61       (height narrows widths, rms12 0.96 at dz 20, but moves the neck tip later)
Robot: widths friend 14,14,14 / G 15,15.5,16. G still pitch robot -2.47 (necktip run) / -2.71 (facts); sim base -3.23, applied -2.80.

## Refit with the measured CoM height, fore-aft shift and head moment held (2026-12-22, later)
Hip yaw sign-corrected first (map servos 3/4 -> -1; pose yaws negated; ranges left [-18.8, 42.6], right [-42.6, 18.8]).
That alone moves G's back tips 1-1.5 deg on the same model. Held: CoM 25 mm lower (0.80 x; sim h above the ankle axis
127.5 friend / 119.2 G -> 102.5 / 94.1), dx 0 (shift 14.0), head lever x0.85 (18.4 g.m). Free: toe and heel edges,
measured from the CAD sole. grid_held_z-25.txt: best toe 7 / heel 12 mm in: RMS 0.77, neck -47. Band: dz -16 -> toe 7
heel 9, RMS 1.04, neck -49; dz -33 -> toe 7 heel 12, 1.36, neck -47. The built model scores 1.13 (one point, friend
neck 0 back, 4.0 vs robot 6.5: hull vertex detail at this heel edge; the evaluator's hull gives 6.0). Recorded as a
known gap.

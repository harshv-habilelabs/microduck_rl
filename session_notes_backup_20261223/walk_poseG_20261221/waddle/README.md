# Scripted waddle in place (2026-12-22): sweep and result
waddle.py (the motion and metrics are in its docstring), posecheck.py (poses), table.py (summary). Results: G.json,
k10.json, k20.json; 3 cycles (0.8 / 1.0 / 1.2 s) x sway 4/8/12/16 deg x lift 5/10/15 mm x lift phase 0/0.125/0.25/0.375.
Result: no clean lift (worst clearance >= 2 mm while staying up 20 s) in any of the 432 runs. The open-loop motion is
a crude script (same-sign hip roll, no ankle roll joint, raised-cosine lift), so this says the sim does not step with
THIS script, not that the robot cannot step: the robot walks with the friend's hand gait.

## Sway replay (2026-12-22): sway_replay.py, sway_kaggle.json (a03d7d23 model), sway_vnext.json (9101572a)
No logged robot walk exists (robot session, 2026-12-22), so the robot's on-table sway log char_20261221_143440 (both
hip rolls same-sign ~5 deg at 2.0/1.4/1.0/0.8 s; both ankles 1.3 deg fore-aft at 2.0/1.4/1.0 s) was replayed command
for command. Fundamental amplitude / lag vs command, steady cycles:
- side sway, hip-roll encoder gain/lag: robot 0.94-0.95 / +16..+30 deg; sim K 0.87-0.93 / +15..+27; sim V 0.93-0.99 / +13..+28.
- side sway, IMU roll: robot 3.4/3.4/3.2/3.1 deg; sim K 2.9/3.0/2.9/2.8; sim V 3.2/3.2/3.0/2.8 (5-15 % low);
  lag robot +14/+18/+23/+27 deg, sim +15..+30 (robot roll sign flipped: this script's atan2 roll is the negative of the
  harness roll; harness G still roll -1.24, here +1.15).
- side sway, IMU pitch coupling: robot 0.16-0.34 deg, sim 0.02-0.09.
- fore-aft, ankle encoder gain at 1.3 deg: robot 0.78-0.83; sim K 0.15-0.51 (old load friction: small motions stick);
  sim V 0.51-0.80 (after the x0.6 refit). IMU pitch: robot 1.09-1.31 deg, sim 1.03-1.31, lag within ~10 deg.

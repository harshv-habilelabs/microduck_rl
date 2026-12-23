# Hip-yaw sign: every log here before the map change has it WRONG (2026-12-22)

The user read both hip-yaw servos by hand:
- servo 3: the count goes down as the left toe turns in.
- servo 4: the count goes up as the right toe turns in.

In the sim, +q turns the toe to the robot's right on both legs (hip_yaw axis = world -z). Both map signs were
+1 and are now -1. The zeros are unchanged: 2004.0 and 1997.0 steps.

The new map is deploy/robot_map_robot_calibrated_next_hipyaw.json (from robot map eb560ae0).

**Wrong sign** in every log recorded with map eb560ae0 or earlier (all files in this folder dated up to and
including 2026-12-22):
- `q_left_hip_yaw` and `q_right_hip_yaw`
- `cmd_left_hip_yaw` and `cmd_right_hip_yaw`
- anything derived from them: the stops in cad/joint_limits_measured.json, the hip-yaw values in pose_G.json,
  pose_friend_steps.json and the constants' home_rad, and the Dec 21 joint scan's yaw reading.

To correct an old log, negate those columns.

**Right as logged:**
- `steps_*_hip_yaw` (raw servo counts)
- `load_*` and `current_*` (in servo frame)

This note lives here rather than in index.tsv because robot_run.sh overwrites index.tsv from the robot on
every fetch.

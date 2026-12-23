# Hip yaw direction, servos 3 (left) and 4 (right), 2026-12-22

Page: <scratch session folder>/sim_visual_check/hip_yaw_direction.html. Scripts and numbers: yaw_direction/ (render.py, robust.py, policy_sim.py, check.py, *.json).

- Sim, model c28cb10a, pose G: +10 deg turns the toe to the robot's RIGHT on both legs (left toe in, right toe out).
- Map (robot_map.json, both copies): sign +1 for both, +10 deg = +114 counts. Dec 16 written table: count up = toes to the robot's right. So sim + map + table are consistent; all 10 leg rows of the table match sim + map.
- Against: (1) CAD servo orientation: count up should be toe LEFT, by the rule the other 9 ST3215 obey. (2) Robot logs: same network (nobatt_bkknee_1499, outputs reproduced exactly) in the deployment sim with both wirings. corr(gyro z, mean hip-yaw rate) at joint lag -1 tick: sim map sign -0.06..-0.22 (9 runs), sim flipped -0.67..-0.93 (10 runs), robot -0.52..-0.78 (5/5 runs). 15 of 34 sim runs excluded: gyro z std <= 0.03 rad/s, hardly any motion.
- STATUS: SETTLED for BOTH servos. Servo 3 by the user's reading, 2026-12-22 (their words: "count goes low while left toe goes in"): count up = left toe OUT, map sign must be -1. Servo 4 by the user's reading the same day ("servo 4 count goes up when right toe comes in"): count up = right toe IN, map sign must be -1.
- TO DO (not done here): map signs of 3 and 4 -> -1, zeros stay; sim hip-yaw ranges mirror: left [-42.6, 18.8] -> [-18.8, 42.6], right [-18.8, 42.6] -> [-42.6, 18.8] deg. The Dec 16 table's hip-yaw rows are wrong.
- Provenance: the map note is "ID photo + gait.py"; the leg signs came from the table via --keep-signs, which sets sign_zero_confirmed=true without measuring the sign. gait.py/README quote the user's raw check as "3 + = radially back, 4 + = radially forward": ambiguous, and if it means the foot's outer edge it is toe LEFT, against the table.
- Settling fact: servo 3 count up -> left toe in (map right) or out (flip both). Readable with the motors off, by hand.
- If flipped: signs of 3 and 4 -> -1 in the map (deploy side); mirror the sim's hip-yaw ranges (they came from hand readings taken with the map's sign). The sim axis stays.
- Not counted: air-sweep recoil (left and right disagree), friend's turn gait replay (favours flip, but the feet dragged), ARX test (could not separate the wirings even in the sim).
- Wording correction to the Dec 21 joint scan: "inward" hip yaw at left -42.6 / right +42.6 is toe OUT.

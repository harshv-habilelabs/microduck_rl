# Hip-yaw sign, on paper (2026-12-22, no robot)

Model (robot_walk_nobatt.xml, commit c28cb10a): both hip_yaw axes are trunk -z. A POSITIVE angle turns the toe
to the robot's RIGHT seen from above: left foot = toe IN, right foot = toe OUT. Model ranges: left [-42.6, +18.8],
right [-18.8, +42.6] deg (the larger travel is toe-out on both sides).

Robot map (deploy/robot_map_calibrated_20261219.json, main checkout): left_hip_yaw sign +1 (id 3, zero 2004),
right_hip_yaw sign +1 (id 4, zero 1997). sign_zero_confirmed true, but the note is "ID photo + gait.py": the
sign comes from the friend's gait.py convention. There is no written toe-in/toe-out direction, no date of an
observed turn, no user words (the head joints say "user saw this joint move"; the hip yaws do not).
robot_map.json has the same two signs.

Indirect evidence (not a direction measurement): the 2026-12-20 hand stops, read through these +1 signs, are
left [-44.6, +31.8], right [-20.8, +50.6] deg: the larger travel is on the side the model calls toe-out on both
legs, the same asymmetry the CAD has. A flipped sign would put the robot's large travel on the toe-in side.

Verdict: cannot confirm from the map alone; nothing changed. Needs the user's words on the direction.

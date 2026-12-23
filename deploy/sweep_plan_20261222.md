# Weighing sweeps: plan for one robot visit (2026-12-22, NOT RUN, needs the user's go)

Every move is a slow minimum-jerk sweep out and back, with a full per-motor log (`load` register = duty,
`current`, encoder, IMU). Nothing is held still for a measurement: the gearbox holds static loads inside its
dead band, so only paired passes in both directions read gravity. Gravity = the mean of the two passes;
friction = half their difference.

## Why sweeps (results from the existing logs, 2026-12-22)

- **Duty to torque:** 319 load counts per N.m (left/right hip roll in the air, 325 / 311). The constant
  ankle offsets match the sim within 7 %, which supports it.
- **Head about the neck:** 0.73 x sim = about 17 g.m (necktip 105206, neck -30..+20 deg both ways).
- **CoM height above the ankle axis:** 0.80 +- 0.07 x sim. Real about 100-108 mm vs sim 123-133 mm, from six
  tip-window ankle leans with the tipping rows cut. Its weak point is the scale. These sweeps pin both.

## Part 1: AIR (robot hung by the trunk, feet free). About 3.2 min powered

For each of the 11 ST3215 joints in turn, starting from pose G: G -> +15 deg -> -15 deg -> G, minimum jerk,
mean 3.75 deg/s (peak 7.5 deg/s, the same as necktip), then a 1 s settle. About 17 s per joint.

- Order: left hip yaw, roll, pitch, knee, ankle; neck pitch; right hip yaw, roll, pitch, knee, ankle.
- Each target is clamped to the trained range minus 2 deg. Pose G has at least 18 deg of room on every
  joint, so +-15 deg fits. Left hip yaw toe-in stops at +18.8 deg.
- The head SCS0009 joints stay at G (no current register).

**Q:** what mass x distance hangs beyond each joint (foot, shank, thigh, whole leg, head), and what is the
exact duty-to-torque scale? Hip roll and hip pitch each carry the whole leg, whose parts are weighed.

**Outcomes:**
- Each joint's gravity curve (duty mean vs angle) has a sine slope that gives mass x distance beyond the
  joint. A scale fitted on the two hip rolls and the two hip pitches that stays within +-10 % across all
  four confirms the scale.
- A segment off the sim by more than 15 % means the CAD part masses or positions are off for that segment.

**Change:** correct the part masses / CoM positions in cad/part_masses.json (get-up session) for any segment
off by more than 15 %. Use the confirmed scale in every later duty reading.

## Part 2: TABLE (soles flat). About 0.8 min powered

sit -> G (3 s rise, pitch watch) -> ankle lean, both ankles together: 0 -> -4.5 deg (forward) -> +4.5 deg
(back) -> 0, minimum jerk, 12 s, done twice -> 3 s sit.

- The pitch watch stops the sweep and glides back to G if the IMU pitch leaves the lean by more than 3 deg.
- Measured tip windows in G (Dec 21, neck +0): forward tipped at -9 deg, back at +6.5 deg, so +-4.5 deg
  stays inside both.

**Q:** how high is the CoM above the ankle axis? The slope of the summed ankle torque against body pitch
is M g h. Its offset is M g x.

**Outcomes:**
- h within 5 % of the sim (123 mm in G): the CoM height is right, so the early neck tip comes from the sole
  (where it pivots).
- h about 20 % low, as the old logs say: the CoM is lower than the sim. A lower CoM makes ankle-lean tips
  happen LATER, not earlier, so the sole is still needed to explain the earlier tips.

**Change:** h goes to cad/measured_model.py, which already applies the total-CoM x shift. The sole support
length is fitted only after h is fixed.

## Time and safety

- **Time:** about 4 min powered, 6 min with handling.
- **Before each part:** a spoken and visible heads-up. Each part prints its three purpose lines and waits
  for Enter; '?' repeats them.
- **No steps:** every target moves by minimum jerk from the current command.
- **Logging:** full log at 50 Hz, P = 32.
- **Hip yaw caution:** the hip yaw sweeps use whatever sign the map has. If the hip yaw sign changes before
  this visit, the +-15 deg is symmetric, so the sweep stays safe either way.

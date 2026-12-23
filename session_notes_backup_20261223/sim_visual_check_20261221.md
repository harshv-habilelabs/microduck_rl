# Microduck sim model: visual check (2026-12-21)

Model rendered: `src/mjlab_microduck/robot/microduck/robot_walk_backlash_nobatt.xml` (through `scene_walk_backlash_nobatt.xml`), worktree `md_cloud_wt`, branch `one-robot`, commit `f11db929`. The stand and walk tasks (`Mjlab-Stand-…-NoBatt`, `Mjlab-Velocity-…-NoBatt`, `…-Phase-NoBatt`) all load this file, through `nobatt_robot_cfg(backlash=True)` → `MICRODUCK_WALK_BACKLASH_NOBATT_ROBOT_CFG`. The backlash joints are at 0 in every image. Nothing in the repo was changed.

Scripts (read-only, rerunnable from `md_cloud_wt`):
`.venv/bin/python -I ../sim_visual_check/render_model.py src/mjlab_microduck/robot/microduck/scene_walk_backlash_nobatt.xml ../sim_visual_check ../cad_inputs/asm_v3 ../cad_inputs/head`
and `penetration.py <scene> ../sim_visual_check`. Numbers: `report.json`, `penetration.json`.

## Images
- `1_standing_pose.png`: friend's pose, spawn trunk pitch −3.3°, lowest sole point on the floor (trunk origin 151.3 mm up, the same as `NOBATT_HOME_TRUNK_Z`).
- `2a/2b_joint_axes_*.png`: axis arrows (+ rotation, right-hand rule), floor-contact geoms solid.
- `2c_feet_closeup.png`: collision sole vs printed foot. `2d_all_collision_hulls.png`: every collision geom.
- `3_limits_<joint>.png`: the joint at its lower limit, 0, standing and upper limit, with every other joint at the standing pose and the trunk held level in the air.
- `4a_com_views.png`, `4b_com_topview.png`: CoM and its floor projection vs the soles.

## Joint table (joint zero, trunk level; trunk frame: x forward, y left, z up)
| Joint | Axis | Range (deg) | Standing (deg) | Parent → child | Anchor (mm) |
|---|---|---|---|---|---|
| left_hip_yaw | −z | −42.6 … +18.8 | +0.70 | trunk_base → yaw2roll | 6.0, 17.3, −5.0 |
| left_hip_roll | +x | −17.2 … +20.9 | −2.37 | yaw2roll → hip_l | 6.0, 17.3, −20.6 |
| left_hip_pitch | +y | −130.1 … +169.9 | +36.93 | hip_l → upper_leg_left | −3.0, 45.4, −20.6 |
| left_knee | −y | −62.7 … +138.7 | +54.68 | upper_leg_left → leg | 26.8, 45.4, −69.4 |
| left_ankle | +y | −62.1 … +55.2 | +20.99 | leg → ankle_left | 26.9, 80.6, −121.7 |
| right_hip_yaw | −z | −18.8 … +42.6 | −0.09 | trunk_base → bearing_roll | 6.0, −17.3, −5.0 |
| right_hip_roll | +x | −20.9 … +17.2 | −1.41 | bearing_roll → hip_l_2 | 6.0, −17.3, −20.6 |
| right_hip_pitch | −y | −169.9 … +130.1 | −39.04 | hip_l_2 → upper_leg_right | −3.0, −45.4, −20.6 |
| right_knee | +y | −138.7 … +62.7 | −55.75 | upper_leg_right → leg_2 | 26.8, −45.4, −69.4 |
| right_ankle | −y | −55.2 … +62.1 | −20.97 | leg_2 → ankle_right | 26.9, −80.6, −121.7 |
| neck_pitch | −y | −128.0 … +62.0 | +20 | trunk_base → neck | 31.3, 14.5, 36.0 |
| head_pitch | +y | −61.0 … +95.5 | +20 | neck → neck_pitch | 31.3, 17.6, 95.4 |
| head_yaw | +z | −145 … +145 | 0 | neck_pitch → yaw_roll_motion | 31.3, 0, 115.2 |
| head_roll | −x | −29.5 … +29.5 | 0 | yaw_roll_motion → jaw_soft | 22.3, 0, 133.0 |

## Checks that passed (measured)
- **CAD placement.** Every CAD part (31 body + 18 head STLs) taken through the build's assembly→trunk transform sits on the sim mesh at joint zero: mean gap 0.03–0.11 mm. Worst single points are 2–3 mm, on servo envelopes and the trunk shells. `cad_inputs/asm_v3/Foot_Left.stl` is itself a mirror of Foot_Right made by `prepare.sh`.
- **Joint axes vs the CAD.** `cad/extract_kinematics.py` on the raw CAD servo envelopes gives the same axis lines: yaw on z, roll on x, pitch/knee/ankle on y. Hip→knee 57.18 mm and knee→ankle 52.37 mm, the same on both sides.
- **Mirroring.** Every left/right axis pair is an exact mirror (0.00°), with anchors within 0.02 mm. All five leg pairs use the opposite-sign convention, and their ranges mirror exactly (they are symmetrised by the build). Mirrored left/right meshes match to ≤0.43 mm mean.
- **Feet flat at joint zero.** Both soles are level with the trunk: toe, heel and inner rail all at the same height. The outer edge is 2.05 mm higher by design (the CAD sole's lateral relief).
- **Knees bend backward, bird-style.** The standing pose sits well inside every limit: the smallest margin is 18 deg (left hip-yaw upper, right hip-yaw lower).
- **Standing pose collisions.** No self-collision contacts in the standing pose (compiled stand-task robot).

## Flagged
1. **Spawn pose: only the left foot touches the floor.** At the spawn pitch the left sole is flat (pitch 0.0°, roll 2.3°). The right sole has its lowest point 1.6 mm above the floor (pitch −1.0°, roll 1.4°). The cause is that the friend's pose is not mirrored (R knee −55.75 vs L +54.68; R hip pitch −39.04 vs L +36.93). Both soles are rolled 1.4–2.3° the same way: hip roll is −2.37 L and −1.41 R in a convention where a mirrored pose would have opposite signs.
2. **The trunk_base CoM sits outside the robot.** It is at trunk x = +67.5 mm, while the trunk shell spans −61.8 … +41.2 mm. This is the documented provisional 13.8 mm total-CoM shift from `cad/measured_model.py`, labelled non-physical there. Resulting whole-robot CoM in the standing pose: x 20.7 mm, 18.6 mm inside the two-foot support polygon. Without the shift it would be at x 6.9 mm, 4.9 mm from the polygon's rear edge. It is visible as the orange dot in front of the trunk in 4a.
3. **Knee full bend passes through the thigh.** At left +138.7 / right −138.7 the ankle servo (Knee to Foot M) is 16 mm inside the thigh shell and 8 mm inside the knee servo. The sim does not stop it, because knee↔thigh is a parent-child pair with no collision. This limit is the measured robot stop (right knee −140.7 + 2° guard; left = mirror, unconfirmed). `cad/build_mjcf.py` already notes that the real knee region differs from this CAD.
4. **Hip-pitch limits are placeholders.** The range is ±150° from the old sweep home: −130…+170 L. There is no robot stop and the facts file marks it UNMEASURED. With the friend's other angles, the right knee housing ends 7–9 mm inside the right trunk shell at both right hip-pitch limits. The self-collision hulls touch there by 0.6–1.1 mm. The left side and a mirrored pose stay clear.
5. **Hip-yaw inward limit: the two hip brackets overlap.** At left −42.6 (or right +42.6), the left and right yaw-to-roll brackets overlap 4–6 mm, mesh and hull alike, with the other leg at standing. Both legs at that limit together would overlap more (not rendered). The facts file marks hip yaw as UNMEASURED: hand readings that are not symmetric.
6. **Hip-roll limits graze the trunk.** At left +20.9 / right −20.9 the hip hull touches the trunk hull (0.5–1.1 mm). Small.
7. **Mass-only electronics boxes overlap the neck servo.** The neck servo case sits 30–34 mm deep inside the lumped torso-wiring and 300 W buck boxes, and the head-wiring lump sits 11–13 mm into the head-yaw servo. These boxes carry mass only, placed by assumption (`BODY_ELEC`, estimates). The build itself says they do not fit at real size, so their mass placement is not real.
8. Small overlaps where each servo horn meets its bracket (1.6–3.8 mm, at hip roll/pitch) are present at every angle, including standing. They look like CAD horn bosses, not a modelling error.

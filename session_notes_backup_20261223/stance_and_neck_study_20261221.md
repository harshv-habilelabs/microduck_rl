# Stance and neck study (2026-12-21): original vs ours, lower poses, neck use

Read-only study. No repo files changed, no robot. Scripts and raw output: `pose_study/` next to `md_cloud_wt` (statics.py, study.py, t3.py → candidates.json; run_stock.py + neck_stats.py for the original's walk).
Our model is `scene_walk_backlash_nobatt.xml` at f11db929. The harness was checked first: on the friend's pose it gives still pitch −2.63°, tip-window widths 16 / 16.5 / 16.5°, and a centre shift of 2.9° per 15° of neck. The regression's own numbers are −2.67, 16 / 16.5 / 16.5 and 2.9; the robot measured 2.75.

**Which numbers depend on the provisional mass model.** Every CoM x / margin and every tip window below uses the fitted 13.8 mm total-CoM shift, which is carried on the trunk. The fore-aft CoM in the friend's pose is effectively measured (it was fitted to the robot's tip windows), but how it splits between trunk and legs is not. The facts file says a crouch barely sees that split: 0.08° of tip difference at knee +25. The head lever is scaled ×1.57 to the robot's measurement, which was taken at neck 5–35°. Torques depend on the masses. Heights, angles, limit margins and collisions are CAD geometry.

## 1. Original (origin/develop HOME, its own model) vs ours (friend's pose)
| | original | ours |
|---|---|---|
| mass | 821 g | 1120 g |
| head subtree (above neck pitch) | 297 g = 36 % | 295 g = 26 % |
| CoM height / pendulum τ=√(h/g) | 137.2 mm / 0.118 s | 155.1 mm / 0.126 s |
| CoM vs sole (back / front margin) | 16.7 / 30.9 mm (sits 7 mm behind centre, over the ankle axis) | 24.7 / 26.4 mm (centred; uses the fitted shift) |
| head CoM vs support centre (x) | +11.9 mm (ahead) | −7.1 mm (behind) |
| head CoM height | 225 mm | 280 mm |
| thigh / shank from vertical | 32.2° / −24.8° (knee 22 mm behind hip) | 1.7° / −21.7° (knee 1.7 mm behind hip) |
| interior knee angle | 123° | 157° |
| hip–ankle distance / (thigh+shank) | 75 / 92 mm = **82 %** | 108 / 120 mm = **90 %** |
| neck / head joint angles | 20 / 20 | 20 / 20 |
| head arm (neck axis → head CoM) | 76 mm, 5° behind vertical | 93 mm, 9° behind vertical |
| CoM x per deg of neck | 0.476 mm | 0.422 mm |
| …in ankle-equivalent (÷ CoM height) | 0.199 °/° | 0.156 °/° (sim tip windows: 2.9° per 15°; robot: 2.75°) |
| trunk pitch | −0.1° | −3.8° (left sole flat at −3.3°) |

So the original is more crouched in the LEGS: its thigh is 30° further from vertical, and its leg is at 82 % of full length against our 90 %. The NECK is not more horizontal in the original. Both stand at neck 20 / head 20, and both head arms are within 5–9° of vertical. The original's neck has 1.3× our authority per degree only because its head is 36 % of its mass rather than 26 %.

**Neck geometry and leverage (physics, then numbers).** The fore-aft CoM motion per degree of neck is m·r·cos(arm angle from vertical). It is largest when the head arm is vertical, and a more horizontal neck gives LESS fore-aft leverage per degree. Measured on our model, dCoM_x per degree of neck is 0.422 mm at neck 20 (arm −9°), 0.441 at neck 0 (arm +1°, the maximum) and 0.426 at neck −20 (arm +15°). Pitching the neck forward 20–40° lowers the head CoM only 3–5 mm.

## 2. Neck use in walking
**The original (velocity task, origin/develop).** It has random head-pose commands on all 4 neck/head joints, widened by a curriculum to neck ±1.10 rad. The command is tracked by `head_pose_tracking` (weight 2.0, a per-joint Gaussian with std 0.5 rad). From iteration 600, `head_pose_bias` (an L1 on a 1 s EMA of the error, weight 1.0) prices the DC droop only. The pose reward covers the legs only, and the shared `action_rate_l2` also covers the neck.

**The original's own walking policy, measured.** I ran stock_walk_3750.onnx (run 441tzs6d) headless on the original's model and infer script (commit e8a2de51; 61-dim obs; head command zero). These are logged numbers from that run:
- standing (cmd 0): neck −8.1° from HOME (head forward), still: std 0.05°.
- walking (cmd 0.3 m/s, achieved 0.13–0.14 m/s): neck mean −3.5°, std 0.9°, 4.0° peak-to-peak, mean |speed| 15.5 °/s, neck action std 3.0°. For comparison, knee 36° p-p (174 °/s), hip pitch 16° p-p and ankle 19° p-p.

So the original moves its neck actively but by a small amount (4° p-p). In CoM terms that is about 1.9 mm peak-to-peak.

**Ours.** There is no head command. The only neck/head shaping is `head_home` (`head_pose_tracking` with `command_name=None`, std 0.5 rad, the same Gaussian as the original's tracking at zero command). Its weight is 2.0 in the base / reference-free velocity task (microduck_velocity_env_cfg.py:784) and 0.5 in the stand and phase-walk tasks. On top of that, `action_rate_l2` covers every action dimension (neck included), and the pose reward excludes the neck. Nothing else pins it.

How hard does head_home pin the neck? A 10° neck offset costs 0.5·¼·(1−e^−(0.1745/0.5)²) = 0.014 per step in the stand, which is 0.2 % of its roughly 6.5 positive mass. In the velocity task it costs 0.058 per step. So it is a weak spring. What our tasks drop from the original's recipe is the head command (the exploration of large neck motions) and the DC bias term. None of our current-robot walk policies exist yet. The phase_probe ONNXs take 63 inputs (the old layout) and cannot run on the current code, so I have no measured neck motion for ours.

## 3. Candidates on our model
Each candidate is the friend's pose plus mirrored sagittal deltas (left sign). Hip yaw and roll are kept as the friend's. Hip and ankle were solved so that the soles are flat and the CoM sits at the support centre, at the stated trunk pitch. Head pitch follows the neck so the head keeps its attitude. Noisy hold: 20 starts with the stand task's spawn noise (±0.05 rad tilt, ±0.1 m/s, ±0.05 rad leg offsets), zero action for 3 s. A start counts as held if it ends within 3° of the clean still tilt and does not fall. Torque is the mean servo torque after a 3 s settle. ST3215-HS stall is 1.96 Nm (datasheet, UNMEASURED); the firmware current limit of 1.5 A out of 2.4 A stall would cap it near 1.2 Nm if torque scales with current. Limit margins are against the sim ranges / the measured stops.

| | friend (A) | F: neck 0 | C: knee+20, neck 0, pitch 0 | D: knee+30, neck 0, pitch 0 | **G: knee+30, neck 20, pitch −3.8** | H: knee+20, neck −20 | E: knee+40, neck −20, pitch +5 |
|---|---|---|---|---|---|---|---|
| L hip / knee / ankle | 36.93 / 54.68 / 20.99 | 34.61 / 54.68 / 23.31 | 38.50 / 74.68 / 35.62 | 43.22 / 84.68 / 40.90 | **52.60 / 84.68 / 35.31** | 35.32 / 74.68 / 38.80 | 36.13 / 94.68 / 52.98 |
| R hip / knee / ankle | −39.04 / −55.75 / −20.97 | −36.72 / −55.75 / −23.29 | −40.61 / −75.75 / −35.60 | −45.33 / −85.75 / −40.88 | **−54.71 / −85.75 / −35.30** | −37.43 / −75.75 / −38.78 | −38.24 / −95.75 / −52.97 |
| neck / head pitch | 20 / 20 | 0 / 0 | 0 / 0 | 0 / 0 | 20 / 20 | −20 / −20 | −20 / −20 |
| CoM h (mm) / τ (s) | 155.1 / 0.126 | 155.6 / 0.126 | 148.3 / 0.123 | 144.8 / 0.122 | 146.8 / 0.122 | 146.4 / 0.122 | 134.5 / 0.117 |
| margin back / front (mm) | 24.7 / 26.4 | 25.6 / 25.6 | 25.5 / 25.5 | 25.5 / 25.5 | 25.5 / 25.5 | 25.5 / 25.5 | 25.5 / 25.5 |
| hip–ankle / leg length | 90 % | 90 % | 85 % | 82 % | 82 % | 85 % | 78 % |
| thigh from vertical | 1.7° | −0.6° | 7.1° | 11.8° | 17.4° | 3.9° | 9.7° |
| CoM x per neck deg (mm) | 0.422 | 0.441 | 0.439 | 0.439 | 0.422 | 0.426 | 0.414 |
| tip window, sim (ankle deg; centre shift per 15° neck) | 16.5 (2.9) | 16.0 (3.1) | 17.5 (3.1) | 18.5 (3.25) | 18.0 (3.1) | 18.0 (3.1) | back side none to 20 |
| still pitch (sim) | −2.63 | −2.48 | +1.45 | +1.49 | −2.48 | +1.54 | +6.70 |
| noisy 3 s hold | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | **19/20 (1 fall)** | **19/20 (1 fall)** |
| max knee / hip pitch / ankle / neck torque (Nm) | 0.23 / 0.20 / 0.14 / 0.10 | 0.25 / 0.22 / 0.13 / 0.11 | 0.30 / 0.24 / 0.13 / 0.15 | 0.32 / 0.24 / 0.13 / 0.15 | 0.30 / 0.20 / 0.14 / 0.10 | 0.31 / 0.27 / 0.14 / 0.16 | 0.35 / 0.29 / 0.15 / 0.18 |
| smallest sim-limit margin | ankle 34° | ankle 32° | ankle 20° | ankle 14° | ankle 20° | ankle 16° | ankle 2° |
| smallest measured-stop margin | hip roll 21° | 21° | 21° | ankle 16° | hip roll 21° | ankle 18° | ankle 4° |
| self-collision / sole gap max | none / 1.4 mm | none | none | none | none / 1.3 mm | none | none |

Notes:
- All torques are at most 18 % of the datasheet stall. Head pitch (SCS0009, 0.23 Nm stall, UNMEASURED) is at 0.02–0.05 Nm.
- The ankle limit is what bounds the crouch: every extra degree of knee needs about 0.5° more ankle.
- The sole gap of about 1.3 mm is the CAD sole's 2 mm outer-edge relief (seen in the visual check), not tilt.
- The hip-pitch stops are UNMEASURED; the sim placeholder margins are large (more than 100°). The left knee stop is UNMEASURED; the mirror placeholder leaves 54° at G.

## 4. Recommendation
**Keep the friend's pose for the current ladder (servo stand → stand policy).** Every robot regression number was measured in it: the tip windows at three neck angles, the still pitch and roll, roll per hip roll, and the fitted CoM shift and head lever. Lowering the stance buys little static stability: τ −3 %, CoM −8 mm, and about +1.5° of sim tip window (16.5 → 18). The original's balance advantage over ours comes from its head being 36 % of its mass, not from its neck angle.

**If the user wants the duck-like crouch, use G** (exact angles in the table): knee +30 with hip and ankle re-solved, neck, head and trunk pitch unchanged. G:
- matches the original's leg-extension ratio exactly (82 %), with the thigh 17° from vertical (the original's is 32°);
- holds 20/20 noisy starts;
- has a sim tip window of 18°;
- loads the knee to 0.30 Nm;
- keeps at least 20° to every sim limit and at least 21° to every measured stop;
- leaves the head-lever calibration valid, because the neck stays at 20.

D and C put the neck at 0, which leaves the range in which the head lever was measured (5–35°) and gains only 4 % of lever. H and E (neck −20) each had one fall in 20, and E leaves only 2–4° to the ankle stop.

**What must be re-measured on the robot if the pose changes to G:**
- the three tip windows, which re-fit the total CoM shift;
- the still IMU pitch and roll;
- trunk roll per hip roll;
- the spawn pitch and trunk height, read off the model;
- both soles flat on the robot;
- the hip-pitch stops (UNMEASURED; G's hip is 15° further, at 52.6 / −54.7) and the left knee zero and stop (UNMEASURED);
- the standing torque and temperature over a few minutes at the knee (0.30 Nm vs 0.23).

The servo fit does not need redoing: it is joint-local.

**Freeing the neck on its own is not worth a separate change now.** head_home is a weak spring and is not what keeps the neck still. The original's own walk moves its neck only 4° p-p. And per degree, our neck shifts the CoM 0.42 mm, against a ±25 mm sole margin. If the neck is to be used, the original's tool is a head-pose command, and our obs layout had those slots removed (an invariant). A cheaper A/B for later, after a stand policy works on the robot, is head_home weight 0.5 → 0 in the stand task, one change per run.

## 5. Follow-up: hip roll and the waddle (2026-12-21)
Data and scripts: `pose_study/` next to `md_cloud_wt`.
- `run_stock_log.py` / `run_stock_log2.py` log the original's stock walk 441tzs6d on its own model (e8a2de51) at 50 Hz, 15 s, the first 2 s skipped. Logs: `orig_walk*_{0.0,0.3}.npy`.
- `hiproll_stats.py` analyses them.
- `hr_auth2.py` computes the lateral authority.

### Hip-roll axes
Both the original's and our hip-roll axes are world +x in the standing pose. So **opposite raw signs mean a mirrored, symmetric pose**, and the same sign means both legs are tilted the same world way.

### The original walking (cmd 0.3, achieved 0.13 m/s)
**Gait period.** Stride 0.40 s (left touchdown every 0.40–0.42 s, fundamental at 2.46 Hz), so a step every 0.20 s. Single support 95 % of the time, double support 5 %.

**Hip roll.**
- Left 8.4° peak-to-peak (7.5° from 5th to 95th percentile), mean −4.1°. Right 7.5° p-p (6.6°), mean +4.6°.
- The two hip rolls move **in phase in raw value** (correlation +0.48, phase −5°). With the same-world axes, that is common-mode: both legs swing the same world way, which sways the pelvis sideways over the feet.
- Their extremes fall near touchdown: about 90° from the contact signal, leading the CoM's lateral sway by 122°.
- The mean hip roll during left-only vs right-only stance differs by only 0.3°. The 8° swing happens within each step, not as a held per-stance lean.

**Trunk roll.** 7.1° p-p, which is −2.33° in left stance and +2.34° in right stance: toward the stance side.
- Since the stance hip roll barely changes, that roll appears with the stance foot rolling about 2–2.6°. This is approximate, from the foot body frame.

**Lateral CoM sway.** 17.4 mm p-p (15.7 from 5th to 95th percentile).
- Mean in single stance: +4.9 mm toward the left foot in left stance, −5.7 mm toward the right in right stance.
- The sole-centre stance width is 86.6 mm (foot bodies 117 mm apart). The sway is therefore 20 % of the sole-centre width peak-to-peak, and in each stance the CoM gets about 12 % of the way from the midline to the stance sole centre.
- It is a dynamic gait: the CoM is never brought over the stance foot.

**Standing (cmd 0).** Hip rolls −4.52 / +4.87, motion under 0.1°.

### Hip-roll range and lateral CoM authority
Method: in single stance with the stance foot flat, how far the stance hip roll can move the CoM toward that foot within the limits. These are geometry plus the provisional mass model.

| | original HOME | ours friend (sim limits) | ours G (sim limits) | ours G (measured stops) |
|---|---|---|---|---|
| hip-roll limits L / R | ±22.0 / ±22.0 | −17.2..20.9 / −20.9..17.2 | same | −25.3..22.9 / −29.9..19.2 |
| CoM height above hip-roll axis | 37 mm | — | 25 mm | 25 mm |
| CoM shift per degree of stance hip roll | 0.77 mm | 0.60 mm | 0.61 mm | 0.61 mm |
| sole-centre half-width (CoM to stance sole centre) | 43.6 / 42.9 mm | — | 51.7 / 48.4 mm | 51.7 / 48.4 mm |
| best shift toward the stance foot, L / R stance | 22.4 / 22.4 mm (51 % / 52 % of the way) | 15.6 / 12.6 mm | 15.8 / 12.8 mm (31 % / 26 %) | 17.3 / 19.4 mm (33 % / 40 %) |

What the table shows:
- The original's range (±22°) is about the same as ours. Ours is asymmetric, and **the sim's limits are 2–9° narrower than the robot's measured stops**. On the right, the sim allows −20.9° but the robot stops at −29.9°, so the sim gives our right stance only 12.8 mm where the robot could give 19.4.
- Per degree, our hip roll moves the CoM 21 % less (0.61 vs 0.77 mm), because our CoM sits only 25 mm above the hip-roll axis against the original's 37 mm.
- Our stance is wider: sole centres 100 mm apart vs 87 mm.
- Even so, the sway the original's walk actually uses (±5 mm) is well inside what our hip rolls can produce: 13–19 mm.

### The friend's hip rolls vs the original's HOME
- The original's HOME is −5.00 / +5.00, mirrored: each foot is tilted 5° inward, and the pose is symmetric.
- The friend's pose is −2.37 / −1.41, the same sign. Split into parts: −1.89° common mode (both legs tilted the same world way, a sideways lean of the trunk over the feet) and −0.48° of difference (left foot 0.5° more inward).
- The robot stands at IMU roll −1.48°. The sim stands at −1.19°, with the trunk rolled 1.0° when both soles are solved flat.
- No candidate in section 3 changed the hip rolls.

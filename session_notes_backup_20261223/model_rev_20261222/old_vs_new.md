# Model revision 2026-12-22: trunk electronics fix + CoM refit (branch model-rev-elec-friction, off one-robot d3d81d28)

**Change (user's facts, 2026-12-21 and 2026-12-22).**
- The 300 W buck (65 g) is not on the robot.
- The two UBECs (18 g each; one 12 -> 5 V for the Radxa, one for the head servos) sit at the BACK of the torso, in the
  old battery bay: trunk x -55.6..-34.6 mm. Their exact spot in the bay is assumed: centres (-51, -6, 25.5) and (-45.5, -5, 12) mm.
- Wiring (30 g) and the IMU are kept.
- Stage 1 rescales to the weighed 1120 g. Stage 2 refits TOTAL_COM_SHIFT_MM to the same 12 tip points
  (char_20261220_152615 friend, char_20261221_071355 G). Sweep: 11.8 / 12.8 / 13.4 / 14 / 16 / 18 mm.

| | old (one-robot d3d81d28) | new | note |
|---|---|---|---|
| "rest" scale factor (non-servo, non-head) | 0.699 | **0.925** | 219 g of estimates left instead of 290 (predicted 0.74: wrong) |
| "head" scale factor | 0.699 | 0.699 | unchanged |
| raw model before calibration | 1257.4 g | 1186.4 g | |
| TOTAL_COM_SHIFT_MM (least squares, 12 tips) | 11.8 | **12.8** | RMS: 11.8 -> 1.76, 12.8 -> **1.56**, 13.4 -> 1.62, 14 -> 1.61, 16 -> 1.97, 18 -> 2.59 |
| fit RMS / max | 1.44 / 2.5 deg | 1.56 / 3.0 deg | the 0.5 deg tip quantisation makes 12.8-14 a near tie; zero mean error at 13.4 |
| total CoM ahead of the trunk origin (x) | 30.8 mm | 30.9 mm | pinned by the tips, as it should be |
| total CoM height (z, trunk frame) | 7.9 mm | 6.0 mm | electronics lower in the bay |
| trunk_base mass | 212.1 g | 189.8 g | |
| trunk_base CoM x (ipos) | 56.97 mm | 61.53 mm | still outside the shell: NON-PHYSICAL, provisional |
| trunk inertia about its CoM, roll / pitch / yaw (g cm^2) | 1177 / 930 / 1552 | 1032 / **1195** / 1674 | pitch +29 % (predicted < 10 %: wrong) |

**Tip and still predictions that move.**
- Three tips move by exactly one search step (0.5 deg); none moves more:

  | tip | old | new | robot |
  |---|---|---|---|
  | friend neck +15 back | 4.0 | 4.5 | 4.0 |
  | friend neck +15 forward | -12.5 | -13.0 | -10.0 |
  | G neck -15 forward | -6.5 | -7.0 | -6.0 |
  | G neck +15 forward | -13.0 | -13.5 | -12.5 |

- Still pitch / roll and roll per hip roll move by at most 0.03 deg.
- Gate effect: the known gap "tip window width neck_+15" (friend) is 17.5 (was 16.5), so its entry is updated.
  Every other known gap stays within its 0.5 slack.

**Sway predictions (the robot's Dec 20 table probes, friend pose, P32).**

| probe | old trunk amp | new trunk amp | robot |
|---|---|---|---|
| squat 0.5 / 1 / 2 Hz, pitch | 1.02 / 0.82 / 0.79 | 1.06 / 0.73 / **0.21** | 0.54 / 0.67 / 0.66 |
| sway_lr 0.5 / 1 Hz, roll | 1.51 / 1.60 | 1.51 / 1.60 | 1.93 / 2.13 |
| sway_fb 0.5 Hz, pitch | 2.61 | 2.51 | 3.40 |
| **sway_fb 1.0 Hz, pitch** | 3.33 | **FALLS (29.9)** | 6.29, stays up |

Ankle sway sweep (+-2.5 deg; pitch amplitude, F = falls):

| Hz | 0.7 | 0.8 | 0.9 | 1.0 | 1.1 | 1.25 |
|---|---|---|---|---|---|---|
| old | 2.78 | 2.90 | 3.32 | 3.33 | F | F |
| new | 2.90 | 3.09 | 3.07 | **F** | F | F |

Both models have a fore-aft cliff, not a smooth resonance. The new model's cliff is 0.1 Hz lower. The robot at 1.0 Hz
rocked 6.3 deg and stayed up (its cliff is unmeasured, above 1.0 Hz). So at exactly 1 Hz the new model is more fragile
than the robot; below 1 Hz both models rock 2.8-3.3 deg (robot 3.4 at 0.5 Hz).
This is the fore-aft mode in swing_check.md (robot 1.85x from 0.5 to 1 Hz): the higher trunk pitch inertia brings the
sim's edge down onto 1 Hz.

**Not done here.** The servo load-friction refit (the robot session's new params file) is integrated when it arrives.

---
# Update 2026-12-22 (second pass): BOM electronics, ONE part-mass table, the CAD friend's weights

## Electronics lumps (BOM-robot 8.xlsx gives names and counts, no masses)
Placement: USER = the user said where; CAD = drawn in the designer's head CAD; ASSUMED = nobody said.

| BOM item | in the model as | g (source) | body | placement |
|---|---|---|---|---|
| Buck converter for controller x2 (UBEC 5 V 5 A) | elec_ubec_l / _r | 18 each (retailer listing; 16-21) | trunk | rear bay: USER; spot in the bay ASSUMED |
| Variable supply (12 A 300 W buck) | removed | 0 | - | not on the robot (USER) |
| IMU MPU-6050 (GY-521) | elec_gy521 | 1.8 (vendor) | trunk | on the IMU Holder (CAD) |
| Buzzer | elec_buzzer (NEW) | 2 ESTIMATE | trunk | ASSUMED (torso wiring centroid) |
| (wiring, not a BOM line) | elec_torso_wiring / head_wiring | 30 / 8 ESTIMATE | trunk / head | ASSUMED |
| Radxa Zero 3W (+ 32 GB SD) | Controller | 13.5 ESTIMATE | head | CAD |
| Driver for Motor1: Waveshare bus servo adapter | Driver 1 | 16 (Waveshare page) | head | CAD outline; which outline is which board: open |
| Driver for Motor2: FE-URT-1 | Driver 2 (was a 2nd Waveshare, 16) | 12.5 (Seeed listing) | head | CAD outline |
| Camera Radxa 8M IMX219 | Camera | 5 ESTIMATE | head | CAD |
| Microphone INMP441 | Mic | 1.2 ESTIMATE | head | CAD |
| Mini speaker 2440 4 ohm 2 W | head_speaker (NEW) | 8 ESTIMATE | head | ASSUMED (head cover's mass centre); head vs trunk: open |
| Speaker Module WeAct I2S PCM5100A | head_amp (NEW) | 2 ESTIMATE | head | ASSUMED (on the speaker) |
| Motor1 ST3215 x11 / Motor2 SCS0009 x4 | servos | 68 (Waveshare page) / 13.2 | legs+neck / head | CAD |
| Battery 3S 3300 | not on the robot | 0 | - | tethered (USER) |

Effect on the training model (head still forced to 210 g by stage 2, total to 1120 g):
- calibration factors: head 0.699 -> 0.673, rest 0.925 -> 0.917;
- trunk_base 189.8 -> 190.8 g, trunk CoM x 61.53 -> 61.31 mm;
- the tip fit is unchanged: RMS 1.56 deg, mean error -0.29 deg, shift 12.8 mm still the least-squares value.

## ONE part-mass table: cad/part_masses.json
29 printed parts, each with: body, shell_infill_estimate_g (PLA 1.24, 0.85 mm walls, 15 % infill), model_g (the training
model's grams), cad_friend_g + the friend's name for it + source "CAD friend, approx, 2026-12-21 (weighed or slicer:
not yet known)". `use` picks the column; `calibrate: false` turns the uniform scale factor off. Training uses
"model" + calibrate true (unchanged). Mappings that are judgements: "Base Plate 21" -> Bae Plate (the head's plate);
"Foot 27-38" -> 32.5 g each foot; BatteryHolder 15 g is 1.85 g/cm3 on its CAD volume (so the print differs from the CAD).
No friend weight: Body_Base_Plate, Shell_Motor_Cover_Left/Right, Pitch M Bearing, Roll Bearing, F Motor Jaw (keep the
unscaled estimate in the what-if).

Printed parts: model 213 g (body+legs 140, head 73); friend 344 g (217 + 117 given, + 7 g estimates for the missing six).
The biggest friend-vs-model gaps: feet 65 vs 27, Body_L/R 48 vs 36, Hip_L/R 24 vs 13, Head Cover 51 vs 30, BatteryHolder 15 vs 8.

## What-if: the friend's weights as given, no scale factor (training model NOT changed)
Head moment about the neck pinned to the measured value (lever 122.6 mm at 210 g): HEAD_MOMENT_SCALE is a ratio to the
calibrated model and would otherwise give the raw-weight head 47 % more moment than measured.
Built with Driver 2 at 16 g (before the FE-URT-1 change): subtract 3.5 g from the totals and the head.

| | servo 68 g (datasheet) | servo 55 g (hypothesis) | robot |
|---|---|---|---|
| total | 1286.6 g (1283 with FE-URT-1) | 1143.6 g (1140) | 1120 g weighed |
| head past the neck (before stage 2) | 224.4 g (221) | 224.4 g (221) | 200-220 g |
| CoM shift still needed (zero mean tip error) | ~14.0 mm | ~14.1 mm | |
| fit RMS at 12.8 / 13.4 / 14 / 18 mm | 1.86 / 1.84 / 1.77 / 2.52 | 1.58 / 1.53 / 1.47 / 2.31 | committed model 1.56 |
| fit with no shift (0 mm) | 8 of 12 tips not found (falls back), RMS 6.4 | same, RMS 6.1 | |

Reading: the friend's printed weights add ~130 g. With 68 g servos the robot would weigh ~1283 g, 163 g over the scale;
with 55 g servos it lands at ~1140 g, 20 g over (inside the weighing range). So the 55 g servo hypothesis is what makes the
friend's numbers agree with the scale; it must be checked by weighing ONE ST3215 (needs no CAD). The head at ~221 g sits
1 g over the user's 200-220. The CoM shift does NOT go away: at the same 12.8 mm shift the friend's weights put the total CoM
1 mm further back (11.3 vs 12.3 mm ahead of the ankle), and the tips still want the same ~14 mm forward shift. The forward CoM is not explained by printed-part masses.

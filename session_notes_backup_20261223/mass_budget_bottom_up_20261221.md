# Bottom-up mass budget, no scale factor (2026-12-21)

Read-only on `md_cloud_wt` (commit f11db929). Geometry is the user's CAD (`cad_inputs/asm_v3`, `cad_inputs/head`), read with `cad/build_mjcf.py`'s own readers and moment integrals.
- `part_geometry.py` writes `parts.json`: every part's volume, area and centroids.
- `budget.py` computes the budget. Re-run it with the real print settings:
  `cd md_cloud_wt && .venv/bin/python -I ../mass_budget/budget.py ../mass_budget/parts.json --wall <mm> --infill <0..1> [--rho 1.24e-3] [--solid Foot_Left,Foot_Right]`
- `items_table.md` is the full item table (item, g, position, source); `budget_default.json` is the default run.

**Check:** with the build's old inputs, this code reproduces the build's raw totals exactly: 1257.4 g total and 286.9 g head subtree.

## Printed-part model
Each printed part's mass is computed from its CAD volume and surface area, as a function of the print settings:

`mass = rho × (infill × V + (1 − infill) × A × min(wall, V/A))`

The part's centre of mass is the shell and core centroids weighted the same way. Defaults: PLA 1.24 g/cm³, wall 0.85 mm (2 × 0.42 mm perimeters), infill 15%.

## Inputs that changed from the model
| Item | Model had | Budget uses | Source |
|---|---|---|---|
| Scale factor on printed parts and electronics | ×0.70 (MASS_CALIBRATION) | none | |
| 12 A 300 W buck | 65 g at trunk (3, 0, 26) | 0 | user: not on the robot |
| 2 × UBEC 5 V 5 A | 21 g each, at x = 3 | 18 g each, at the rear of the torso (user, 2026-12-21): in the old battery bay behind the battery-holder plate, centres (−51, −6, 25.5) and (−45.5, −5, 12), long side across the robot (`torso_free_space.py`, 1 mm free-space map) | 18 g for the same SKU at another retailer (range 16–21) |
| Driver 2 | 16 g (2nd Waveshare adapter) | FE-URT-1, 12.5 g | Seeed listing |
| Speaker and amp | in LUMP_G, not placed | 8 g + 2 g at the head shell's mass centre | position assumed |
| Pitch M Gear, Gear Yaw | 1 g lumps | printed parts | |

Unchanged:
- ST3215-HS: 68 g (Waveshare page).
- SCS0009: 13.2 ± 1 g (retailer table; Feetech publishes no mass).
- Waveshare Bus Servo Adapter (A): 16 g (Waveshare page).
- Radxa Zero 3W 13.5 g and camera 5 g: estimates, no vendor masses found.
- Wiring as its own line: torso 30 g, head 8 g (estimates).

## Predictions (standing pose, spawn pitch; x forward)
| Walls / infill | Total (g) | Head past neck (g) | Whole-robot CoM x (mm) | Head moment / model's |
|---|---|---|---|---|
| 0.85 mm / 15% (current assumption) | **1191.9** | **205.7** | **6.7** | 0.83 |
| 0.85 / 10% | 1185.9 | 204.7 | 6.7 | 0.83 |
| 0.85 / 20% | 1197.9 | 206.7 | 6.8 | 0.84 |
| 0.42 / 15% | 1091.1 | 164.3 | 6.5 | 0.67 |
| 1.26 / 15% | 1245.5 | 220.2 | 6.7 | 0.89 |
| 0.85 / 15%, feet solid | 1239.0 | 205.7 | 7.3 | 0.83 |
| **Measured** | **1120 (1087–1150)** | **200–220** | **20.7** (the CoM at which the model reproduces the tip windows) | 1.00 |

Breakdown at 0.85 / 15%: servos 800.8 g, printed 257.1 g, electronics 96.0 g, wiring 38.0 g.

## Which items carry the gap
**Total, 72 g heavy.** The head is right at 205.7 g, so the 72 g lies in the body and legs. There are three candidates:
- The 11 ST3215-HS at 68 g each. A real mass 6.5 g lower per servo would close the whole gap.
- The 30 g torso wiring, which is an estimate.
- The body and leg printed parts, about 151 g at the default settings.

**CoM, 14.0 mm behind the target.** This is 16,700 g·mm of forward moment, and placing masses can't supply it:

| Change | CoM x shift |
|---|---|
| Removing the 300 W buck and moving the UBECs to the IMU | +0.06 mm (the buck sat at x = +3, about the CoM) |
| Both UBECs moved to the very front of the shell (not where they are) | +1.4 mm |
| Torso wiring moved to the very front of the shell | +0.9 mm |
| Both bus boards moved to the face | +1.0 mm |
| Speaker and amp moved to the face | +0.3 mm |
| Radxa moved to the face | +0.2 mm |
| Battery holder removed, if it is off the robot | +0.3 mm |
| Any print setting | ±0.3 mm |
| Extra mass needed at the face to supply the full 14 mm | 460 g |

**Head moment about the neck axis.** The bottom-up value is 0.83 of the measured model's, so the measurement also places the head's mass further forward than the parts list does.

**Joint-zero offsets, both legs mirrored, feet flat** (computed on the model):

| +1° of | CoM x shift | Trunk pitch change |
|---|---|---|
| hip pitch | −0.80 mm | −1.0° |
| knee | +1.52 mm | +1.0° |
| ankle | −2.28 mm | −1.0° |

To move the CoM 14 mm with the trunk pitch unchanged would take hip +9.5° with ankle −9.5°. An ankle error alone would take about 6°, and would tilt the trunk by 6°.

## Update 2026-12-21: UBECs at the rear of the torso
The user corrected the UBEC position: they sit toward the back of the torso, not by the IMU.
- **Where they fit.** A 1 mm free-space map of the CAD torso was built from the shells, base plate, battery holder, IMU holder and board, hip-yaw servos and brackets, and neck servo, with 1 mm clearance. The only room at the rear is the old battery bay behind the battery-holder plate: x −61.5…−35, y −33.5…34.5, z −0.5…46.5 mm, about 69 cm³.
- **Placements.** A 50 × 17 × 10 mm UBEC fits there 3150 ways, every one with its centre at x −52 to −41 mm.
- **Pair used.** (−51, −6, 25.5), lying 10 × 50 × 17; and (−45.5, −5, 12), lying 17 × 50 × 10.
- **Result.** Whole-robot CoM x goes from 6.7 to **5.4 mm (−1.3 mm)**. Over every placement in the bay the change is −1.1 to −1.4 mm. The gap to the tip-test CoM (20.7 mm) grows from 14.0 to **15.3 mm**. The total is unchanged at 1191.9 g. Numbers in `budget_ubec_rear.json`.

## Update 2026-12-21: the real print settings (user): ABS, 100% infill except feet at ~50%
Run: every printed part solid ABS; feet use the shell formula (wall 0.85 mm, infill 50%). UBECs at the rear, no 300 W buck. Files: `budget_abs_1.04e-3.json`, `budget_abs_1.05e-3.json`, `budget_abs_1.07e-3.json`.

| ABS density (g/cm³) | Total (g) | Printed (g) | Head past neck (g) | CoM x (mm) | Gap to 20.7 (mm) | Head moment / model's |
|---|---|---|---|---|---|---|
| 1.04 | 1213.1 | 278.3 | 203.2 | 5.5 | −15.2 | 0.82 |
| 1.05 (value used) | 1215.8 | 281.0 | 204.2 | 5.5 | −15.2 | 0.83 |
| 1.07 | 1221.1 | 286.3 | 206.1 | 5.6 | −15.2 | 0.84 |
| **Measured** | **1120 (1087–1150)** | | **200–220** | **20.7** | | **1.00** |

Fixed lines: servos 800.8 g (11 × 68 + 4 × 13.2), electronics 96.0 g, wiring 38.0 g. Each foot is 20.7 g at 1.05.

**Left uncertain, in grams:**
- **Estimates with no vendor figure:** 67.7 g in all.
  - Wiring 38 g: torso 30, head 8.
  - Head boards 29.7 g: Radxa Zero 3W 13.5, speaker 8, camera 5, amp 2, mic 1.2.
- **Vendor masses from a single, unverified listing:**
  - UBECs 36 g; listings range 32–42.
  - Bus boards 28.5 g.
  - SCS0009 52.8 g, ±4.
- **The 11 ST3215-HS at 748 g,** from the Waveshare page. Whether that figure includes the horn and lead is not stated.
- **Not counted at all:** fasteners, the buzzer, the SD card, horn screws.

**Where the excess sits.** The total is 63–71 g above the 1150 g top of the measured range, and 93–101 g above 1120. Even with every estimated line set to zero (−67.7 g), the total is 1145–1153 g. So the excess has to sit in the vendor-mass items, chiefly the servos (8.5 g per ST3215-HS closes 1120), or in the printed parts being below full density.

**Head.** The mass is inside the measured range. Its moment about the neck axis is still 0.82–0.84 of what the tip tests imply.

**Feet with 3 walls (printer, 2026-12-21).** Sides use 3 × 0.42 = 1.26 mm and top/bottom 3 × 0.2 = 0.6 mm, assuming the foot is printed sole-down. The foot's side area is 47.5 cm² and its top/bottom area 53.0 cm², which gives an area-weighted wall of 0.912 mm at 50% infill. Each foot is then 21.0 g at 1.05, up from 20.7. Totals: 1213.8 / 1216.4 / 1221.8 g at 1.04 / 1.05 / 1.07. Head and CoM unchanged: head 203.2–206.1 g, CoM x 5.5–5.6 mm, gap −15.2 mm, head moment 0.82–0.84. Files: `budget_abs3w_*.json`.

## Questions for the user
2. **Weigh one ST3215-HS** with its horn and its lead.
3. **Torso:** are the two UBECs in the old battery bay behind the battery-holder plate? Is the battery holder still fitted? Is the BOM's buzzer on the robot, and where?
4. **Head boards:** which board is "Driver 1" (left) and which is "Driver 2" (right)? Are both bus boards in the head? Where are the speaker and the amp?

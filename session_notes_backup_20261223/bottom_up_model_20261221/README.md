# Bottom-up mass model: regression without fudges (2026-12-21, from md_cloud_wt @ f11db929, no repo change)

Build: `build_bu.py` runs cad/build_mjcf.py with MASS_CALIBRATION = None, the 300 W buck removed, the two UBECs
18 g in the rear bay (budget_ubec_rear.json placements), and stage 2 cut to the measured sole only (no HEAD_G,
no x1.57 head lever, no 13.8 mm trunk shift). `fixhead.py` then gives neck_pitch and jaw_soft the budget's mass
and CoM (Driver 2 = FE-URT-1 12.5 g, speaker + amp 10 g). Every body matches mass_budget to 0.1 g / 0.1 mm;
total 1191.9 g. Inputs needed to rebuild: a copy of cad/ with cad_inputs/feetech at cad/head/feetech, and a copy
of src/mjlab_microduck/robot/microduck as the --robot-dir (paths are in build_bu.py).
`regress.py` = scripts/robot_regression.py's tip windows, still pose and roll ratio, in the gate's order, on any
scene / pose (friend or G) / mirrored joint-zero offset. On the repo model it reproduces the gate exactly.
Predictions were written first: predictions.md. Results: *.json (tag = file name).

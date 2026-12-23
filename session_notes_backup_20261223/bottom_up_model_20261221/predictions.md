# Predictions, written 2026-12-21 BEFORE building or measuring anything below
Model "bottom-up": CAD geometry + measured sole; masses from mass_budget (0.85 mm / 15 %), no MASS_CALIBRATION,
no 13.8 mm trunk shift, no HEAD_G / x1.57 head lever, UBECs at the rear, no 300 W buck. Total 1191.9 g,
head 205.7 g, CoM x 5.4 mm (15.3 mm behind the tip-test CoM). Regression = scripts/robot_regression.py procedures.
Rule of thumb used: 1 deg of ankle = 2.28 mm of CoM x (mass_budget README).

(a) bottom-up, friend's pose. Window centres move BACK by ~15.3/2.28 = 6.7 deg of ankle.
    neck 0   : back +1.5 / fwd -15   (robot +6.5 / -7.5)   -> both outside 1.5 deg
    neck -15 : back +4.0 / fwd -12.5 (robot +9.5 / -4.5)
    neck +15 : back -0.5 or "tips at once" / fwd -17 (robot +4.0 / -10.0)
    neck shift per 15 deg: 2.4 (head moment 0.83 of the measured model's), robot 2.75
    widths ~16.5 (robot 14); still pitch -2.9 / roll -1.2 (robot -3.39 / -1.48); roll ratio 0.61 (robot 0.70)
    -> regression: tip points all 6 MISS, still/roll pass, ratio misses as now.
(b) bottom-up, pose G: width ~18, centre ~6.5 deg behind (a)'s robot-matched centre:
    neck 0 back ~+2.5 / fwd ~-15.5; still pitch ~ -2.6 (study's measured-model G: -2.48).
(c) joint-zero error that reproduces the robot's tip points on the bottom-up model (both legs, mirrored):
    ankle alone ~ +6.5 deg (sign: robot ankle actually leaned forward of the commanded value);
    hip pitch alone ~ 15-20 deg (hip moves CoM 0.8 mm/deg but tilts the trunk); knee alone ~ 4-5 deg.
    Any of these also moves the still pitch by about the same number of degrees (README: 1 deg trunk per deg),
    so the robot's still pitch (-3.39, within 0.7 of the sim) argues against a large single-joint error.

# Mass rebuild 2026-12-22 (model-rev-elec-friction)

Rule: ST3215 55 g; printed = slicer g x 36/46 (0.7826); unlisted = own shell estimate x 0.7826/0.8208; one fastener line; head not forced.

Parts total 1063.12 g; fasteners/horns/leg wiring 56.88 g (5.688 g on each of 10 trunk+leg ST3215); overshoot 0.0.

| body | old g | new g | diff |
|---|---|---|---|
| trunk_base | 190.8 | 245.6 | +54.8 |
| yaw2roll | 73.7 | 66.2 | -7.5 |
| hip_l | 6.5 | 9.4 | +2.9 |
| upper_leg_left | 151.6 | 137.5 | -14.1 |
| leg | 71.9 | 65.4 | -6.5 |
| ankle_left | 13.5 | 25.4 | +11.9 |
| neck | 84.9 | 73.7 | -11.2 |
| neck_pitch | 7.4 | 8.1 | +0.7 |
| yaw_roll_motion | 22.1 | 17.8 | -4.4 |
| jaw_soft | 180.5 | 167.1 | -13.4 |
| bearing_roll | 73.7 | 66.2 | -7.5 |
| hip_l_2 | 6.5 | 9.4 | +2.9 |
| upper_leg_right | 151.6 | 137.5 | -14.1 |
| leg_2 | 71.9 | 65.4 | -6.5 |
| ankle_right | 13.5 | 25.4 | +11.9 |
| head past neck link | 210.0 | 193.0 | |
| total | 1120.0 | 1120.0 | |

CoM shift refit on the 12 tip points (fit.py): 4 mm RMS 5.13, 9 mm 3.23, 13.9 mm 2.07, 14 mm 2.07 (mean err 0.04), 19 mm 3.23. Chosen 14.0. Old 12.8 mm RMS 1.56.
Head lever about neck pitch (friend pose): 103.8 mm, 20.0 g.m; the robot's tip windows imply 1.57 x the CAD head moment (old forced model: 122.3 mm x 210 g = 25.7 g.m).

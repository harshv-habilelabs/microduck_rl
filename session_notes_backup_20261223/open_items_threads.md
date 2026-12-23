# Open items (Dec 22, evening)

Each line: what, owner, status (sent / applied / verified).

| What | Owner | Status |
|---|---|---|
| Hip-yaw sign: servos 3 and 4 both -1 in the robot map | robot session | applied on the robot (map e3ac1a7e, backup eb560ae0); verified by the harness loading it |
| Hip-yaw ranges in the sim from the mirrored measured stops; pose G yaw signs | walk session | applied in 3116d57e; verified by me in the XML at f7009e25 (left -18.8..+42.6, right mirrored) |
| G constants and pose files with the hip-yaw home negated | robot session | waiting for the walk session's hash |
| Servo refit: duty-to-torque fixed at 321-343 counts/N.m (R about 6.6 ohm), load friction fitted on the loaded squat (char_20261222_130057), viscous and armature with it; held-out rises and static holds | walk session | applied without optimiser in c6662576 (R 6.78, load friction x0.6); notebook pinned in f7009e25; gate and clean-clone smoke passed per the walk session; file and pin verified by me |
| Sim tips with the new servo | walk session | done: neck tip -47 (robot -47), forward tips match, back side still 2.5 deg late in the sim |
| Back-tip gap (robot 2.5-3 deg earlier than sim; body turns 15 % more than encoders show, jump before the tip) | chief + user | open; ruled out: masses, pad material, joint sag, CAD rocker, leg mismatch, load reversal; paper depth is pressure, not shape (user); morning: rock each foot by hand, check foot screws |
| KP_SCALE 1.0 (measured Dec 19, holds agree) against 0.84 | walk session | not applied; candidate for the next A/B run |
| CoM randomisation in the phase task is +-5 mm (bring-up), not +-23 | chief | told the user; widen in a later run |
| Segment masses by motor effort | nobody | closed: not separable on this robot; model keeps part weights |
| Sole edges as fit parameters | nobody | cancelled: geometry is the CAD |
| Push + Kaggle run | chief | pushed f7009e25 to habile Dec 23; Kaggle version 2 of microduck-walk-poseg-c6662576 started Dec 23, gate clear, smoke passed, training confirmed in the Kaggle log at iteration 6 (6.3 s per iteration, ETA about 9 h); W&B run habile-labs/mjlab_microduck/runs/p7hbx9ja; check the log every user turn; notebook intro text still says CoM +-23 mm, code is +-5 mm |
| Realtime permission on the Radxa | robot session | approved by the user, not applied |
| Old ~3.8 GB of run folders | chief | asked the user, no answer |

Parked by the user: show brain, booth, voice, game screen.


## Roadmap held for the user (Dec 23)
- Natural settling poses: find the poses the body holds with little motor effort, from set starts and from fallen positions. Owner: chief to raise after the first 1-2 training runs. Status: parked behind the first runs, by the user's order.
- Back-tip gap: open. Ruled out so far: masses, pad material, joint sag, CAD rocker, leg mismatch, load reversal. Next: user checks foot play and screws, power off.
- Playful routine (deploy/play.py: rise, sit, rise, sway, neck, half waddle, push recovery, jerk fix): owner session duck-play (local_7a0efb97-4bf6-48ae-95e5-af2162a499d0), started Dec 23, sim first; it may add optional params to robot_io_hw.py/harness.py, so the old robot session must not edit those until it reports.
- Second parallel run on Colab (user idea Dec 23): chief proposed gain 1.0 A/B; waits on the user.
- User idea Dec 23, training on the real robot: answered, not adopted for from-scratch; real-robot tuning happens through the hand script.

# Microduck symmetric standing pose: 10 leg servos

Made 2026-12-20, with the head fitted.
Pose file: `stand_pose_sym.json`. Measured limits: `joint_limits.json`.
Scripts: `limits.py` (finds the limits), `sym.py` (moves into the pose and reports loads and tilt).
All files are in `~/robot_scripts` on the Radxa and in `radxa_backup/robot_scripts` on the laptop.
`robot_pose.json` has not been changed.

## 1. Why this pose was made

The old standing pose (`stand_pose_head.json`) was tuned partly by hand after the head was fitted.
It stood, but the two legs did not mirror each other:

| Joint pair | Difference between right and left (old pose) |
|---|---|
| Knees 6 / 2 | **11.6°**: robot-left knee bent more |
| Ankles 10 / 8 | 4.0° |
| Hip roll 1 / 5 | 3.8° |
| Hip yaw 4 / 3 | 0.4°: already fine |

A leg that is bent more carries the body differently, so one side worked harder and the robot leaned to one side (sideways tilt +5.1°).
The goal was a pose where **both legs are mirror images** and **the load is shared equally**, as a clean base for walking and balance work.

## 2. How the limits were found

Positions are servo steps: 0 to 4095 is one full turn, so **1° ≈ 11.4 steps**.

**I did not set these limits; they are the robot's mechanical stops, which I measured.**
The servos have no software angle limit set: every servo still allows its full 0 to 4095 range.

Method (`limits.py`), one servo at a time, robot held in the air with the feet free:

1. All other leg servos hold their position.
2. The tested servo moves slowly (about 11°/s) in the + direction.
3. It stops as soon as **any** of these happens:
   - the servo falls behind its target by more than 45 steps (about 4°), which means it is **blocked by something**;
   - the load goes above 20%;
   - the user presses Enter in the "ROBOT STOP" window.
4. It records that position as the limit, **backs off 3°** so it never keeps pushing, then repeats in the − direction and returns to its start.

Every stop below was found by the "blocked" check at low load. The user never needed the STOP button, and nothing was forced.

## 3. Measured limits and the chosen pose

"Mid" is the middle of the joint's range. "From mid" is how far the stand pose sits from that middle.
Directions are as the user sees the robot from the front.

| Servo | Side (robot's own) | Joint | + direction | Stop low | Stop high | Range | Mid | **Stand pose** | From mid | Room to low / high stop | Load when standing |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Right | Hip roll | outward | 1831 | 2329 | 44° | 2080 | **2068** | −1.1° | 21° / 23° | −3.2% |
| 5 | Left | Hip roll | inward | 1745 | 2295 | 48° | 2020 | **2032** | +1.1° | 25° / 23° | +2.4% |
| 4 | Right | Hip yaw | radially forward | 1739 | 2544 | 71° | 2142 | **1996** | −12.8° | 23° / 48° | +3.1% |
| 3 | Left | Hip yaw | radially back | 1462 | 2271 | 71° | 1867 | **2012** | +12.8° | 48° / 23° | −1.5% |
| 7 | Right | Hip pitch | back | no stop | no stop | free | n/a | **2143** | n/a | n/a | +1.1% |
| 9 | Left | Hip pitch | forward | no stop | no stop | free | n/a | **1920** | n/a | n/a | −1.2% |
| 6 | Right | Knee | forward | 1044 | 3474 | 214° | 2259 | **2459** | +17.6° | 124° / 89° | +0.8% |
| 2 | Left | Knee | back | 844 | 3247 | 211° | 2046 | **1846** | −17.5° | 88° / 123° | −2.8% |
| 10 | Right | Ankle | down | 1312 | 2798 | 131° | 2055 | **2293** | +20.9° | 86° / 44° | −3.2% |
| 8 | Left | Ankle | up | 1345 | 2852 | 132° | 2099 | **1861** | −20.9° | 45° / 87° | +2.9% |

What the limits show:

- **Hip roll (1, 5):** small range, 44° and 48°. The leg can only tilt outward or inward about 22° each way before the bracket stops it. In the earlier get-up work, servo 5 also hit a stop at about +25° inward.
- **Hip yaw (3, 4):** both 71°, and they mirror each other closely, so the assembly is accurate here.
- **Hip pitch (7, 9): no mechanical stop.** Each swung about ±155° without hitting anything. Servo 7 only "stopped" at 4083, the end of the servo's own number range. The get-up moves already use ±154° here.
- **Knees (6, 2):** firm stops at both ends, 214° and 211°, so the two sides nearly match.
- **Ankles (10, 8):** firm stops at both ends, 131° and 132°, so the two sides nearly match.

## 4. How the pose was calculated

The left and right servos are mounted mirrored: a + move on one side equals a − move on the other.
For each pair with real stops (hip roll, hip yaw, knee, ankle):

1. Find each servo's mid position (the halfway point between its two stops).
2. Measure how far the old pose sat from mid on each side.
3. **Split the difference evenly:** both sides get the same distance from mid, mirrored (right +x°, left −x°).

Splitting evenly keeps the robot's overall height and posture almost the same as the old pose. Only the left/right mismatch is removed.

Changes from the old pose:

| Servo | Old | New | Change |
|---|---|---|---|
| 1 hip roll | 2047 | 2068 | +21 steps (≈2°) |
| 5 hip roll | 2010 | 2032 | +22 steps (≈2°) |
| 6 knee | 2393 | 2459 | +66 steps (≈6°) |
| 2 knee | 1780 | 1846 | +66 steps (≈6°) |
| 10 ankle | 2270 | 2293 | +23 steps (≈2°) |
| 8 ankle | 1838 | 1861 | +23 steps (≈2°) |
| 3 / 4 hip yaw | 2010 / 1994 | 2012 / 1996 | none needed (already symmetric) |
| 7 / 9 hip pitch | 2143 / 1920 | 2143 / 1920 | **unchanged**: no stops to measure against (see section 6) |

Every joint keeps at least 21° of room before any stop, so the pose never rests against a limit.

## 5. Result (robot standing on the table, user holding)

- All 10 servos reached their targets to within 1°.
- **Total leg load: right 11.4%, left 10.8%**, which is shared almost equally. Each mirrored pair has similar loads with opposite signs, which is what equal work looks like on mirrored servos.
- All loads are small (≤ 3.2%).
- **Sideways tilt +1.8°** (old pose +5.1°), so the robot is nearly level side to side.
- Front-to-back tilt −6.5° (leaning slightly back; old pose −7.6°). The head counterbalances it.
- The user's hand was on the robot, which may have affected the tilt and load readings a little.

## 6. Still open

- **Hip pitch 7 / 9:** these could not be checked against stops. Check by eye from the side: with both feet flat, they should line up front to back. If one is further forward, adjust 7 and 9 by the same amount in opposite directions.
- Check that it stands **unaided**, then decide whether to copy this pose into `robot_pose.json`, keeping a backup first. The walking and stand scripts read their base pose from that file.

## 7. Commands

```bash
cd ~/robot_scripts
python3 sym.py             # ramp into stand_pose_sym.json (4 s), then print loads + tilt
python3 sym.py readonly    # print loads + tilt only, no movement
python3 limits.py SID 160  # re-measure one servo's stops (robot held in the air!)
```

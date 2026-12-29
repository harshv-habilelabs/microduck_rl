# Running the play routine on the robot

> The first routine (23 Dec 2026), kept as reference. Today's walks and turns start with `deploy/duck.sh`: it looks how the duck is, stands it up by itself if needed and folds it at the end.

What it does, by itself after ONE Enter (about 50 s): wakes and looks around, stands up, sits, stands up, sways
happily, shifts its weight and lightens each foot, takes small steps, sits.

## Before (robot powered, nothing moving)
Copy the three changed files to the robot, old versions kept as .bak_play:

    . deploy/robot_env.sh; KEY=$ROBOT_KEY; R=$LOGIN@$ROBOT_HOST; D=microduck_robot_harness
    ssh -i $KEY $R "cd $D && for f in harness.py charrun.py play.py; do [ -f \$f ] && cp -n \$f \$f.bak_play; done; true"
    scp -i $KEY deploy/harness.py deploy/charrun.py deploy/play.py $R:$D/

## What you do, every run
1. Put the robot on the table in its low sit crouch, both soles flat, tether slack, clear space all round.
2. Hold it lightly by the body and press Enter once. Only now do the servos switch on; they take 2 s to settle into the sit.
3. Let go when it sits by itself. Do not catch it early: the guard needs room.
4. At the end it sits and asks: hand on it, Enter = power fades out.
To stop at any time: Ctrl+C, then Enter = it sits down. If it falls, Ctrl+C and Enter releases the servos.

## Runs, in this order (go on only if the one before looked right)
Each is `deploy/robot_run.sh play --constants policy_constants_onerobot53_G.json --play-opts "..." --purpose "..."`

| # | play-opts | Looking for |
|---|---|---|
| 1 | `hz=50,rise_s=3,sit_s=3,parts=wake+rise+sit+rise+sit` | the old way, as the comparison |
| 2 | `hz=100,rise_s=3,sit_s=3,parts=wake+rise+sit+rise+sit` | same speed, finer stream: smoother? |
| 3 | `hz=100,parts=wake+rise+sit+rise+sit` | 2 s instead of 3 s: smoother still? |
| 4 | `parts=wake+rise+sway+sit` | sway; push it gently with a finger |
| 5 | `parts=wake+rise+sway+lift+sit` | gentle half waddle: the feet go light, may not leave the table |
| 6 | `lift_mm=10,parts=wake+rise+sway+lift+sit` | the feet should leave the table; hand very close, this one can tip forward |
| 7 | (leave --play-opts out) | the whole routine |

In run 1 also watch the head: slow nod and slow look, no buzz. If it buzzes, stop and say so.

After runs 1-3 compare: % of ticks a knee does not move while told to, tick-to-tick speed change, gyro shake.
Old squats: 35-41 %; old 3 s rise: 20 %, 1.5-1.7 counts, 0.065 rad/s. Also check write spacing at 100 Hz (budget 8.8 of 10 ms).

Stomp runs have their own sheet: [STOMP_RUN.md](STOMP_RUN.md).

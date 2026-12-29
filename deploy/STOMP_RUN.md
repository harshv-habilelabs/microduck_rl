# Stomp runs: what each one does, what to watch

**One stomp:** the hips lean the body sideways while one leg gets a little longer and the other a little shorter. That leg push is what throws the weight across and frees a foot. Each try is 4 left-right cycles, faded in and out over 2 s, with 2 s of standing before the next.

**Every run:** duck sitting on the table, tether slack, hand near. Type the command, press Enter once. It stands, does its tries, sits. Ctrl+C at any moment makes it sit. At the end, hand on it, Enter again to let the motors go soft.

| Run | Type | What changes | What to watch | What our sim expects |
|---|---|---|---|---|
| Sensor check | `./imucheck.sh` | Nothing moves, 5 s | Nothing | About 500 readings a second |
| 1 | `./stomp1.sh` | 0.5 s rhythm, leg push 3, then 4.5, then 5.5 mm | At which try do the feet leave the table? | 3: feet stay down, leans 8°. 4.5: barely light, leans 11°. 5.5: both feet lift clearly, leans 15° |
| 2 (done twice) | `./stomp2.sh` | Push 5 mm, rhythm 0.6, then 0.5, then 0.45 s | Real result: 0.6 steady both times; 0.5 steady once, tipped once | |
| **Next** | `./stomp5.sh`, two times | Hip motors at 60° (8 mm lower), push 3 mm, 0.8 s per foot (1.6 s left-right), same try twice | Are all four tries alike? | Never fell in 8 repeats. Leans 8°, feet stay down. Stops by itself at 13° |
| 3 | `./stomp3.sh` | 0.5 s, push 4.5 mm; head still, tilting with the body, tilting against it | Does the head help? | Still: barely light. With the body: feet lifted in 4 of 8 repeats. Against: feet stayed down in all 8 |
| 4 | `./stomp4.sh` | Head only, 8° each way, rhythm 1.5, 1, 0.7, 0.5 s | Smooth or bad, for each one | Body stays still |

"Lift clearly" is typically about 1 cm, with single peaks near 3 cm.

**Go on to the next run only if the last one looked right.** If run 1 already lifts the feet at 4.5, tell me before run 2: the real duck then needs less push than the sim says.

## Falling
In the sim these exact runs never fell: 8 repeats each of runs 1 and 3, 4 each of runs 2 and 4. Near these settings it can: push 5 with the head tilting along tipped forward in 1 of 4 repeats, and the automatic stop did **not** catch it. So keep the hand in front of the duck.

It can also turn on the spot, up to about 20° in the sim.

## Where the sim is not to be trusted
- Table grip and gear play are borrowed numbers, not measured on this duck.
- The one real tip we have died out faster than in the sim, so the real duck may need more push than the table says.
- The step from "nothing" to "feet lift" is sudden, about half a millimetre of push. The exact number on the real duck is unknown.

## The fast motion sensor
- A separate small program on its own processor core reads the sensor and writes its own file (`..._imu.bin`) on the same clock as the motor log. The control loop only picks up the latest value from memory.
- It aims at 500 readings a second, not 1000: one ordinary reading takes 2.3 ms on this duck, so the sensor's wire is too slow for 1000. The true rate is unknown until the sensor check has run.
- Tested only against a pretend sensor on the Mac. If it stops, the old reader takes over; that switch can pause the control loop, up to about 1 s if the reader hangs.
- To run without it, remove `,imu_fast=1` from the script.

## After the auto-stop the duck can pitch forward
Real run, 24 Dec: stopped at 18-20° sideways, then pitched 35° forward while gliding back. The sim does not show this, and none of three recovery methods tried there was better. So it is not fixed: keep the hand in front. The next run stops earlier (13°) and moves slower.

## Real-time priority on the robot (set 25 Dec 2026, by the user)
`/usr/bin/python3.9` now has `cap_sys_nice`, so the motor loop may go before the video. It had no capabilities before. All Python programs on the robot may now ask for this priority; nothing changes for those that do not.
- Check: `/usr/sbin/getcap /usr/bin/python3.9`
- Undo: `sudo /usr/sbin/setcap -r /usr/bin/python3.9`

Timing test without servos, video running, core 2: worst delay 9.6 ms before, 0.2 ms with the priority.

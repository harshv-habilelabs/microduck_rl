# Microduck coordinator ↔ robot protocol (v1)

One JSON object per UDP datagram, UTF-8, ≤ 1 kB. Both sides ignore unknown keys, so either
side can add fields without breaking the other. All units SI.

**Frames.** Body frame: x forward, y left, z up. Angles in **radians**.
`head_yaw > 0` = look **left**. `head_pitch > 0` = look **up**. `yaw_rate > 0` = turn **left** (counter-clockwise seen from above).

| Stream | From → to | Port | Rate |
|---|---|---|---|
| `cmd` | coordinator → robot harness (or the sim) | UDP 5010 on the robot | 15 Hz (10 to 20) |
| `state` | robot harness (or the sim) → coordinator | UDP 5011 on the coordinator machine | 10 Hz |

## 1. `cmd`: coordinator → robot

```json
{"v": 1, "type": "cmd", "seq": 1042, "t": 1797851414.92, "ttl": 0.3,
 "mode": "look",
 "head_yaw": 0.21, "head_pitch": 0.05,
 "vx": 0.0, "vy": 0.0, "yaw_rate": 0.15,
 "say": null,
 "target_id": 3}
```

| key | type | meaning |
|---|---|---|
| `mode` | `"stand"`, `"look"`, `"walk"`, `"sit"` | `stand`: hold pose, head centred. `look`: held stance, head tracks; vx, vy and yaw_rate are 0 and ignored. `walk`: the walk policy runs, so velocities apply. Turning in place is `walk` with vx = vy = 0, sent only while the operator's walk switch is on. `sit`: go to the sit pose (shutdown). |
| `head_yaw`, `head_pitch` | float, rad | **Absolute** head target relative to the body, not a delta. Already smoothed by the coordinator. |
| `vx`, `vy` | float, m/s | Walk-policy velocity command. Always 0 unless `mode == "walk"`. |
| `yaw_rate` | float, rad/s | Walk-policy turn command. Non-zero only in `walk` mode, which needs the walk switch. |
| `say` | `null` or `{"id": int, "wav": "hello.wav"}` | Play this clip once. The message repeats at 15 Hz, so the harness plays each `id` only once. |
| `target_id` | int or null | The face being looked at. Information only, for logs. |
| `seq`, `t` | int, float (unix s) | Drop a datagram whose `seq` is older than the last one received. After ≥ 1 s of silence the harness treats the coordinator as restarted, and `seq` may start again from 1. |
| `ttl` | float, s | **Watchdog.** If no newer `cmd` arrives within `ttl`, the harness sets vx = vy = yaw_rate = 0 and holds the head where it is. |

Limits the coordinator respects by default (it is on a table). The harness should enforce its own limits too, and its limits win:

| limit | value |
|---|---|
| `abs(yaw_rate)` | ≤ 0.5 rad/s |
| `abs(head_yaw)` | ≤ 0.8 rad |
| `head_pitch` | from −0.35 to +0.5 rad |
| head slew rate | ≤ 2.0 rad/s |
| `vx` | ≤ 0.10 m/s, only when the operator's *walk allowed* switch is on and `mode == "walk"` |
| `vy` | 0 |
| walk length | at most N steps per approach (default 4, about 1 s of walking), then back to `look` |

## 2. `state`: robot → coordinator

```json
{"v": 1, "type": "state", "seq": 88, "t": 1797851414.95, "t_read": 1797851414.93,
 "pose": "standing", "mode": "look",
 "head_yaw": 0.20, "head_pitch": 0.05, "yaw": 1.57,
 "speaking": false, "said_id": 7,
 "faults": [], "notes": [], "temps_c": {"max": 41.0}, "estop": false}
```

| key | meaning |
|---|---|
| `pose` | `"sitting"`, `"standing"`, `"walking"`, `"fallen"` or `"unknown"` |
| `mode` | the mode the harness is actually executing, which may differ from the command, e.g. while still standing up |
| `head_yaw`, `head_pitch` | **measured** head angles in rad. The coordinator uses them to turn camera angles into body-frame bearings. |
| `t_read` | the time the head angles were read, on the harness clock (`head_t` is kept as an alias). The coordinator interpolates the head angle at each camera frame's time from it. |
| `yaw` | body heading from the IMU, rad (optional) |
| `speaking`, `said_id` | a clip is playing / the last `say.id` that was played |
| `faults` | only things the coordinator must **sit** on (e.g. a thermal rest), plus `"overrun"`. An "overrun" is a CPU warning: the coordinator drops its detection rate to 2 Hz for 30 s and keeps going. Every other fault makes it send `sit`. |
| `notes` | information to show the operator and never sit on: e.g. "lost link", "cmd stale", "walk not available". |
| `temps_c` | `{"max": °C}`, or per motor: `{"r_knee": 45, ...}` |
| `estop` | true: the coordinator sends `mode: "sit"` and zero velocities until it clears |

If no `state` arrives for 1 s, the coordinator treats the robot as **offline**: it shows that on the screen and sends only `stand` or `look`, with zero velocities.

## 3. Inputs to the coordinator (same process, or UDP 5012 if external)

* **faces**, from the vision server:
  `{"type": "faces", "t": .., "w": 640, "h": 480, "faces": [{"id": 3, "x": .., "y": .., "w": .., "h": .., "score": 0.9}]}`
  Pixel box with top-left origin, in the camera frame.
* **voice**, from the voice/assistant service:
  `{"type": "voice", "t": .., "text": "hello robot", "intent": "greet" | null, "source": "ozoo"}`

## 4. Simulator

The MuJoCo sim adapter listens on the same `cmd` port and answers with the same `state` message.
`head_yaw` and `head_pitch` go to the neck joint targets. `vx`, `vy` and `yaw_rate` go to the walk
policy's command input. `mode: "sit"` and `mode: "stand"` go to the matching poses. The coordinator
cannot tell the sim from the robot: point it at the sim with `--robot 127.0.0.1:5010`.

## Agreed with the robot session (2026-12-21), same v1 messages

* Signs: joint head_yaw = `cmd.head_yaw` (+ = left). Joint head_pitch = −`cmd.head_pitch`; the harness does the flip. neck_pitch stays at the stance value.
* `say.wav` is a bare file name under `~/audio/`. Names containing "/" or ".." are rejected by the harness, which plays the clip and moves the jaw.
* `mode: "look"` is a held stance with the head glided: the harness ignores vx, vy and yaw_rate there. Any body motion, including turning in place, uses `mode: "walk"` (the walk policy), and the coordinator only sends that when the operator's walk switch is on.
* Both ends run on the Radxa and talk over localhost. The harness is on cores 0 to 2 (SCHED_FIFO); duck_brain is on core 3 at nice 10 with a budget of ≤ 50 % of that core and ≤ 150 MB.
* Exit: on SIGTERM or SIGINT, duck_brain sends `mode: "sit"` three times, 50 ms apart, before it exits.
* Head shaping lives in the **harness**: a 2.5° dead-band, a critically damped 1.5 Hz follower, 8 rad/s², a braking curve and 2 rad/s. The coordinator sends **absolute** head targets with no filter of its own, since two in series would add lag. It only avoids needless target changes: bearings are smoothed by the tracker, the target moves only when the bearing leaves a 1.5° dead-band, and there's hysteresis on whom to look at.
* (v2.4) After an operator RESUME, duck_brain sends no new `say` until `state.pose` is `"standing"` again, and none while `pose` is `"sitting"` or `"fallen"`. If `state` carries no `pose` field, that wait is skipped.
* (v2.4, off by default) Idle search: with nobody in view for ~3 s, duck_brain sends `mode: "look"` with a head_yaw target that ramps at ≤ 0.3 rad/s between ±40° (within the 0.8 rad limit), pausing 1 s at each end. No new message fields.
* (v2.4.1) `state.soc_c`: board temperature, shown on the phone page. A `state.notes` entry starting with "pause detection" makes duck_brain drop detection to 0.5 Hz and send `mode: "look"` with the head target held, until the note is gone. A `say` is never sent for a category with no WAV file under `--audio`.

# Robot logs for the simulator team

Every run of the real duck that the task cards need, 20 to 28 Dec 2026. The robot is
not available any more, so this is the data.

Unpack once (writes plain files into `robot_logs/`, which git ignores, so every script
in the repo finds them at its usual path):

```bash
bash scripts/unpack_team_logs.sh
```

| Runs | Files | What they are | Card |
|---|---|---|---|
| 20 to 22 Dec | `char_*` | slow tests: crouches, leans, sways, tips (neck, ankle, heel), air sweeps of +-15 deg. Hard soles. | Force scale, Balance point |
| 23 Dec | `logonly_*` | read-only recordings (no commands from us) while another author's get-up and stand-up routines ran on the robot: full body weight, big joint travel. About 85 to 98 rows a second, with gaps. | Force scale (second check) |
| 23 to 28 Dec | `play_*_full.csv` | scripted moves at 50 rows a second: rise and sit, stomps, waddles, turns, long runs | Feet landing, Which traits matter |
| 23 to 28 Dec | `play_*_imu.bin` | the same runs from the fast motion sensor, 500 samples a second (62 runs) | Feet landing |

`index.tsv` has one line per run: when, what it was for, how it ended. Read it first.
Each run also has `_meta.json` (settings, servo registers at start and end) and
`_events.csv` (what happened when).

Good to know:
- Mouse-pad soles went on both feet on 25 Dec. Runs before that are on hard soles.
- `_full.csv`: one row per 20 ms. Timing, motion sensor (`acc_*`, `gyr_*`, `g_body_*`),
  then per joint `cmd_` (target), `q_` (measured angle), `speed_`, `load_`, `current_`,
  `volt_`, `temp_`.
- `_imu.bin` is read by `deploy/imu_fast.py`.
- The robot's name and folder paths were removed from the metadata. Nothing else was changed.

`printed_part_weights_from_cad_friend_20261221.tsv`: 28 printed parts with their weights in grams, as
given by the person who made the CAD. Marked "approx"; not known whether weighed or estimated by
the slicer. For the link-masses card.

Not in here: phone videos (too big). Ask the project owner.

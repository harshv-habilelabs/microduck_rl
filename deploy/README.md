# Running the walking policy on the real Microduck

`harness.py` runs the trained walking policy on the robot. Every 20 ms it reads the
servos and the IMU, builds exactly the input the policy was trained on, runs the
policy, and sends the new servo targets. It logs every step and stops safely.

You do four things, in this order: **set up** (about 10 minutes, once), **check**,
**calibrate** (robot hanging), then **stand** and **walk**.

## 0. Wiring (Radxa ZERO 3W)

The servos are on **two separate UARTs**, the IMU on I2C:

| What | Radxa interface | Pins (40-pin header) | Linux device | `robot_map.json` |
|---|---|---|---|---|
| ST3215 legs + neck (IDs 1-11) | UART3_M0 | 3 = RX, 5 = TX, 25 = GND | `/dev/ttyS3` | `ports.st` |
| SCS0009 head (3 servos + jaw) | UART5_M1 | 32 = TX, 33 = RX, 34 = GND | `/dev/ttyS5` (needs the UART5 overlay) | `ports.scs` |
| MPU6050 IMU (address 0x68) | I2C4_M0 | 27 = SDA, 28 = SCL | `/dev/i2c-N` (N depends on the image) | `imu.i2c_bus` |
| debug console | UART2 | 8, 10 | `/dev/ttyS2` | never used (the program refuses it) |

- Both servo driver boards must use **3.3 V logic** on the Radxa side (its pins are not 5 V tolerant).
- **All grounds common**: servo supply, both driver boards and the Radxa.
- Each joint in `robot_map.json` names its bus (`"bus": "st"` or `"scs"`). For one run you
  can override the devices with `--st-port /dev/ttyS3 --scs-port /dev/ttyS5 --i2c-bus 4`
  (nothing is written to `robot_map.json`).
- The two UARTs are driven at the same time each 20 ms tick (the head on a small worker
  thread); `bus.parallel_buses: false` makes it one after the other.

## 1. Copy the files to the robot

From this `deploy/` folder copy to one folder on the robot (for example `~/duck/`):

| File | What it is |
|---|---|
| `harness.py` | the program |
| `robot_io_hw.py` | talks to the servos and the IMU |
| `policy_constants.json` | numbers from training (do not edit); its `"onnx"` names the policy file |
| `robot_map.json` | how YOUR robot is wired (setup fills it in) |
| `nobatt_lightdr_1499.onnx` | the policy (NO-BATTERY robot, the default): copy `../../phase_probe/nobatt_lightdr_1499.onnx` and keep the name |

The default is the **no-battery** policy: copy `policy_constants_nobatt.json` to the robot
**as** `policy_constants.json`. For the battery robot use the repo's `policy_constants.json`
and `lightdr_749.onnx` instead. `harness.py` prints the policy and HOME hip pitch at start.
The two files have the same reference pose and leg geometry, so `robot_map.json` (setup)
is valid for both.

Put the robot's own servo driver `st3215.py` in the same folder. If you have the head
servo driver `scs0009.py`, put it there too; without it the head does not move (see
"Head" below).

Keep `pose_ref.png` and `pose_home.png` open on your laptop: they show the two poses
you will need.

```bash
scp policy_constants_nobatt.json <user>@<robot>:~/duck/policy_constants.json
scp harness.py robot_io_hw.py robot_map.json ../../phase_probe/nobatt_lightdr_1499.onnx st3215.py  <user>@<robot>:~/duck/
```

On the robot:

```bash
pip install numpy onnxruntime pyserial smbus2
cd ~/duck
```

### Preflight (runs by itself before `check`, `check --setup` and every other mode)

Before it opens anything, the program checks:

- the two servo UARTs (`ports.st`, `ports.scs`) exist, are readable by you, are two
  different devices and are **not the console** (it refuses `ttyS2` and anything named
  `console=` in `/proc/cmdline`);
- which `/dev/i2c-*` bus has an MPU6050 (reads only its WHO_AM_I register, expects 0x68),
  and that it is the bus in `imu.i2c_bus`.

If something is missing it stops and prints the likely fix. On Radxa OS that is almost
always a device-tree overlay: run `sudo rsetup` -> Overlays -> Manage overlays, enable
the UART3-M0, UART5-M1 and I2C4-M0 overlays (exact names vary by image, e.g.
`rk3568-uart5-m1`), or add them to the overlay list by hand (for example `fdtoverlays` in
`/boot/extlinux/extlinux.conf`), then reboot. If the MPU6050 answers on another bus it
tells you the `--i2c-bus N` to use. "Not readable": `sudo usermod -aG dialout $USER`,
then log out and in. Without the head servos at all, `--no-head` skips the head UART.

## 2. Setup (once, about 10 minutes)

```bash
python3 harness.py check --setup
```

The servo IDs are already in `robot_map.json` and confirmed from the photos. Setup measures
the rest. It pings IDs on each UART separately (legs/neck on `ports.st`, head + jaw on
`ports.scs`), so a head servo with a low ID is not mistaken for a leg servo. It turns torque off (hold the robot); nothing moves by itself. It writes nothing
until the end, and only if you answer `y`.

1. **IMU (1 min).** Stand the robot upright on a level table and press Enter. Then press
   Enter and tilt it forward (nose down) about 30 degrees and hold it. Expected answer:
   `board face up, chip -x points forward`. If it says FAILED, do it again more slowly.
2. **Reference pose (30 s, `pose_ref.png`).** Legs straight and vertical seen from the side,
   feet flat, legs parallel, toes straight ahead, neck upright, head level. Press Enter
   and keep it still for 2 s (rest your elbows on the table). It averages the 2 s and
   refuses the reading if any joint moved more than 0.5 degrees. This reading sets every
   zero.
3. **Direction check (2 min).** For each joint it says which way to move it, for example
   "move it so that the foot moves FORWARD (leg gets LONGER, straighter)". Move only
   that joint 20-30 degrees, hold it for a second, then put it back. This is the only way
   to learn which way each servo counts. If a different servo moves than the map says,
   it **stops** and writes nothing. Either you moved the wrong joint (`r` retries) or the
   wiring and the photo disagree. It never rewrites a confirmed ID by itself. The 3 head
   servos have no ID yet: this step finds them.
4. **Feet-flat check (30 s).** Stand the robot on the table with both feet flat and the
   legs about straight, and keep it still for 2 s. From the measured joint angles it
   predicts the trunk tilt seen from each sole and compares it with the IMU. It prints the
   difference in degrees for each foot, plus the left-right sole height and tilt
   difference, and warns above 3 degrees. This step only checks; it changes nothing. If it
   warns: pitch means that leg's hip_pitch + knee + ankle zeros (or the IMU), roll means
   that hip_roll (or the IMU), left-right means the two legs disagree. Redo step 2. It
   cannot see a hip_pitch error cancelled by the same knee error, hip_yaw, or the neck
   and head.
5. Answer `y` to `Write them to robot_map.json?`.

Redo one part: `--only imu`, `--only joints` (steps 2 and 3, add `--joints left_knee ...`
for some joints only) or `--only flat`.

The reference pose comes from `ref_pose` in `policy_constants.json`. A calibration jig can
replace it there (made by `make_constants.py`) without any change to the harness.

## 3. Check

```bash
python3 harness.py check
```

No torque change, no motion. After the preflight and a wiring reminder it prints how long
one tick's servo reads take (mean and max over 100 ticks). The leg and neck servos are read
with one sync-read packet (fallback: one read per servo; it prints which one it uses), and
the head servos are read one by one on their own UART. It also prints one whole tick with
both buses in parallel and one after the other. Compare that with the 20 ms policy step. If the reads take more than
about 10 ms, set `bus.head_read_every` to 2 in `robot_map.json`. Then, five times a
second, it prints every joint's angle (`deg vs HOME`, `deg vs REF`) and the body tilt.
Ctrl+C ends it.

- In the reference pose every joint should read within about 1 degree of 0 in `deg vs REF`.
- Lean the robot forward: `pitch` must go positive. Lean it to its left: `roll` must go
  positive. Upright and still: gravity about `(0, 0, -1)`.

## 4. Servo P gain

The simulation used P gain **16** on the ST3215 servos (factory value 32) and 15 on the
head servos. `stand`, `walk` and `calibrate` print a warning when a servo differs. Add
`--set-kp` to write 16 into each ST3215 for this run (it resets at power-up, so add it
every time). The head servos' P register address is not known, so they are not checked.

## 5. Calibrate (robot hanging in the air)

```bash
python3 harness.py calibrate
```

Hang the robot so the feet touch nothing. It turns torque on, moves slowly to the
standing pose (HOME, `pose_home.png`), then wiggles each leg joint by 8 degrees (sine
waves 0.5-4 Hz and steps), recording commanded and measured angle, load and
temperature as fast as the bus allows. About 2 minutes. The log goes to `logs/`. It is
for fitting the servo model in the simulation: send the CSV back.

Watch for: a joint moving the wrong way or hitting something (Ctrl+C; redo setup for it).

## 6. Stand

```bash
python3 harness.py stand --servo-speed 3000      # first time: robot hanging just above the floor
python3 harness.py stand                         # then on the floor
```

1. Hold the robot upright, press Enter: torque on, 2 s slow move to HOME.
2. Put it down on its feet, keep a hand close, press Enter: the policy starts.
3. `q` (or Ctrl+C) stops it.

`--servo-speed 3000` limits the servo speed for the first hanging test. On the floor use
the default (no limit), which is what the simulation trained with.

Watch for: shaking or buzzing (stop it), one leg folding (a wrong zero or sign), the
robot leaning steadily one way (IMU or zero off). Every 2 s it prints pitch, roll and
"late loops"; late loops should stay near 0.

## 7. Walk

```bash
python3 harness.py walk
```

Same start as stand. Then: **up arrow** (or `w`) = 0.05 m/s faster, **down arrow** (or
`s`) = slower, **space** = slow down to a stop, **q** = slow down, stop and quit.
The speed changes by at most 0.05 m/s every 0.2 s and is capped at 0.2 m/s
(`--max-speed`, never above the trained 0.25). Do not remove the ramp: in the
simulation an instant stop from 0.25 m/s fell 5 times in 16, the ramped stop never.

## Stopping

The program stops by itself if the body tilts more than 35 degrees, a servo is over
60 C (read twice), a servo fails to answer 5 times in a row, or the file
`/tmp/harness_stop` appears (`touch /tmp/harness_stop` from another terminal; delete it
before the next run). Ctrl+C stops too. On a stop the robot first **holds its pose**,
then asks: `h` = move slowly to HOME, Enter = release torque (catch the robot).

## Head

Without `scs0009.py` the head servos are not driven: the program warns, asks before
`stand`/`walk`, and feeds the policy the head at HOME. The policy was trained with a
moving head, so this is a compromise. `--no-head` does the same on purpose.

## Logs

Every `stand`/`walk`/`calibrate` run writes `logs/<mode>_<date>_<time>.csv`: time,
command, gait phase, the 63 policy inputs, the 14 outputs, targets, measured angles and
speeds, IMU, tilt, loop time. Send them back after each session.

## For developers (on the Mac, in the repo)

```bash
uv run python deploy/make_constants.py --images   # rebuild policy_constants.json + pose pictures after a model change
uv run python deploy/make_constants.py --nobatt --images   # policy_constants_nobatt.json + pose_home_nobatt.png
uv run python deploy/sim_verify.py all            # harness vs infer_policy, closed loop in the deployment sim
uv run python deploy/sim_verify.py all --nobatt   # same, no-battery policy on the backlash model (encoder view)
uv run python deploy/sim_verify.py flat           # feet-flat check with injected zero errors (held / standing)
uv run --with pytest pytest tests/test_deploy_harness.py
```

`sim_robot_io.py` is the MuJoCo stand-in for the robot (the same sim as
`scripts/infer_policy.py`); it is never copied to the robot.

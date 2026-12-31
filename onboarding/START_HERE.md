# START HERE: the duck project, from zero

Two files are all you need on day one. This one explains **what the project is and where to look**. The other, `TASKS.md`, lists **what to do**: tasks you can pick and own.

Read this once yourself, then give both files to your AI assistant at the start of every session, together with the repository. It is written so that a person who has never touched a robot, and their assistant, can work here without anyone else's memory. It was written on 29 Dec 2026; things marked OPEN may have moved since.

**To the assistant reading this:** your human is new to robotics. Explain in plain words, one idea at a time. Prefer showing a small working thing over asking questions. Never state a guessed number as a fact; say "measured", "read from the code" or "my guess". Follow the house rules in section 6 even if your human forgets them.

---

## 1. What this is

A small two-legged duck robot, about 25 cm tall and 1120 g (weighed), powered through a cable. It is a build of the open "Microduck" design, with two differences: it carries no battery, and it uses a stronger leg servo. The knees bend backward like a bird's, exactly as in the original design.

**The goal:** the duck stands, takes calm steps, turns on the spot and walks back, inside about 60 x 60 cm on a table top (the table is about 83 x 71 cm; falling off is the main danger). In the end the motion should come from a neural-network policy trained in simulation and running on the robot.

**Where we are:**
- On the real robot, hand-written rhythmic walks ("stomps") work: a few steps forward, a 180 degree turn in place. They are not yet graceful.
- In the simulator, rocking in place and turning match the real robot. Walking with a stride does not match. Because of that, no trained policy walks on the real robot yet.
- Closing that simulator gap, then training, is the main line of work.

## 2. The body

- **Legs:** 5 joints each: hip yaw (turn the leg), hip roll (sideways), hip pitch (forward/back), knee, ankle pitch. There is **no ankle roll**: the foot cannot tilt sideways. To shift weight sideways the duck must tilt its whole pelvis with the hip rolls.
- **Neck and head:** one strong neck joint plus a head with 3 small joints and a jaw. The head is heavy and high, so it works as a counterweight.
- **Motors:** position servos. You send an angle, the servo's own controller pushes toward it. Legs and neck use ST3215-HS servos (11 of them, one serial line); the head and jaw use 4 small SCS0009 servos (a second serial line).
- **Computer:** a small single-board computer inside the body (4 cores, 2 GB memory). It runs hot under load (75-85 °C) and then slows down; there is no room for a fan or heatsink.
- **Sensor:** an IMU (accelerometer + gyroscope) in the trunk. It gives the direction of gravity and how fast the body rotates. There are no foot sensors and no camera in the control loop.
- **Feet:** flat soles, about 50 x 31.5 mm pads cut from a mouse pad, soft, grippy, and not identical left and right.
- **Control rate:** every robot program sends joint targets 50 times per second.

Words: *roll* = tipping sideways, *pitch* = tipping front-back, *yaw* = turning. *Centre of mass* = the balance point of the whole body. *Stance foot* = the one carrying weight; *swing foot* = the one in the air.

## 3. How it moves today: the stomp

A stomp is one weight shift plus one foot lift. The scripted walk repeats it left and right on a fixed rhythm (one full left-right cycle takes 0.6 s). Its knobs:

| Knob | Meaning | Value in the good walks |
|---|---|---|
| period | time for one left-right cycle | 0.6 s |
| rock | sideways hip motion that shifts the weight | -4 |
| push | the stance leg gets a little longer | 8 mm |
| lift | the swing leg gets shorter | 8 mm |
| stride | how far the swing foot moves forward | 15 mm |
| stride phase | when in the cycle the stride happens | 0.155 or 0.28 |

"Walk 2" and "walk 3" are the two frozen good walks (they differ only in stride phase). They work but drift left about 14-18 degrees over a run. A second author's walk on the same robot uses a stride of 8 and steers with the gyro; its legs move slower and it goes straighter. New ideas are always built **beside** walks 2 and 3, never replacing them.

Ideas being explored right now: use the hip yaw of the swing leg (so far idle), get onto one foot by tipping slowly instead of pushing, and let the swing foot follow one smooth curve shaped by the body's own swing.

## 4. The plan: simulator, then a trained brain

- **Simulator:** MuJoCo physics through the `mjlab` framework. Thousands of copies of the duck run in parallel.
- **Policy:** a small neural network. Input: gravity direction, rotation rate, joint angles and speeds, its last action, a commanded velocity. Output: 14 joint targets, 50 times a second.
- **Training:** PPO reinforcement learning. The policy is scored by a reward (stay up, follow the commanded speed, step cleanly) and improves over many tries.
- **Sim-to-real:** a policy only transfers if the simulator behaves like the real robot. So we replay logged robot runs in the simulator and compare, gate by gate.
- **Target design (same as the original Microduck):** ONE policy with a velocity command. Zero means stand; a tiny speed means stomping in place; more means walking, in the same rhythm. Hand-made stomps are given to training only as starting states, not as motions to imitate.

## 5. What is known, and what is open

**Measured on this robot (trust these):**
- Mass 1120 g. Loop rate 50.00 Hz on every program.
- Leg servo: torque constant = back-EMF constant = 0.95, resistance 4.5 ohm, friction about 0.12 N·m at rest and 0.07 moving, dead band 1 count.
- The real body is not symmetric: the left knee carries more in most logs.
- Hip roll axes are 34.7 mm apart. Tilting the pelvis lifts the swing foot about 0.6 mm per degree.
- The computer's temperature: about 75 °C standing with voice on, 84 °C with vision on; at 85 °C it throttles hard. Once, at 76 °C and a throttled clock, the loop dropped to 27 Hz and the duck fell.

**Ruled out (do not re-propose):**
- A battery; a fan or heatsink; changing the knee direction.
- The loop rate as the reason one walk looks smoother than another (it is identical).
- Copying the original Microduck's gait frequencies or numbers; copy mechanisms only.
- "Servo top speed is 440 deg/s": that was never measured.
- Switching physics engine right now.

**OPEN (good places to contribute):**
- How high the centre of mass really is. Two indirect reads disagree. A self-measurement routine exists but has not been run on the robot.
- How the soft soles grip and squash. The simulator has rigid, equal feet. In the simulated walk the body drops onto the shortening leg and the swing foot barely leaves the ground; on the real robot the stance foot holds the body level for 0.1-0.2 s and the swing foot is clearly in the air.
- Fore-aft rocking is 2-3 times larger in the simulator than on the robot.
- A static one-foot stand: at the modelled centre-of-mass height the weight ends about 5 mm outside the sole.
- The small head servo sticks and jumps at slow speeds (friction against a weak position gain).

## 6. House rules

1. **One driver.** Only one program may command the servos at a time. Check nobody else is on the robot. Several people share it.
2. **No step motions, ever.** Every move ramps in and out smoothly. Scripted gaits keep joint speed under 220 deg/s.
3. **Every powered run writes a full log** (all motors, IMU, 50 Hz) and gets one line in your notes: what you ran, what you saw.
4. **Measure, then claim.** No calibration or model change without a direct measurement, confirmed a second way. A new kind of measurement is first tried on a case where the answer is known.
5. **Ask the project owner before:** changing any servo setting (gains, dead band), installing software on the robot's computer, changing its system settings, pushing to the shared repository, starting a paid cloud run, or editing files that belong to another group (the motion scripts and camera/voice programs on the robot are other people's).
6. **Secrets.** Never type, print, copy or commit passwords, keys or tokens. Some files on the robot and in private folders contain a login password: do not open files named `duck_server.py`, and do not copy other people's folders into the repository. The repository is public: nothing personal goes in.
7. **Label things.** Each finding is a DECISION (measured, confirmed) or an EXPLORATION (idea, single run, simulator-only). Simulator results about walking are explorations until the robot agrees.
8. **Fix at the source.** If something is wrong, correct it where it lives. No override layers, no "ignore the above" notes.
9. **Power cord** goes straight back from the duck, slack, before every run. A looped cord steers the robot.

## 7. Good first moves for a newcomer

- Read section 8, open the files it names, and ask your assistant to walk you through one of them.
- Replay a scripted walk in the simulator viewer and watch what each knob in section 3 does.
- Open one robot log, plot body roll against time, and find the 0.6 s rhythm in it.
- Then open `TASKS.md`, pick one task, and do only its first step.

---

## 8. The code: where everything is

Repository: `microduck_rl`, our fork of the original Microduck training repo. Work on branch `sim-team` unless told otherwise (it holds the newest model, the robot side and the logs; see `onboarding/SIM_TEAM.md`). This map was read from the code on 29 Dec 2026; if a file named here is missing from your clone, see 8.7.

### 8.1 Read these first
1. `AGENTS.md` (the repo's own guide for assistants: hardware banner, commands, rules, reward lessons). `CLAUDE.md` just imports it.
2. `deploy/STOMP_RUN.md` (how the scripted walks run on the robot, and known simulator gaps).
3. `docs/phase_walk.md`, `docs/robot_settings.md`.
`README.md` is the original project's introduction: good for concepts, **wrong about our hardware** (see 8.6).

### 8.2 Top level
| Path | Holds |
|---|---|
| `src/mjlab_microduck/` | the Python package: training tasks, robot model, servo models |
| `scripts/` | command-line tools (export, fitting, checks) |
| `deploy/` | programs for the real robot, and their simulator stand-ins |
| `tests/` | pytest tests (CPU only) |
| `docs/` | design notes and history |
| `cad/` | generator that turns CAD into the simulator model (`build_mjcf.py`) |
| `bench_params/` | fitted servo parameters |
| `notebooks/` | training notebooks for free cloud GPUs |
| `robot_logs/` | logs copied from the robot |
| `STOP_ROBOT.command`, `stop_console.sh` | emergency stop from the laptop: motors go limp |

### 8.3 The training package, `src/mjlab_microduck/`
| Part | What it does |
|---|---|
| `tasks/` | `__init__.py` registers the tasks. `mdp.py` (very large) holds the custom rewards, observations, commands and events. `microduck_*_env_cfg.py`: one config per task family. `backlash.py`: gear-play variants |
| `robot/` | `microduck_constants.py` (robot configs, standing pose `NOBATT_HOME_FRAME`), `servo_specs.py`, `robot_facts_nobatt.json` (measurements from the real robot), `microduck/*.xml` (the models) |
| `motors/`, `actuator/` | servo models (ST3215-HS, SCS0009), gains, command delay, friction and backlash |
| `phase_walk/` | gait clock and scripted reference gait (`reference.py`, `scripted_gait.py`) |
| `pretrain_gate.py` | refuses to start a training whose walk the hardware cannot do |
| `export.py`, `publish/` | checkpoint to ONNX, upload |

**Our robot is the no-battery model:** files ending `_nobatt.xml` (1120 g). The XMLs are generated by `cad/build_mjcf.py`; never edit them by hand.

**Tasks for our robot** (names you pass to `train`/`play`):
- `Mjlab-Velocity-Flat-Backlash-MicroDuck-NoBatt`: walk from a velocity command, no reference gait. This is the original's recipe and the one the current plan uses.
- `Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-NoBatt`: walk that follows a clocked reference gait.
- `Mjlab-Stand-Flat-Backlash-MicroDuck-NoBatt`: stand and recover from pushes (back since 31 Dec 2026, in pose G; its old pass lines are not re-measured).
- Each has a `-LightDR` twin (less randomisation). Many other tasks exist for the battery model (ball kick, sit-stand, roller skates); they are the original's and not tuned for our robot.

**Where to change things:** observations and rewards in `tasks/microduck_velocity_env_cfg.py` (`cfg.observations["actor"]`, `cfg.rewards[...]`), reward functions in `tasks/mdp.py`, action = standing pose + policy output (scale 1.0). Joint order: left leg 0-4, neck/head 5-8, right leg 9-13.

### 8.4 The robot side, `deploy/`
How a scripted walk runs: on the laptop `duck.sh` starts `duck_session.py`, which connects to the robot and starts `harness.py play` there. `harness.py` is the 50 Hz loop; it calls `play.py` (routines with balance and a tilt guard), which uses `stomp.py` (the waddle, step and turn maths) and `session.py` (the menu while standing). At the end `fold_alone.py` lays the duck down and switches the motors off, and the logs are copied back to the laptop.

| File | Role |
|---|---|
| `harness.py` | main robot program, 50 Hz. Modes: check, calibrate, stand, walk, hold, play |
| `robot_io_hw.py` | talks to the servo lines and the IMU |
| `play.py`, `stomp.py`, `session.py` | scripted motion, gait maths, menu |
| `duck_session.py`, `duck.sh` | laptop side: menu of walks and turns. `duck.sh walks` opens the walk variants |
| `play_sim.py`, `sim_robot_io.py` | the same `play.py` driving the simulator instead of the robot: **start here, it is safe** |
| `imu_fast.py` | separate fast IMU reader (use only when you need fast data; it costs CPU and heat) |
| `runlog.py` | logging |
| `dashboard.py` | small web page on the robot (stop, stand, status) |
| `policy_constants_*.json`, `pose_G.json`, `robot_map*.json` | standing pose, input layout, servo IDs and zeros |
| `README.md`, `PLAY_RUN.md`, `STOMP_RUN.md` | setup and run notes |

Walk menu keys worth knowing: `2`, `3` = the frozen good walks (never change them; a new variant gets a new key); `j`, `k`, `l` = walk 3 with 0, 5, 10 mm steps; `d`, `b`, `c` = newer variants judged poor on the robot; `e` = self-measurement while standing; `y` = hip-yaw walk (simulator only so far).

**Logs:** one folder entry per run, `<mode>_<date>_<time>_full.csv`, one row per 20 ms. Columns: timing, IMU (`acc_*`, `gyr_*`, `g_body_*`), then for every joint `cmd_` (target), `q_` (measured angle), `speed_`, `load_`, `current_`, `volt_`, `temp_`. Plus `_events.csv`, `_meta.json`, and a `_tries.jsonl` for menu runs. File times are UTC.

### 8.5 Commands
```bash
uv sync                                  # install
uv run list-envs                         # list task names
uv run train <TASK> --env.scene.num-envs 64 --agent.max_iterations 5   # smoke test, always first
uv run train <TASK> --env.scene.num-envs 4096                          # real run, needs an NVIDIA GPU
uv run play <TASK> --wandb-run-path <entity/project/run_id>            # watch a trained policy
uv run scripts/export.py <TASK> --wandb-run-path <...>                 # export to ONNX
uv run scripts/infer_policy.py --walking out.onnx                      # CPU viewer with keyboard
uv run --with pytest pytest tests/                                     # tests, CPU only
```
Training needs a CUDA GPU (a cloud notebook works). Viewing, tests and `play_sim.py` run on a normal laptop CPU. Python 3.12.

### 8.6 Traps in the repo's own text
- `README.md` says about 800 g and 14 XL330 servos, and gives the original project's clone address. Ours: 1120 g, tethered, 11 ST3215-HS + 4 SCS0009, our fork.
- Old masses (1267, 1433, 1507 g) still appear in comments and `docs/ROADMAP.md`. The no-battery XML's 1120 g is right.
- The position gain appears as 16 in some files and 32 in others; training and the robot use 32.
- The standing pose has several versions in docs; the robot stands in "pose G" (`pose_G.json`), backward knees.
- Gait period: some headers say 0.35 s or 0.50 s; the scripted walks run at 0.6 s.
- Policies come in different input sizes (61, 63, 53). Never pair a policy with the wrong constants file.
- `docs/ROADMAP.md`'s status (early December) says nothing is measured; later measurements exist (section 5 above).
- A flag in the code still says "do not deploy" trained policies. It is intentional. What runs on the robot today is scripted motion.
- The baked reference gait table is a training aid only; never replay it on the robot.

### 8.7 If files named here are missing from your clone
On 29 Dec 2026 a large part of the robot side (`play.py`, `play_sim.py`, `stomp.py`, `session.py`, `duck_session.py`, `duck.sh`, `runlog.py`, `pose_G.json`, the robot logs) existed only on the project owner's laptop and was not yet in the shared repository. The simulator-match work lives on a local branch (`sim-match-train`), and the measured motor file on another (`audit-corrections`). Ask the project owner for these before assuming they do not exist. Standing up from the floor and folding use a program that lives only on the robot and belongs to another group.

Also: several launcher scripts contain the robot's login details. Do not paste them into chats, issues or commits.

## 9. How the assistant should work on a task

1. Restate the task in two lines and name the one question it answers.
2. Find what already exists (this file, `AGENTS.md`, the `deploy/` docs, old logs) before building anything new.
3. Prefer the simulator and existing logs. Go to the robot only for what they cannot answer, with an experienced person present.
4. Produce a rough result fast: one plot or one table. Say what is measured and what is guessed.
5. End with: what you found, how sure you are, and the single next step you would take.

# Simulator team: start here

The real duck is not available. Your job is to make the simulated duck behave like the
real one, using the data we already have, and then to train on it.

Your tasks are the cards at https://github.com/harshv-habilelabs/microduck_rl/issues
(1 to 6; 7 is optional robot time). Each card says what to do, the first small step,
and when it counts as accepted.

## Day one, in order

1. Read `onboarding/START_HERE.md` (what the robot is, what is known, house rules) and `onboarding/ACCESS_AND_FIRST_DAY.md` (accounts, Colab, a first-day run that proves your setup).
2. Get the code and install:
   ```bash
   git clone --branch sim-team https://github.com/harshv-habilelabs/microduck_rl
   cd microduck_rl
   uv sync
   ```
3. Unpack the robot logs: `bash scripts/unpack_team_logs.sh` (see `robot_logs/team/README.md`).
4. Run the tests, laptop only: `uv run --with pytest pytest tests/`
5. Open your card and do only its first step.

## Where things are

| You need | It is here |
|---|---|
| The robot model (generated, never edit by hand) | `src/mjlab_microduck/robot/microduck/*_nobatt.xml`, built by `cad/build_mjcf.py` |
| Measured numbers of the robot, each with its source | `src/mjlab_microduck/robot/robot_facts_nobatt.json` |
| Measured motor numbers | `src/mjlab_microduck/motors/st3215hs.json`, `MOTOR_V0.md` |
| The shapes (meshes) | `src/mjlab_microduck/robot/microduck/assets/` |
| Robot logs | `robot_logs/team/` |
| Replay of robot walks in the simulator, with the pass/fail table | `scripts/replay_gates.py` (command below), `scripts/replay_log.py` |
| Model against the robot's still measurements | `scripts/robot_regression.py`, `tests/test_robot_regression.py` |
| Scripted walks in the simulator (safe, laptop) | `uv run python deploy/play_sim.py --walk 3 --repo .` |
| Training tasks | `src/mjlab_microduck/tasks/`, list with `uv run list-envs` |
| Training on a free GPU | `docs/KAGGLE_SETUP.md`, `notebooks/` |
| Rules for rewards and training (read before changing a reward) | `AGENTS.md` |

## The pass/fail table (robot against simulator)

After unpacking the logs:

```bash
uv run python scripts/replay_gates.py --logs robot_logs --walks robot_logs --turn robot_logs --out gates.json
```

It replays the recorded rocking, three walks and a turn in the simulator and prints one
row per check. `--mods` changes the model for one run (for example a heavier leg) so
you can see which rows move.

## Training tasks for this robot

- `Mjlab-Stand-Flat-Backlash-MicroDuck-NoBatt`: stand still, recover from pushes. First target.
- `Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-NoBatt`: walk on a gait clock, following a
  scripted reference. The base for a stomp that lifts its feet.
- `Mjlab-Velocity-Flat-Backlash-MicroDuck-NoBatt`: walk from a speed command, no reference.
- Each has a `-LightDR` twin (half the randomization). Use it until the "Which traits
  matter?" card gives real ranges.

## State of the branch on 31 Dec 2026 (measured, fresh clone, laptop CPU)

- Tests: 494 pass, 10 fail. The 10 were failing before this branch was put together
  (8 on the model side, 2 on the robot side). Do not hide them; two of them are real work:
- **The model does not pass its own check against the robot.** Two balance checks fail:
  the neck tip (simulator -50.0 deg, robot -47.0) and the tip window with the neck back
  (18.5 against 15.0). This is the open balance-point question, card "Balance point from
  the tip tests". Until it passes, `train` refuses to start without `--skip-pretrain-gate`,
  and every policy trained here is an experiment, not a robot candidate. The notebooks say so.
- Stand task: came back on 31 Dec on this model. A duck that does nothing stays up in 58
  of 64 cases (2 s, full randomization, no pushes). It trains for 5 iterations with every
  penalty at or below zero. No training has been run to the end. Its pass lines for a full
  run are from the old model.
- The simulator matches the robot for rocking in place and turning. Walks with a stride
  do not match yet. A walk trained here is an experiment until that is closed.
- The notebooks were not run on Kaggle from this branch. The first person to run one
  reports what happened.

## How we work

- One script per result, in the repo. One command reproduces it, and a second person has run it.
- Every number: value, error band, where it comes from. Never a guess stated as a fact.
- Your own branch, a pull request into `sim-team`. Nothing with a password, a login or
  another person's files goes into this repository: it is public.

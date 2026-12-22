# Stop rules for the pose-G walk (written 2026-12-21, before the run)

> **WITHDRAWN 2026-12-22 (user).** No rule stops a run. A run goes to its time budget, saves a
> checkpoint every 250 iterations, and logs the eval numbers (falls, speed error, foot unloading, trunk
> roll) as information only; a person looks at the checkpoints in the viewer and decides. The lines below
> came from predictions that turned out wrong (zero-action falls predicted 15-25 %, measured 50-61 %),
> and the kill at iteration 1500 discarded a run before anyone had looked at the policy. Kept as history.

Task `Mjlab-Velocity-Flat-Backlash-MicroDuck-NoBatt`: the original's reference-free velocity recipe in
pose G (zero-command standing envs 2 % -> 25 %, exact-zero commands, pushes +-0.3 m/s every 3-6 s,
turn-in-place bucket 15 %), plus the head-look command. 5000 iterations, checkpoint every 250.
Notebook: `notebooks/microduck_train_walk_poseG.ipynb`, which applies these rules itself.

## How each checkpoint is judged
`scripts/eval_walk.py`: the DETERMINISTIC policy (mean action) in the TRAINING sim, the training
randomisation, pushes and head-look commands, curricula at the checkpoint's iteration, 256 envs x 1000
steps (20 s), each env's first episode. Three splits:

| split | commands | metrics |
|---|---|---|
| standing | exact-zero twist for every env | envs_fell, drift_mm (trunk travel of the survivors) |
| moving | the training mix (no standing envs) | envs_fell, lin_err (mean \|v_xy - cmd_xy\|, m/s), head_err (rad) |
| turning | vx = vy = 0, \|wz\| in 40-100 % of its range | envs_fell, yaw_err (rad/s) |
| stop | vx = 0.10 or 0.15 m/s straight ahead, then the command drops to exact zero in ONE step at step 250 (5 s) | fell_before_stop, fell_after_stop, stop_overrun_mm, settle_speed (m/s, last 1 s), peak_tilt_after_stop_deg |

## The lines
Each line is a fraction of the ZERO-ACTION robot (it holds pose G and does nothing), measured with the
same script on the same GPU by the notebook before training (`BASELINE_RUNS`: standing at iterations
1000 and 2000, moving and turning at 2000). The formulas are `stop_rules()` in
`src/mjlab_microduck/tasks/microduck_velocity_nobatt_env_cfg.py` (tested in
`tests/test_velocity_nobatt_cfg.py`):

| from iteration | standing | moving | turning |
|---|---|---|---|
| 1000 | falls <= zero-action | | |
| 1500 | falls <= zero-action | lin_err <= 0.8 x zero-action; falls <= zero-action | yaw_err <= 0.8 x zero-action; falls <= zero-action |
| 2000 | falls <= 0.5 x; drift <= max(2 x zero-action, 50 mm) | as 1500 | as 1500 |
| 3000, 4000, 5000 | falls <= 0.25 x; drift as 2000 | lin_err <= 0.5 x; falls <= 0.5 x; head_err <= 0.5 x | yaw_err <= 0.5 x; falls <= 0.5 x |

A fall line never goes below 2 envs of 256 (the CoM-randomisation tails). The run stops at the first
missed line; a stopped run is not restarted with a changed reward.

## What the lines do NOT judge (read separately, never a stop)
- The abrupt stop (`--split stop --stop-from 0.10` and `0.15`, added 2026-12-22): reported next to the
  stop-rule evals, no line yet (a line needs its zero-action baseline and the user's call).
- Whether the gait has hip-roll weight shift at a sane period: the CPU deployment sim
  (`walk_kill_criteria.py --robot nobatt_g --commands 0.10,0.15`) on the exported ONNX. If it does not,
  the reference arm is the next run (AGENTS.md path step 5).
- The kill criteria (joint speed, limits, alternation, flight) on the deployment sim: a fail there means
  the checkpoint does not go on the robot.

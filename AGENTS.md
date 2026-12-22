# AGENTS.md

RL training for the rebuilt Microduck: a ~25 cm biped, trained in
[mjlab](https://github.com/mujocolab/mjlab) (MuJoCo Warp) with PPO (rsl_rl) at
50 Hz, exported to ONNX and run on the real robot. The goal is a policy trained
in sim that walks on the real robot.

## Read this first: one robot, four roles

There is **one robot**: 11 ST3215-HS servos (10 leg joints + neck_pitch), SCS0009
head (3 joints + jaw; the jaw is not an RL joint), **no battery** (12 V tether),
**backward (bird-style) knees**, 1120 g weighed. Code for any other build (the
battery pack, XL330 servos, rollers, the old tricks) was removed on 2026-12-20.
Do not bring it back. The `NoBatt` in task ids and `NOBATT_` in constant names
is just this robot's name in the code.

| Source | Role |
|---|---|
| **CAD** | geometry only (shapes, joint axes, positions). `cad/build_mjcf.py` writes the robot XMLs from it, then its stage 2 (`cad/measured_model.py`) applies what was measured on the robot (sole, head mass and lever, CoM). Never hand-edit the XMLs |
| **The robot** | every other number: joint zeros, limits, servo behaviour, delay, supply, IMU, mass. Measured on the robot, never estimated |
| **The sim** | a copy that must reproduce the robot. When they disagree, the sim is wrong |
| **The original Microduck** | the training recipe, and later its reference motions re-solved on our model. Never a source of numbers |

**One facts file:** `src/mjlab_microduck/robot/robot_facts_nobatt.json` lists every
physical number the code uses, with status (`MEASURED` / `UNMEASURED` + the
placeholder in use / `CAD` / `SETTING`), source and date.
`tests/test_facts_sources.py` fails when a constant in
`robot/microduck_constants.py`, `robot/servo_specs.py` or `motors/` is not in it
with the same value. A new or changed number goes in the code and the file
together. An `UNMEASURED` number gates deployment, not training.

**The agreed path** (2026-12-20, steps 4-5 revised 2026-12-21), in order, no step skipped:
1. remove old-robot code, one facts file (done);
2. one calibration procedure on the robot (joint zeros, stops, IMU level);
3. the sim matches the robot holding its poses and in small scripted moves;
4. the WALK in pose G, the original's recipe (reference-free velocity task, the
   original's zero-command standing envs, exact-zero commands and pushes):
   standing is walking at zero speed, so there is no separate stand task. No rule
   stops a run (user, 2026-12-22): evals are logged as information, a person decides;
5. only if that walk has no hip-roll weight shift at a sane period: waddle in
   place, then the reference arm (the original's reference motions re-solved on
   our model in pose G at the chosen period).

**The gate for any training run** is the robot regression: `scripts/robot_regression.py`
replays the robot's own measurements in the sim in BOTH measured poses (the friend's
standing pose and pose G: six tip points each and the still pitch / roll within 1.5 deg,
trunk roll per hip roll 0.70, per-joint held-out servo RMS under 2 deg). It is the first
check of the pre-training gate for every task and `tests/test_robot_regression.py`.
Known gaps are listed there with their evidence (the fore-aft tip window is 2-2.5 deg
wider in the sim in both poses; with the two-pose CoM fit that excess lands on the
friend pose's three forward tips and G's neck -15 back tip); a new miss refuses
training. The walk tasks' default pose is pose G (`POSE_G_RAD`, the robot's
`deploy/pose_G.json`); the stand and get-up tasks keep the friend's standing pose
(`STAND_POSE_RAD`). The trunk CoM placement is provisional, so every task randomises
trunk CoM x by +-13 mm. Contact: elliptic friction cone, impratio 10
(`CONTACT_CONE` / `CONTACT_IMPRATIO`) in training AND in the deployment sim; the
default pyramidal cone let a standing sole creep under any steady sideways force.

Also read `docs/robot_settings.md` (what the robot and sim must agree on) and
`docs/phase_walk.md`. `docs/ROADMAP.md`, `docs/servo_retarget.md`,
`docs/run4_recipe.md`, `docs/bracket_design.md`, `docs/bam_bench.md` and
`docs/servo_guardrails.md` are **history**: they describe earlier builds and
plans, and their numbers are not to be used.

## Commands

```bash
uv run list-envs                                    # live task registry
uv run python scripts/pretrain_gate.py --task <TASK_ID>   # robot regression + model/reference vs the robot facts; train runs it too
uv run python scripts/robot_regression.py --servo         # the sim against the robot's measurements, number by number
uv run train <TASK_ID> --env.scene.num-envs 64 --agent.max-iterations 5 --gpu-ids None   # SMOKE TEST, always first
uv run train <TASK_ID> --env.scene.num-envs 4096    # train (add --hf-jobs for Hugging Face Jobs)
uv run play <TASK_ID> --wandb-run-path <entity/project/run_id>
uv run scripts/export.py <TASK_ID> --wandb-run-path <...>   # -> ONNX (bakes the obs normalizer: the only allowed path)
uv run scripts/phase_walk_rehearsal.py --onnx out.onnx      # CPU deployment sim (servo model + command delay as trained)
uv run scripts/walk_kill_criteria.py --robot nobatt_g --onnx out.onnx [--phase-obs]   # pass/fail numbers for a walk (pose G)
uv run python scripts/eval_walk.py --checkpoint model_N.pt --iteration N --split standing|moving|turning   # deterministic eval, stop rules
uv run --with pytest python -m pytest tests/ -q
```

Tasks (each also as `-LightDR`, half-width randomisation):
`Mjlab-Velocity-Flat-Backlash-MicroDuck-NoBatt` (reference-free walk in pose G: THE training target),
`Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-NoBatt` (gait clock + reference in pose G: 1.0 s clock,
plain hip-roll waddle reference, docs/phase_walk.md; path step 5, the relaunch proposed 2026-12-22),
`Mjlab-Stand-Flat-Backlash-MicroDuck-NoBatt` (reference-free; kill criterion in its cfg),
`Mjlab-GetUp-Flat[-Backlash]-MicroDuck-NoBatt`.

## Repo map

- `src/mjlab_microduck/robot/robot_facts_nobatt.json` — the facts file (above).
- `src/mjlab_microduck/robot/microduck_constants.py` — robot cfgs, HOME, actuator groups.
- `src/mjlab_microduck/robot/microduck/` — robot XMLs **written by `cad/build_mjcf.py`**
  (`*_nobatt.xml` is the robot; `_backlash` twins from `add_backlash.py`). Collision
  families: `walk` (feet + trunk-floor box), `groundcontact`, `allcollisions`.
- `src/mjlab_microduck/motors/` — the servo models (`st3215hs.json` refitted on the
  robot 2026-12-20; `scs0009.json` datasheet) and the command delay.
- `src/mjlab_microduck/tasks/mdp.py` — all custom MDP functions.
- `src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py` — the shared base
  (robot, randomisation, observations, noise, delays). The registered tasks are
  built on it: `microduck_velocity_nobatt_env_cfg.py`, `microduck_phase_walk*_env_cfg.py`,
  `microduck_stand_nobatt_env_cfg.py`, `microduck_getup_env_cfg.py`.
- `src/mjlab_microduck/tasks/__init__.py` — task registration; `backlash.py` wraps a cfg onto the backlash model.
- `src/mjlab_microduck/phase_walk/` — gait clock rule and the reference table.
- `src/mjlab_microduck/pretrain_gate.py` — checks run before every training run.
- `scripts/robot_regression.py`, `cad/measured_model.py` — the sim-vs-robot regression and the measured model stage.
- `src/mjlab_microduck/export.py` — the ONNX export (normalizer baked in).
- `deploy/` — the robot-side harness (owned by the robot session).
- `tests/` — cfg-invariant and mdp regression tests (CPU).

## Invariants — do not break these

- **Observation layout** (retrain everything if it changes; the harness must match):
  `base_ang_vel 3, projected_gravity 3, joint_pos 14, joint_vel 14, last action 14,
  twist command 3` = **51**. Phase-walk and stand tasks append
  `gait phase [sin, cos] 2` = **53** (`[0, 0]` at zero command; always `[0, 0]` for
  the stand, which has no gait clock). The walk (`...-Velocity-...-NoBatt`, pose G)
  appends the **head-look command** `[neck_pitch, head_pitch, head_yaw]` 3 = **54**:
  deltas in rad from the default pose (pose G), zero = look straight ahead; head_roll
  is held at the default pose. Trained caps: neck +-0.26 (+-15 deg, the range measured
  on the robot), head pitch +-1.10, head yaw +-1.40, neck/head pitch kept inside the
  collision map `cad/head_pose_map.json`. Action: 14, offsets from the default pose
  (pose G for the walk, the friend's standing pose for the stand and get-up).
- **Joint layout** (14 servos): 0–4 left leg (hip_yaw, hip_roll, hip_pitch, knee,
  ankle), 5–8 neck_pitch, head_pitch, head_yaw, head_roll, 9–13 right leg. On
  backlash models passive joints INTERLEAVE — never hardcode joint indices in mdp
  functions; use the `_servo_joint_ids` / `_servo_joint_pos` helpers.
- **Unactuated joints are all named `passive_*`**; every actuator / obs / reward
  selector uses `^(?!passive_).*`.
- **Actuators are BAM-style voltage models** (`motors.FeetechActuator`; friction is
  computed by the actuator). Joint-friction randomisation must scale the actuator's
  `friction_scale` — `dof_frictionloss` is zeroed, so randomising it does nothing.
  A standalone env cfg must register the `expand_bam_friction_fields` startup event.
- **Servo P gain: the sim trains at P = 32 on the legs; the robot must be set to 32.**
- **Obs normalization is ON** → the normalizer must be baked into the ONNX
  (`scripts/export.py`). Never hand-convert a checkpoint.
- **Policies are UNFILTERED** (no action low-pass). Don't add one without a matched
  runtime flag and a transfer test.
- **Domain randomization must not accumulate across resets.** Custom DR functions
  restore-then-apply.
- If an obs is remapped to a sensor view (backlash encoder, bias), any tracking
  REWARD on the same quantity must measure the same view.
- **No reward patching to fix a gait.** The walking route is a gait clock plus
  imitation of a reference; change one thing per run and check the result in the
  viewer early.

## Building or changing a task

1. Build on `make_microduck_velocity_env_cfg` so randomisation / obs / noise / delays
   stay in sync.
2. **Verify physics assumptions in sim BEFORE training**: a target pose must be a
   stable equilibrium (hold it 3 s from noisy starts; check TILT, not just height);
   measure target heights off the current model, never carry them across model
   revisions.
3. Check cadence, joint speed, limit room and servo gain against the robot facts
   (`pretrain_gate.py`, `scripts/walk_fit_numbers.py`) before training.
4. Config conventions: `ENABLE_*` toggles + tuned constants at the top of the cfg
   file; register in `tasks/__init__.py`; own runner cfg with a distinct
   `experiment_name`.
5. Write cfg tests (`tests/test_*_cfg.py`): indices resolve on the model, weight
   signs, gates.
6. Smoke test (64 envs, 5 iterations), then train, then rehearse on CPU.

## Reward design — rules that were each learned the hard way

- **Sign convention (bit four envs):** mdp.py has two penalty styles. mjlab-base
  cost functions return ≥ 0 → negative weight. Self-negating microduck functions
  (`*_penalty`, `*_l1` returning ≤ 0) → POSITIVE weight. A negative weight on a
  self-negating penalty double-negates into a reward for the violation, and the
  policy will farm it (butt-hopping, crash-sits). **The infallible check: on
  every run, every `Episode_Reward/<penalty>` in wandb must be ≤ 0.**
- **RL optimizes the letter of the reward.** Every under-specified degree of
  freedom will be exploited (ballistic whip instead of a roll, shoulder-roll
  instead of sagittal, head-tripod instead of standing). Encode what counts as
  the maneuver in hard state-based gates (support contact, orientation-axis
  checks, latches), not in small penalty nudges.
- **No jackpots:** any "reach X" reward must be rate-limited or slewed.
  Arriving early at a goal state that then pays per-step is a jackpot that
  buys arbitrary violence. For commanded transitions, track a slewed internal
  target (constant-rate blend) — being ahead of the ramp pays zero, so slow IS
  the argmax. Speed-cap penalties alone integrate to a bounded cost and lose.
- **Never gate a positive reward on being in a bad state** (fallen, low) — the
  policy parks in the cheapest qualifying pose and farms it. Use
  potential-based shaping instead (pay Δprogress, e.g. Δcos(tilt): rising pays,
  holding pays zero, unfarmable). For rest tasks, audit each positive term
  against every stable flop (on back / face / side): if flopping keeps most of
  the stack, the policy will flop.
- **Episodic pose-landing tasks:** single fixed target from t=0 (Gaussian + L1
  on joints and height, generous std) + |a_z| impact penalty + two-layer
  upright — NOT keyframe/waypoint trajectories (the policy camps at
  waypoints). The path is what RL is supposed to discover.
- **Regularizers come in two kinds.** Motion-blockers (body_ang_vel,
  angular_momentum, pose std) penalize what a dynamic motion physically
  requires — keep them LOW for dynamic tasks. Smoothness (action_rate,
  joint_torque_rate) damps jitter without blocking slow big motions — safe to
  weight, but introduce it AFTER skill discovery (curriculum from ~0): any
  attempt-tax active while a hard skill is being explored makes "do nothing"
  win. Slow careful tasks (reaching) want heavier smoothness than walking.
- **Compare reward mass, not weights, when copying regularizers between envs.**
  PPO sees relative advantage: the same action_rate weight is 4× weaker under a
  4×-larger positive task stack.
- **Tracking Gaussian std:** ≈ the error you still care about, not the max
  error — too loose has no gradient at small errors. BUT before tightening,
  ask whether the error is escapable by the policy or inherent to the behavior
  you want (a heavy head MUST oscillate while walking; a tight
  instantaneous head-tracking std taxed walking so hard the policy stood
  still). Price only the escapable part — e.g. L1 on a 1 s EMA charges DC bias
  and lets oscillation cancel.
- **Multiplicative composites beat additive sums at goal states:** when an
  additive stack has a compromise basin (80% of every term via a lean), a
  product of Gaussians collapses on any single deficient factor — but pick stds
  wide enough that the CURRENT policy scores visibly, or the gradient is
  invisible and nothing changes.
- **Joints parking on hard limits:** fix with a qpos-side limit-proximity
  penalty on the offending joints; the stock `dof_pos_limits` only fires in the
  last ~7.5% of range, and command-side penalties don't work (wide ctrlrange is
  intentional — low-kp servos need overshoot).

## Commands, observations, dead weights

- **A command input that is never non-zero has dead weights forever.** A
  command the policy will ever be given keeps a small non-zero sampling range
  from step 0. (Inputs nobody commands are not kept: the head / body pose slots
  were removed on 2026-12-20; the head-look command came back on 2026-12-21 for
  the walk, 3 dims, because the show needs it.)
- **Zero-command behavior must be explicitly trained** (`zero_command_prob`-style
  exact-zero sampling): uniform sampling essentially never produces the all-zero
  command, which is exactly the deployment idle state.
- Rare-but-important command regions need explicit buckets — e.g. turn-in-place
  (`rel_turn_in_place_envs`): independent uniform sampling made spinning ~2% of
  experience and it never trained.

## Curricula

- Steps are env steps: `iteration × 24` (`NUM_STEPS_PER_ENV = 24`).
- Use the proven split: `microduck_mdp.reward_weight` for weight schedules, a
  dedicated params-curriculum for command/event ranges. `mdp.reward_weight` is
  a step function, not an interpolation — discretize ramps into stages.
- Mutate term cfgs via the managers (`env.event_manager.get_term_cfg(...)`),
  never `env.cfg.events[...]` — managers deepcopy their cfg at init, so writes
  to `env.cfg` are silent no-ops (this also bites eval scripts that force
  spawn states).
- **Phase-align every stage with what the policy has actually learned**: don't
  harden spawn mixes before the current slice consolidates; don't introduce
  taxes before the skill exists. When a wandb metric steps DOWN exactly at
  curriculum stage boundaries, the pacing is wrong — stretch stages or move
  the introduction later, never earlier.
- Reverse-curriculum spawns (starting episodes partway through the maneuver,
  including nearly-done) are the reliable fix for "learns the start, never the
  last mile" — the frontier otherwise gets no on-policy data.

## Training ops & reading a run

- wandb project `mjlab_microduck`; logs in `logs/<experiment_name>/`; resume
  with `--agent.load-checkpoint model_XXXX.pt --agent.resume True`.
- **Warm start ≠ resume.** mjlab's runner stores `common_step_counter` in the
  checkpoint and restores it (plus the iteration) on load, so loading another
  task's checkpoint jumps every step-based curriculum to its final stage in
  iteration 1. Prefix `MICRODUCK_WARM_START=1` (mdp.py Patch 5, forwarded to HF
  Jobs) to restart both at 0 while keeping weights/normalizer/optimizer. Also
  collapse the inherited curricula of the SOURCE task to their final stage in
  the target cfg — the loaded policy was trained under those conditions. Only warm-start across tasks with
  compatible normalizers (the stand expert's twist std is 0.005: never seed a
  walking env from it).
- Watch per-iteration: mean reward rising AND episode length behaving as the
  task demands; every penalty term ≤ 0; the MAIN task term actually growing
  (total reward can rise purely on regularizers while the trick never happens).
  `Episode_Reward/<term>` logs the WEIGHTED value — a term at weight 0 reads 0
  regardless of behavior, so interpret against the weight schedule.
- Budgets: simple episodic tricks ≈ 1000 iters at 4096 envs; gaits and
  curriculum-heavy recovery need 4000–6000.
- **Measure before theorizing.** When a run "fails", run a headless eval of the
  actual checkpoint (per-spawn-type batteries, end-state clusters, angular-rate
  profiles) before changing rewards: past "failures" turned out to be early
  checkpoints, a success criterion splitting one behavior cluster in half, and
  a pay cap fighting measured physics. Sim metrics can pass while the video
  fails the human eye — watch the video AND check which geom/axis touches.
- Report what rollouts actually show ("rolls but face-plants 1 in 3"), not
  "it works!". The user decides when it's good enough.

## Sim2real footguns (cost real debugging weeks)

- A fresh `uv sync` is the ground truth (HF Jobs run one): anything that only
  works via manually-installed local packages will die remotely. Keep
  `pyproject.toml` honest.
- **Wheels are per-architecture.** On linux-`aarch64` (DGX Spark / GB10) PyPI's
  torch wheel is CPU-ONLY (`2.9.1+cpu`, `torch.version.cuda is None`), so
  `torch.cuda.device_count() == 0` and mjlab's `select_gpus()` indexes an empty
  list → `IndexError` before iteration 0. `[tool.uv.sources]` routes torch to
  the cu129 index for `aarch64` only (cu129 matches the CUDA toolkit warp
  bundles; x86_64/HF Jobs stay on PyPI). Two silent break points, both locked
  by `tests/test_aarch64_cuda_torch.py`: torch must stay a DIRECT dependency
  (uv applies `[tool.uv.sources]` to direct deps only — deleting the
  redundant-looking `torch==` pin makes the routing a no-op), and the pin must
  stay `==`, since the CUDA index carries newer builds than PyPI (a `>=`
  silently dragged torch 2.9.1 → 2.13.0).
- Physics-aligned limits: a 25 cm robot tumbles at 3.5–5.5 rad/s NATURALLY —
  don't impose human-scale speed intuitions via caps; put anti-violence
  pressure on impacts and thrash (|a_z|, action_rate, support gates), not on
  rotation speed.
- IMU DR is zero-centered — it trains tolerance to misalignment magnitude, and
  CANNOT compensate a systematic mounting bias (that's a runtime calibration).
- **The command delay is part of the policy's world.** Training delays the
  position target 3–9 PHYSICS steps (15–45 ms, `motors.DELAY_MIN_LAG/MAX_LAG`;
  the robot measured 25 ms on 2026-12-20). `scripts/infer_policy.py` and
  `scripts/phase_walk_rehearsal.py` apply it by default (`BamCommandDelay`); the
  `--delay` flag is a different thing (policy actions, in 20 ms policy steps).
  Do not tune anything to rely on a long delay: the harness delay is to be cut.
- Rehearse every ONNX in `scripts/phase_walk_rehearsal.py` (the CPU deployment
  sim) and run `scripts/walk_kill_criteria.py` before it goes near the robot. A
  run that needed `--skip-pretrain-gate` is not a robot candidate.

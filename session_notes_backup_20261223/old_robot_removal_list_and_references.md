# Reference motions of the original + old-robot removal list (2026-12-20, read-only audit at 95a068ad)

## Job 1: the original Microduck's reference motions

- The original's shipped walk is REFERENCE-FREE (velocity recipe). An imitation task existed upstream
  from 2026-01-17 and was deleted on 2026-04-01 (commits 28a1087d / d58ea5cd "cleanup and readme"):
  `tasks/microduck_imitation_env_cfg.py`, `imitation_command.py`, `imitation_mdp.py`,
  `reference_motion.py`, `scripts/replay_reference_motion.py`, `data/reference_motion.pkl`.
- Data: `reference_motion.pkl`, git-LFS, 96 MB (oid 4b7ca536...), last updated 2026-02-07. NOT in the
  local LFS cache; not downloaded (a download needs the user's OK; LFS may no longer serve it).
- Format (from the loader): dict keyed "dx_dy_dtheta"; per motion `period` and polynomial coefficients
  in phase for 36 dims: joint pos (14), joint vel (14), foot contacts (2), base lin vel (3), base ang
  vel (3). No foot or trunk paths in the pickle. Command range trained: vx -0.1..0.15, vy +-0.15,
  yaw +-1.0.
- Generator: Open_Duck_reference_motion_generator (placo walk engine: footstep planner + ZMP walk
  pattern + IK). Its raw recordings DO hold root pose, toe positions, toe velocities, contacts at
  50 fps. Robots shipped: go_bdx, open_duck_mini, open_duck_mini_v2. No microduck config in the repo
  (the microduck one was never published there; apirrone/microduck returned 404).
  open_duck_mini_v2 defaults: single support 0.17 s, double support ratio 0.18, foot height 40 mm,
  trunk pitch -3 deg, feet spacing 0.16 m, max dx 0.08 fwd / 0.03 back.
- So "copy the real Microduck's references" is not possible as files; what can be reproduced is the
  METHOD: run placo's walk engine on OUR model (it needs a URDF of our robot + a placo_defaults.json),
  which is a re-solve of foot/trunk paths through our leg by construction.
- Feasible numbers for our robot (model at 95a068ad + measured knee range): cadence 0.50 s; knee stop
  no longer binds; speed cap 5.55 rad/s allows 20-25 deg knee swing = 6.6-8.8 mm shortening, about
  10-12 mm sole clearance; top forward speed 0.085 m/s searched (0.25 m/s by the speed formula).
- Lost in translation: the original's 20 mm lift and its cadence, its joint angles (forward knee),
  its speed range, and the ZMP plan's validity is for placo's rigid model, not our servos (still
  needs the deployment-sim check: our scripted table falls open loop).

## Job 2: removal list (subagent sweep; file:line)

### XL330 / BAM XL330
- robot/microduck_constants.py:206-236 (METAL_GEAR_PER_JOINT_MOTORS, PLASTIC_GEARS, vin 6.5-8.2),
  :275-279, :523 (USE_XL330 / MICRODUCK_XL330), :69 SERVO_MESH_NAME="xl330" -> delete.
  Breaks tests/test_gear_models.py, test_infer_policy_bam.py, test_servo_limits.py:205-212.
- bam_servos.py:3-29, actuator/friction_dr_bam.py:18 docstrings -> rewrite.
- scripts/infer_policy.py:34-51 (BAM_MOTOR_NAME, BAM_VIN_RANGE, BAM_DELAY 3-6), :1354-1463
  (--motors xl330, --plastic-gears) -> delete. Breaks test_infer_policy_bam.py.
- publish/manifest.py:28 "servos":"xl330" -> replace. Breaks test_publish_manifest.py:43,53.
- pyproject.toml:98-100 + uv.lock pin BAM branch xl330m288t-mg-rl.
- Comments: tasks/testbench_env_cfg.py, robot/xl330_test_bench/, tasks/mdp.py:733,
  velstand_env_cfg.py:19,48, velocity_env_cfg.py:1041, roller_crouch_env_cfg.py:73,
  pretrain_gate.py:72, publish/cli.py:280, sim/body_server.py:20.

### Battery
- motors/__init__.py:58-62 "3S pack" ST3215_VIN_RANGE=(9.9,12.6); microduck_constants.py:518-522
  NOBATT_VIN_RANGE = same, TODO tether voltage unconfirmed -> replace from a measured value (no
  supply-voltage key in the facts file yet).
- servo_specs.py:165 7.4 V "2S"; infer_policy.py:37.
- battery_ground naming on the no-battery robot: velocity_env_cfg.py:52,283-318,483-487;
  phase_walk_nobatt_env_cfg.py:12,38 -> rename (e.g. trunk_ground). Breaks
  test_battery_termination.py, test_nobatt_cfg.py:140-147,195, test_velocity_nobatt_cfg.py:57.
- battery_collision geoms in the six battery XMLs; battery body in the rollers XMLs.
  test_nobatt_cfg.py:34-109 diffs each nobatt XML against its battery twin.

### Masses (robot: 1120 g)
- servo_specs.py:199 MODEL_MASS_KG = 1.5028 (CODE: scales reward weights) -> from facts file.
- microduck_constants.py:139 (1360 g), :454 (1266.9 vs 1506.9 g); docs/robot_settings.md:180
  (1.497 kg); README.md:7,149 (~800 g); AGENTS.md:22; docs/ROADMAP.md:41,164,436,573;
  servo_retarget.md:111,146; bracket_design.md:90; cad/build_links.py:154.

### Gait period 0.35 s
- deploy/harness.py:23 docstring (robot session's file).
- phase_walk/data/phase_walk_reference.json (battery, 0.35 s) is still the DEFAULT table in
  phase_walk/reference.py:35-43,143 and bake_phase_reference.py:137.

### Command delay (code: 20-50 ms, 4-10 steps)
- 15-30 ms / 3-6: README.md:97, AGENTS.md:360, infer_policy.py:41-46, test_infer_policy_bam.py:148.
- 10-30 ms / 2-6: docs/phase_walk.md:177, getup.md:66, ROADMAP.md:401, servo_retarget.md:46,161,
  phase_walk_env_cfg.py:111, scripts/servo_stand_osc_check.py:16, test_deploy_harness.py:804.

### docs/robot_settings.md
- :43-62 HOME hip +-0.3467, knee 0, ankle -+0.3467, trunk 0.1489 vs code 0.7658 / 1.0716 / 0.3058 /
  0.1469 (microduck_constants.py:143,500-502). :97 "3S pack". :180 1.497 kg.

### Obs slots fed (near) zeros
- body_pose (6): +-5 mm / +-0.05 rad, reward weight 0 (velocity_env_cfg.py:798-808,836-839,954-968).
- head_pose (4): +-0.05 rad in phase walk and stand. Harness sends zeros for both (harness.py:457-458).
- Stand task: phase slot always [0,0].
- Removing them changes the actor layout (61/63-D): deploy/make_constants.py:355-360 hard-codes it,
  harness.py:441-475 asserts it against the ONNX; every exported policy so far becomes unloadable.

### Tasks and notebooks
- NoBatt tasks (10): Velocity Phase-NoBatt(+LightDR), NoBatt(+LightDR), Stand NoBatt(+LightDR),
  GetUp NoBatt variants. Battery/old: the other 36 ids.
- cfg modules only battery tasks use: velstand, standup, sitstand, ground_pick, ball_kick,
  velocity_rollers, velocity_swizzle, roller_crouch/slope/standup, spin, roulade, testbench.
  Shared with NoBatt (keep, strip battery branch): velocity, phase_walk, getup.
- notebooks/microduck_train_free_gpu.ipynb trains the battery task -> delete.
- Deleting battery-only tasks breaks ~16 test files (velstand, roller_*, spin*, swizzle,
  ground_pick*, sitstand_fallback, training_bundles, head_pose_bias, obs_nan_guard,
  battery_termination, phase_walk registration, hf_jobs_flag, head_pose_map, getup_cfg,
  publish_manifest).
- deploy/harness.py:44 defaults to the BATTERY policy_constants.json (forward knee, hip 0.3467).

### Docs describing the original as ours
- AGENTS.md:48,72,89,99-136 (XL330, gears, MICRODUCK_PLASTIC_GEARS, 14 joints), :65 and
  README.md:156 (Onshape export), README.md:7,97,119-149, docs/velstand_policy.md,
  servo_retarget.md:153-176, bam_bench.md, servo_guardrails.md:144-150.

### Facts file
- src/mjlab_microduck/robot/robot_facts_nobatt.json: mass_g 1120, command_delay_ms 40, tip_over_deg,
  st3215_kp_fw_on_robot 16, st3215_no_load_speed_rad_s (null), joint_limits_deg (null). Read only by
  pretrain_gate.py and walk_kill_criteria.py.

### Not examined
logs/, bench_params/, cad/ bodies, docs/superpowers/, notebook cell bodies, CSV data, ONNX binaries.

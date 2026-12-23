# Walk A/B — arm A hand-over (2026-12-20)

Nothing committed, nothing pushed. All work is uncommitted in `md_cloud_wt` (branch `cloud-servo-refit`, HEAD dac54ec5).
Verified on a throwaway copy = `cloud-servo-refit` + `git merge flat-soles` (179bc551, merges clean) + these files.

## Arm A file set (commit these together; tree passes with only these)
- new: `src/mjlab_microduck/tasks/microduck_velocity_nobatt_env_cfg.py`, `scripts/walk_kill_criteria.py`,
  `scripts/walk_fit_numbers.py`, `tests/test_velocity_nobatt_cfg.py`, `tests/test_walk_kill_criteria.py`,
  `notebooks/microduck_train_nobatt_walk.ipynb`
- modified: `src/mjlab_microduck/tasks/__init__.py` (registration), `src/mjlab_microduck/tasks/microduck_phase_walk_nobatt_env_cfg.py`
  (`swap_to_nobatt` extracted), `src/mjlab_microduck/pretrain_gate.py` + `tests/test_pretrain_gate.py` (model checks for every
  NoBatt walk task, reference checks only for `-Phase`), `scripts/phase_walk_rehearsal.py` (records foot load, tilt, velocity)

## Arm B files — NOT ready, do not commit with arm A (18 tests fail until a 0.60 s table is baked)
`src/mjlab_microduck/phase_walk/reference.py` (GAIT_PERIOD_S 0.60), `tasks/mdp.py`, `tasks/microduck_phase_walk_env_cfg.py`,
`tests/test_phase_walk.py`, `docs/phase_walk.md`, `scripts/bake_phase_reference.py`, `scripts/search_phase_gait.py`

## Commands
- train: `uv run train Mjlab-Velocity-Flat-Backlash-MicroDuck-NoBatt --env.scene.num-envs 4096 --agent.max-iterations 6000 --agent.save-interval 250`
- gate: `uv run python scripts/pretrain_gate.py --task Mjlab-Velocity-Flat-Backlash-MicroDuck-NoBatt`
- judge a checkpoint: `uv run python scripts/walk_kill_criteria.py --robot nobatt --onnx <file>.onnx --json out.json --video out.mp4`
- the numbers the recipe was fitted to: `uv run python scripts/walk_fit_numbers.py --robot nobatt`

## Results on the merged flat-sole tree
- gate: CLEAR TO TRAIN (flat_soles 100 %/99 %, mass 1120 g, delay 40 ms in 20–50; WARN sim P32 vs robot last set P16)
- smoke (64 envs, 5 it, CPU, gate active, no skip flag): exit 0, actor obs 61-D, reward 0.62 → 0.45, all penalties ≤ 0
- full pytest, arm A set only: 567 passed, 3 failed = known head-pose-map test + 2 `test_deploy_harness` constants tests
  (in that copy the deploy JSONs were at HEAD; the working tree has another session's regenerated ones)
- full pytest with arm B period files too: 21 failed (the 3 above + 18 phase-table/period tests)

## Not verified
- kill-criteria script has never judged a real trained ONNX (unit tests only)
- notebook never run on Kaggle/Colab; `BRANCH` is a placeholder that asserts until set
- smoke test ran on CPU, not on a GPU

## Arm B findings so far (search results lost when the disk filled; re-run needed)
- at 0.60 s with 10° limit margin the robot barely unloads a foot (best lift 0.8 mm in place, whole hip-roll range used)
- at 0.44 s on flat soles: lift 9.3 mm in place, 0 falls, tilt 7.5°, margin 10.1°. 0.50 s never finished.
- the edge-sole model is useless for gait design (hip-roll sway does not shift load on it)

## Update 2026-12-20 (later): arm B search finished (well inside the 2 h box)
Commits since (cloud-servo-refit, not pushed): 195f64fb swing target 6 -> 9 mm; kill-criteria --gait period fix.
Search results (flat soles, deployment sim, 5 seeds x 10 s, `walk_kill_criteria.py --gait`):
- 0.60 s (`gait_params_walk_slow_bk.json`): lift 2.7-3.3 mm, 0.015-0.019 m/s, alternation 62-79 %, closest limit 5.3 deg. NOT a walk.
- 0.50 s (`gait_params_walk_p050_experiment.json`): lift 11.3-11.9 mm, 0.095 m/s at full stride, 0 falls, 100 % alternation,
  cycle 0.50 s, joint speed 3.6 rad/s (cap 5.55). Closest limit per tick 7.0 deg (right knee); the search's 10.4 deg was on the
  phase-averaged table (what the gate checks), not per tick.
Both param files are untracked in src/mjlab_microduck/phase_walk/data/. Nothing baked: GAIT_PERIOD_S is still 0.60 in the
uncommitted arm B edits and needs a decision (recommend 0.50).

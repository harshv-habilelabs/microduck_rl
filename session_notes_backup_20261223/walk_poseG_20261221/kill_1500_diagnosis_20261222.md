# Walk pose G (d3d81d28) killed at 1500: what the evidence says, 2026-12-22

No W&B login and no Kaggle access here; the run's checkpoints are NOT local (~/Downloads model_*.pt are 53-input
checkpoints of an earlier run, Dec 21 morning; the walk has 54 inputs). So no replay of the policy.

## From the Kaggle log (last block, it 1514), decoded with the task's weights (logged = weight x mean kernel x alive s / 20 s)
- Episode length 624 of 1000: episodes still end in falls often.
- track_linear_velocity 0.108 (weight 2, std 0.198, error includes vertical speed): mean kernel ~0.09 -> typical speed
  error ~0.3 m/s. Standing still would score ~0.8 (|cmd| ~0.09 m/s). It moves fast, off-command.
- upright 0.803 (weight 2, std sqrt(0.05)): kernel ~0.64 -> trunk tilt ~8 deg on average.
- Eval at 1500 (moving): lin_err 0.217 vs standing still 0.091: it moves ~0.2 m/s more than asked. Commands are
  small (vx +-0.15, vy +-0.08), so "0.8 x standing still" is not a strict line here: even 1.0 x misses by 2.2x.
- self_collisions -0.043: feet touching each other / the holder box sometimes.
Reading: a leaning lurch (falls forward/sideways into motion), not stepping. Which direction it goes is NOT known
without the checkpoint.

## Load-friction refit (the "sticky knee") as the single change: measured, does not matter here
Deployment-style sim (robot_regression.StandSim, BAM, delay, backlash), pose G, scripts in
/private/tmp/claude-501/s/137930389786/scratchpad/stepfric/steptest.py:
- alternate 9 mm foot lift (IK, foot level), 1 s cycle: knee lag p95 9.06 deg old vs 8.47 refit; lean 7.8 vs 8.2 deg;
- same motion with the robot IN THE AIR: knee lag p95 8.45 old vs 8.41 refit -> the lag is servo speed + delay, not load;
- zero actions with pushes (standing, it 2000, 64 envs): 34/64 fell old vs 35/64 refit.
Open-loop, no swept foot leaves the floor in pose G: 9-15 mm lift, 1.0-1.5 s cycle, hip-roll sway 0/+-8/+-12 deg,
4 phases -> lift <= 1.7 mm; without sway the robot tips ~8 deg onto the lifting foot (the policy's lean).
That is a hint (open loop, not a gait search) that a clean step in pose G is hard for this servo model.

# Microduck RL (the rebuilt, tethered Microduck)

RL training for one robot: a ~25 cm biped with 11 ST3215-HS servos (legs + neck pitch),
an SCS0009 head, backward (bird-style) knees, no battery (12 V tether), 1120 g weighed.
Trained in [mjlab](https://github.com/mujocolab/mjlab) (MuJoCo Warp) with PPO at 50 Hz,
exported to ONNX, run on the robot by the harness in `deploy/`.

**Read [AGENTS.md](AGENTS.md) first**: the roles of the CAD, the robot, the sim and the
original Microduck, the agreed path, the invariants and the commands.

```bash
uv run list-envs                                                     # the registered tasks
uv run python scripts/pretrain_gate.py --task Mjlab-Velocity-Flat-Backlash-MicroDuck-NoBatt
uv run train Mjlab-Velocity-Flat-Backlash-MicroDuck-NoBatt --env.scene.num-envs 64 --agent.max-iterations 5 --gpu-ids None   # smoke test
uv run --with pytest python -m pytest tests/ -q
```

Tasks (each also `-LightDR`): `Mjlab-Velocity-Flat-Backlash-MicroDuck-NoBatt` (reference-free
walk in pose G) and `Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-NoBatt` (1.0 s gait clock +
the plain hip-roll waddle reference, `docs/phase_walk.md`). The Kaggle/Colab notebook is
`notebooks/microduck_train_walk_poseG.ipynb`; no rule stops a run.

The robot model is built from the CAD by `cad/build_mjcf.py` (never hand-edit the XMLs);
every physical number is in `src/mjlab_microduck/robot/robot_facts_nobatt.json`.
Code for earlier builds and tasks was removed on 2026-12-20 and 2026-12-22; git keeps it.

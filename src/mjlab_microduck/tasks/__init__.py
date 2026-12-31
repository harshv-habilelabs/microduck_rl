from mjlab_microduck.pretrain_gate import maybe_run_pretrain_gate
from mjlab_microduck.train_hook import maybe_init_checkpoint, maybe_submit_to_hf_jobs

# `train <walk task>` first has to pass the pre-training gate (pretrain_gate.py): the
# model vs the measured robot for every NoBatt walk task, plus, for -Phase tasks, the
# reference gait vs the servo's speed, the joint limits and the original's cadence.
# Exits 1 here if it fails, before a job is submitted or a GPU is touched;
# `--skip-pretrain-gate` overrides. A no-op for other tasks.
maybe_run_pretrain_gate()
# `train <task> ... --hf-jobs` submits to HF Jobs and exits here, before any
# of the cfg imports below: this module is what mjlab's plugin loader pulls
# in, and it is the only train path no install order can take from us (see
# train_hook.py). A no-op without the flag.
maybe_submit_to_hf_jobs()
# `--init-checkpoint <path | hf://bundle>`: resume/warm-start from a shared training bundle
# (checkpoints.py, docs/training_checkpoints.md). A no-op without the flag.
maybe_init_checkpoint()

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner


class MicroduckOnPolicyRunner(VelocityOnPolicyRunner):
    def __init__(self, env, train_cfg: dict, log_dir=None, device="cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        # resolve_symmetry_config injects _env into train_cfg["algorithm"]["symmetry_cfg"]
        # in-place, sharing the same dict object with self.alg.symmetry.  Replace the
        # train_cfg reference with a copy that omits _env so dump_yaml can serialize the
        # config (MjSpec is not picklable), without touching the PPO's internal reference.
        alg = train_cfg.get("algorithm", {})
        sym = alg.get("symmetry_cfg") if isinstance(alg, dict) else None
        if isinstance(sym, dict) and "_env" in sym:
            alg["symmetry_cfg"] = {k: v for k, v in sym.items() if k != "_env"}


from .microduck_phase_walk_nobatt_env_cfg import (
    make_microduck_phase_walk_nobatt_env_cfg,
    nobatt_robot_cfg,
    MicroduckPhaseWalkNoBattLightDrRlCfg,
    MicroduckPhaseWalkNoBattRlCfg,
)
from .microduck_velocity_nobatt_env_cfg import (
    make_microduck_velocity_nobatt_env_cfg,
    pose_g_robot_cfg,
    MicroduckVelocityNoBattLightDrRlCfg,
    MicroduckVelocityNoBattRlCfg,
)
from .microduck_stand_nobatt_env_cfg import (
    make_microduck_stand_nobatt_env_cfg,
    stand_robot_cfg,
    MicroduckStandNoBattLightDrRlCfg,
    MicroduckStandNoBattRlCfg,
)
from .backlash import make_backlash_variant

# ONE ROBOT: every task here is for the rebuilt, tethered (no battery pack) Microduck, in
# pose G. The stand task (pushes, zero command) is back since 2026-12-31, in pose G. "NoBatt" stays in the ids
# because deploy/ and the notebooks refer to them.

# Backlash tasks: +-1 deg serial gear play per servo + encoder-through-backlash actuator
# feedback and joint obs (tasks/backlash.py).
# (task_id, make_fn, make_kwargs, rl_cfg, backlash robot cfg)
_BACKLASH_TASKS = (
    # Gait clock + imitation of a baked reference (docs/phase_walk.md).
    ("Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-NoBatt", make_microduck_phase_walk_nobatt_env_cfg, {}, MicroduckPhaseWalkNoBattRlCfg, pose_g_robot_cfg()),
    ("Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-NoBatt-LightDR", make_microduck_phase_walk_nobatt_env_cfg, {"light_dr": True}, MicroduckPhaseWalkNoBattLightDrRlCfg, pose_g_robot_cfg(light_dr=True)),
    # Reference-free velocity recipe (microduck_velocity_nobatt_env_cfg.py).
    ("Mjlab-Velocity-Flat-Backlash-MicroDuck-NoBatt", make_microduck_velocity_nobatt_env_cfg, {}, MicroduckVelocityNoBattRlCfg, pose_g_robot_cfg()),
    ("Mjlab-Velocity-Flat-Backlash-MicroDuck-NoBatt-LightDR", make_microduck_velocity_nobatt_env_cfg, {"light_dr": True}, MicroduckVelocityNoBattLightDrRlCfg, pose_g_robot_cfg(light_dr=True)),
    # Standing balance under pushes, pose G (microduck_stand_nobatt_env_cfg.py).
    ("Mjlab-Stand-Flat-Backlash-MicroDuck-NoBatt", make_microduck_stand_nobatt_env_cfg, {}, MicroduckStandNoBattRlCfg, stand_robot_cfg()),
    ("Mjlab-Stand-Flat-Backlash-MicroDuck-NoBatt-LightDR", make_microduck_stand_nobatt_env_cfg, {"light_dr": True}, MicroduckStandNoBattLightDrRlCfg, stand_robot_cfg(light_dr=True)),
)
for _task_id, _make_cfg, _kw, _rl_cfg, _robot_cfg in _BACKLASH_TASKS:
    register_mjlab_task(
        task_id=_task_id,
        env_cfg=make_backlash_variant(_make_cfg(**_kw), _robot_cfg),
        play_env_cfg=make_backlash_variant(_make_cfg(play=True, **_kw), _robot_cfg),
        rl_cfg=_rl_cfg,
        runner_cls=MicroduckOnPolicyRunner,
    )

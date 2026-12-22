"""Phase-walk tasks: Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-NoBatt and its
-LightDR twin (registered in tasks/__init__.py). Gait clock + imitation of the baked
reference table (phase_walk/data/phase_walk_reference_nobatt.json, offsets from HOME).

The robot entity is supplied at registration (make_backlash_variant replaces it);
`nobatt_robot_cfg` gives the one to pass.
"""

from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg

from mjlab_microduck.robot.microduck_constants import (
    MICRODUCK_WALK_BACKLASH_NOBATT_ROBOT_CFG,
    MICRODUCK_WALK_NOBATT_ROBOT_CFG,
)
from mjlab_microduck.tasks.microduck_phase_walk_env_cfg import (
    MicroduckPhaseWalkRlCfg,
    light_dr_robot_cfg,
    make_microduck_phase_walk_env_cfg,
)

def nobatt_robot_cfg(backlash: bool = True, light_dr: bool = False):
    cfg = MICRODUCK_WALK_BACKLASH_NOBATT_ROBOT_CFG if backlash else MICRODUCK_WALK_NOBATT_ROBOT_CFG
    return light_dr_robot_cfg(cfg) if light_dr else cfg


def swap_to_nobatt(cfg: ManagerBasedRlEnvCfg, light_dr: bool = False) -> ManagerBasedRlEnvCfg:
    """Give the cfg the plain (non-backlash) robot with the LightDR supply ranges when
    `light_dr`. The velocity base already has the robot, its trunk floor sensor and
    its spawn height; kept as one place where the walk tasks pick their robot entity."""
    cfg.scene.entities = {**cfg.scene.entities, "robot": nobatt_robot_cfg(backlash=False, light_dr=light_dr)}
    return cfg


def make_microduck_phase_walk_nobatt_env_cfg(
    play: bool = False,
    rough: bool = False,
    light_dr: bool = False,
) -> ManagerBasedRlEnvCfg:
    # Lazy: microduck_velocity_nobatt_env_cfg imports this module.
    from mjlab_microduck.tasks.microduck_velocity_nobatt_env_cfg import apply_pose_g

    cfg = make_microduck_phase_walk_env_cfg(play=play, rough=rough, light_dr=light_dr)
    swap_to_nobatt(cfg, light_dr=light_dr)
    # Default pose and spawn = pose G (2026-12-22), as the reference-free walk: the table is
    # baked about G (scripts/bake_phase_reference.py --pose G); registration swaps in
    # pose_g_robot_cfg (tasks/__init__.py).
    return apply_pose_g(cfg)


MicroduckPhaseWalkNoBattRlCfg = replace(
    MicroduckPhaseWalkRlCfg,
    experiment_name="phase_walk_nobatt",
    run_name="phase_walk_nobatt",
)
MicroduckPhaseWalkNoBattLightDrRlCfg = replace(
    MicroduckPhaseWalkRlCfg,
    experiment_name="phase_walk_nobatt_lightdr",
    run_name="phase_walk_nobatt_lightdr",
)

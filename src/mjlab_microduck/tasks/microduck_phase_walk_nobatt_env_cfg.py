"""Phase walk on the NO-BATTERY robot (tethered: one power wire, no 240 g pack).

Task ids: Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-NoBatt and its -LightDR
twin (registered in tasks/__init__.py). They are the phase-walk tasks with the
robot swapped, nothing else:

  - robot: robot_walk_backlash_nobatt.xml (cad/build_mjcf.py --no-battery), with
    NOBATT_HOME_FRAME (hip pitch re-solved: HOME_FRAME tips forward without the
    rear pack) and the supply-voltage constants NOBATT_VIN_RANGE /
    NOBATT_VIN_DROP_GAIN_RANGE (microduck_constants; TODO there: the tether
    voltage is unconfirmed, the values are the battery tasks' for now);
  - the battery_ground termination's sensor watches `batteryholder_collision`
    (the pack's box is gone; the holder is the lowest trunk part left);
  - spawn height follows NOBATT_HOME_TRUNK_Z (same 5 mm / LightDR 2.5 mm drop);
  - imitation / contact_match use the no-battery reference table
    (phase_walk_reference_nobatt.json, offsets from NOBATT_HOME_FRAME).

The robot entity is supplied at registration (make_backlash_variant replaces it),
like the battery phase-walk twins; `nobatt_robot_cfg` gives the one to pass.
"""

from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg

from mjlab_microduck.robot.microduck_constants import (
    HOME_TRUNK_Z,
    MICRODUCK_WALK_BACKLASH_NOBATT_ROBOT_CFG,
    MICRODUCK_WALK_NOBATT_ROBOT_CFG,
    NOBATT_HOME_TRUNK_Z,
)
from mjlab_microduck.tasks.microduck_phase_walk_env_cfg import (
    MicroduckPhaseWalkRlCfg,
    light_dr_robot_cfg,
    make_microduck_phase_walk_env_cfg,
)

BATTERY_GROUND_SENSOR = "battery_ground_contact"   # name kept: the termination refers to it
HOLDER_GEOM_PATTERN = r"^batteryholder_collision$"


def nobatt_robot_cfg(backlash: bool = True, light_dr: bool = False):
    cfg = MICRODUCK_WALK_BACKLASH_NOBATT_ROBOT_CFG if backlash else MICRODUCK_WALK_NOBATT_ROBOT_CFG
    return light_dr_robot_cfg(cfg) if light_dr else cfg


def swap_to_nobatt(cfg: ManagerBasedRlEnvCfg, light_dr: bool = False) -> ManagerBasedRlEnvCfg:
    """Put the no-battery robot into a cfg built on the velocity task: robot entity,
    floor detector on the holder, spawn height. Call AFTER apply_light_dr (the spawn
    range is shifted as it stands). Shared by the phase-walk and velocity NoBatt tasks."""
    cfg.scene.entities = {**cfg.scene.entities, "robot": nobatt_robot_cfg(backlash=False, light_dr=light_dr)}

    sensors, found = [], False
    for s in cfg.scene.sensors:
        if s.name == BATTERY_GROUND_SENSOR:
            s = replace(s, primary=replace(s.primary, pattern=HOLDER_GEOM_PATTERN))
            found = True
        sensors.append(s)
    assert found, f"{BATTERY_GROUND_SENSOR} sensor missing: the velocity task changed"
    cfg.scene.sensors = tuple(sensors)

    term = cfg.events["reset_base"]
    z_lo, z_hi = term.params["pose_range"]["z"]
    assert z_lo == HOME_TRUNK_Z, (z_lo, HOME_TRUNK_Z)
    dz = NOBATT_HOME_TRUNK_Z - HOME_TRUNK_Z
    pose_range = {**term.params["pose_range"], "z": (z_lo + dz, z_hi + dz)}
    cfg.events["reset_base"] = replace(term, params={**term.params, "pose_range": pose_range})
    return cfg


def make_microduck_phase_walk_nobatt_env_cfg(
    play: bool = False,
    rough: bool = False,
    light_dr: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_phase_walk_env_cfg(play=play, rough=rough, light_dr=light_dr)
    swap_to_nobatt(cfg, light_dr=light_dr)

    # The no-battery robot's own reference table (baked about NOBATT_HOME_FRAME).
    for name in ("imitation", "contact_match"):
        cfg.rewards[name].params = {**cfg.rewards[name].params, "reference": "nobatt"}
    return cfg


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

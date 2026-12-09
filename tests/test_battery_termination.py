"""Walking tasks end the episode when the battery pack touches the ground.

Run 1 on the Feetech robot (2026-12-08) learned to sit on the pack (it hangs
102 mm below the trunk origin) and farm air_time with its feet. VelStand keeps
fallen/sitting states on purpose, so it must NOT carry the termination.
"""
import mjlab_microduck.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg

WALK = ["Mjlab-Velocity-Flat-MicroDuck", "Mjlab-Velocity-Flat-Backlash-MicroDuck"]
VELSTAND = ["Mjlab-VelStand-Flat-MicroDuck", "Mjlab-VelStand-Flat-Backlash-MicroDuck"]


def _sensor(cfg, name):
    return [s for s in cfg.scene.sensors if s.name == name]


def test_walk_tasks_terminate_on_battery_ground_contact():
    for t in WALK:
        for play in (False, True):
            cfg = load_env_cfg(t, play=play)
            term = cfg.terminations["battery_ground"]
            assert term.time_out is False, t
            (s,) = _sensor(cfg, term.params["sensor_name"])
            assert s.primary.pattern == r"^battery_collision$"
            assert s.secondary.pattern == "terrain"


def test_velstand_does_not_inherit_battery_termination():
    for t in VELSTAND:
        cfg = load_env_cfg(t)
        assert "battery_ground" not in cfg.terminations, t
        assert not _sensor(cfg, "battery_ground_contact"), t


def test_battery_geom_exists_in_walk_models():
    from pathlib import Path
    d = Path(__file__).resolve().parents[1] / "src/mjlab_microduck/robot/microduck"
    for f in ("robot_walk.xml", "robot_walk_backlash.xml"):
        assert 'name="battery_collision"' in (d / f).read_text(), f

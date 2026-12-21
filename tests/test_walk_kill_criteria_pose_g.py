"""walk_kill_criteria --robot nobatt_g (the pose-G walk) reads the same robot facts and limits as nobatt."""
import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def kc():
    spec = importlib.util.spec_from_file_location("walk_kill_criteria", ROOT / "scripts" / "walk_kill_criteria.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_pose_g_uses_the_robots_gate_inputs(kc):
    from mjlab_microduck import pretrain_gate as pg

    assert kc.gate_robot("nobatt_g") == kc.gate_robot("nobatt") == "nobatt"
    names = list(pg.load_inputs("nobatt").limits_rad)
    (a, na), (b, nb) = kc.limits_for("nobatt_g", names), kc.limits_for("nobatt", names)
    assert na == nb > 0 and (a == b).all()

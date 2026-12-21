"""The friction cone is the same in training and in the deployment sim (2026-12-21).

MuJoCo's default (pyramidal, impratio 1) let a standing sole creep 132 mm under a
steady 2 N sideways push in 10 s; elliptic with impratio 10: 3.7 mm. mjlab writes
SimulationCfg.mujoco.cone / impratio into model.opt, so every task must carry it,
and infer_policy.load_mujoco_with_feetech sets it after compiling the XML.
"""

import os
import sys

import mujoco
import pytest

import mjlab_microduck.tasks  # noqa: F401
from mjlab_microduck.robot import microduck_constants as mc

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

TASKS = ("Mjlab-Velocity-Flat-Backlash-MicroDuck-NoBatt", "Mjlab-Velocity-Flat-Backlash-MicroDuck-NoBatt-LightDR",
         "Mjlab-Stand-Flat-Backlash-MicroDuck-NoBatt", "Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-NoBatt",
         "Mjlab-GetUp-Flat-MicroDuck-NoBatt")


def test_constants():
    assert mc.CONTACT_CONE == "elliptic" and mc.CONTACT_IMPRATIO == 10.0


@pytest.mark.parametrize("task", TASKS)
def test_training_tasks_use_the_cone(task):
    from mjlab.tasks.registry import load_env_cfg

    for play in (False, True):
        sim = load_env_cfg(task, play=play).sim.mujoco
        assert sim.cone == mc.CONTACT_CONE and sim.impratio == mc.CONTACT_IMPRATIO


def test_deployment_sim_uses_the_cone():
    import infer_policy as ip

    xml = os.path.join(os.path.dirname(str(mc.MICRODUCK_WALK_NOBATT_XML)), "scene_walk_nobatt.xml")
    m, _, _, _ = ip.load_mujoco_with_feetech(xml, 0.005)
    assert m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC and m.opt.impratio == mc.CONTACT_IMPRATIO

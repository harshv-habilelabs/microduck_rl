"""The robot models (*_nobatt.xml, written by `cad/build_mjcf.py --no-battery`: the robot
is tethered, there is no pack), their robot cfgs and the phase-walk tasks."""

from pathlib import Path

import mujoco
import pytest
import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab_microduck.robot import microduck_constants as mc
from mjlab_microduck.tasks import microduck_phase_walk_nobatt_env_cfg as nb

ROBOT_DIR = Path(mc.__file__).resolve().parent / "microduck"
VARIANTS = ["robot_walk", "robot_walk_backlash", "robot_groundcontact",
            "robot_groundcontact_backlash", "robot_allcollisions", "robot_allcollisions_backlash"]
TASKS = {
    "Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-NoBatt": "phase_walk_nobatt",
    "Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-NoBatt-LightDR": "phase_walk_nobatt_lightdr",
}
HOLDER = "batteryholder_collision"


@pytest.mark.parametrize("v", VARIANTS)
def test_nothing_named_battery_except_the_holder(v):
    m = mujoco.MjModel.from_xml_path(str(ROBOT_DIR / f"{v}_nobatt.xml"))
    for objtype, n in ((mujoco.mjtObj.mjOBJ_GEOM, m.ngeom), (mujoco.mjtObj.mjOBJ_BODY, m.nbody),
                       (mujoco.mjtObj.mjOBJ_MESH, m.nmesh), (mujoco.mjtObj.mjOBJ_MATERIAL, m.nmat)):
        for i in range(n):
            name = mujoco.mj_id2name(m, objtype, i) or ""
            assert "battery" not in name or "batteryholder" in name, (v, name)
    txt = (ROBOT_DIR / f"{v}_nobatt.xml").read_text()
    assert "cad_battery\"" not in txt and "cad_battery.stl" not in txt and "battery_collision\"" not in txt


@pytest.mark.parametrize("v", VARIANTS)
def test_holder_collision_exists_and_collides(v):
    m = mujoco.MjModel.from_xml_path(str(ROBOT_DIR / f"{v}_nobatt.xml"))
    g = m.geom(HOLDER)
    assert m.body(m.geom_bodyid[g.id]).name == "trunk_base"
    assert m.geom_contype[g.id] or m.geom_conaffinity[g.id]
    if v.startswith("robot_walk"):  # a box standing in for the holder on the feet-only models
        assert m.geom_type[g.id] == mujoco.mjtGeom.mjGEOM_BOX


def test_home_is_mirrored_with_flat_feet():
    n = mc.NOBATT_HOME_FRAME.joint_pos
    assert n[r".*left_hip_pitch.*"] == mc.NOBATT_HOME_HIP_PITCH == -n[r".*right_hip_pitch.*"]
    assert n[r".*left_knee.*"] == mc.HOME_KNEE == -n[r".*right_knee.*"]
    # feet flat: left foot pitch = hip_pitch - knee + ankle = 0
    assert n[r".*left_ankle.*"] == mc.NOBATT_HOME_ANKLE == -n[r".*right_ankle.*"]
    assert n[r".*left_hip_pitch.*"] - n[r".*left_knee.*"] + n[r".*left_ankle.*"] == pytest.approx(0, abs=1e-4)


def test_robot_cfgs_share_one_actuator_set_and_home():
    plain = (mc.MICRODUCK_WALK_NOBATT_ROBOT_CFG, mc.MICRODUCK_STANDUP_NOBATT_ROBOT_CFG,
             mc.MICRODUCK_ALLCOLLISIONS_NOBATT_ROBOT_CFG)
    backlash = (mc.MICRODUCK_WALK_BACKLASH_NOBATT_ROBOT_CFG, mc.MICRODUCK_BACKLASH_NOBATT_ROBOT_CFG,
                mc.MICRODUCK_ALLCOLLISIONS_BACKLASH_NOBATT_ROBOT_CFG)
    for group, frame, acts in ((plain, mc.NOBATT_HOME_FRAME, mc.nobatt_actuator_groups),
                               (backlash, mc.NOBATT_BACKLASH_HOME_FRAME, mc.nobatt_backlash_actuator_groups)):
        for cfg in group:
            assert cfg.init_state is frame and "nobatt" in cfg.spec_fn.__name__
            assert tuple(cfg.articulation.actuators) == tuple(acts)
    legs = mc.MICRODUCK_WALK_BACKLASH_NOBATT_ROBOT_CFG.articulation.actuators[0]
    assert legs.vin_range == mc.NOBATT_VIN_RANGE and legs.vin_drop_gain_range == mc.NOBATT_VIN_DROP_GAIN_RANGE


def test_tasks_registered_with_their_own_experiments():
    from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg
    names = set(list_tasks())
    exps = set()
    for task, exp in TASKS.items():
        assert task in names
        assert load_rl_cfg(task).experiment_name == exp
        exps.add(exp)
        for play in (False, True):
            cfg = load_env_cfg(task, play=play)
            assert cfg.scene.entities["robot"].spec_fn is mc.get_walk_backlash_nobatt_spec
            (s,) = [s for s in cfg.scene.sensors if s.name == cfg.terminations["trunk_ground"].params["sensor_name"]]
            assert s.name == "trunk_ground_contact" and s.primary.pattern == r"^batteryholder_collision$"
            assert cfg.events["reset_base"].params["pose_range"]["z"][0] == mc.NOBATT_HOME_TRUNK_Z
            for k in ("imitation", "contact_match"):
                assert cfg.rewards[k].params.get("reference", "nobatt") == "nobatt"
    assert len(exps) == len(TASKS)


# ------------------------------------------------------ built env (slow, CPU)

def test_lightdr_env_builds_and_steps_on_the_nobatt_model():
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg("Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-NoBatt-LightDR")
    cfg.scene.num_envs = 4
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        m = env.sim.mj_model
        obs, _ = env.reset(seed=1)
        assert obs["actor"].shape == (4, 53)  # 51 + gait phase
        assert env.action_manager.total_action_dim == 14
        # the termination's sensor is on the holder geom of the no-battery model
        i = [k for k in range(m.nsensor) if m.sensor(k).name.startswith("trunk_ground_contact")]
        assert len(i) == 1 and m.sensor(i[0]).name.endswith(HOLDER + "_found")
        assert m.sensor_objid[i[0]] == m.geom("robot/" + HOLDER).id
        g = m.geom("robot/" + HOLDER).id
        assert m.geom_contype[g] and m.geom_conaffinity[g]
        assert m.body_subtreemass[m.body("robot/trunk_base").id] == pytest.approx(1.1200, abs=2e-3)   # calibrated to the weighed robot (build_mjcf MASS_CALIBRATION, 2026-12-18)
        dj = env.scene["robot"].data.default_joint_pos[0]
        names = list(env.scene["robot"].joint_names)
        assert float(dj[names.index("left_hip_pitch")]) == pytest.approx(mc.NOBATT_HOME_HIP_PITCH)
        for _ in range(5):
            obs, rew, term, *_ = env.step(torch.zeros(4, 14))
            assert torch.isfinite(obs["actor"]).all() and torch.isfinite(rew).all()
    finally:
        env.close()

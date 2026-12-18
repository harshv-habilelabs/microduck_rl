"""No-battery (tethered) robot: the *_nobatt.xml models written by
`cad/build_mjcf.py --no-battery`, their robot cfgs and the phase-walk NoBatt tasks."""

import difflib
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab_microduck.robot import microduck_constants as mc
from mjlab_microduck.tasks import microduck_phase_walk_nobatt_env_cfg as nb

ROBOT_DIR = Path(mc.__file__).resolve().parent / "microduck"
BATTERY_KG = 0.240  # cad/build_mjcf.py BATTERY_G
VARIANTS = ["robot_walk", "robot_walk_backlash", "robot_groundcontact",
            "robot_groundcontact_backlash", "robot_allcollisions", "robot_allcollisions_backlash"]
TASKS = {
    "Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-NoBatt": "phase_walk_nobatt",
    "Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-NoBatt-LightDR": "phase_walk_nobatt_lightdr",
}
HOLDER = "batteryholder_collision"


def _pair(v):
    return (mujoco.MjModel.from_xml_path(str(ROBOT_DIR / f"{v}.xml")),
            mujoco.MjModel.from_xml_path(str(ROBOT_DIR / f"{v}_nobatt.xml")))


@pytest.mark.parametrize("v", VARIANTS)
def test_mass_is_battery_twin_minus_pack(v):
    bat, nob = _pair(v)
    assert nob.body_subtreemass[1] == pytest.approx(bat.body_subtreemass[1] - BATTERY_KG, abs=1e-3)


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
def test_every_other_body_is_the_battery_twins(v):
    bat, nob = _pair(v)
    assert bat.nbody == nob.nbody and bat.njnt == nob.njnt and bat.nu == nob.nu
    trunk = bat.body("trunk_base").id
    for i in range(1, bat.nbody):
        assert bat.body(i).name == nob.body(i).name
        same = (np.array_equal(bat.body_mass[i], nob.body_mass[i])
                and np.array_equal(bat.body_inertia[i], nob.body_inertia[i])
                and np.array_equal(bat.body_ipos[i], nob.body_ipos[i]))
        assert same != (i == trunk), bat.body(i).name
    np.testing.assert_array_equal(bat.jnt_range, nob.jnt_range)
    np.testing.assert_array_equal(bat.body_pos, nob.body_pos)


@pytest.mark.parametrize("v", VARIANTS)
def test_text_diff_is_only_the_pack(v):
    """Line diff vs the battery twin: header note, trunk inertial, pack geoms /
    mesh / material out, holder box in (walk models only)."""
    a = (ROBOT_DIR / f"{v}.xml").read_text().splitlines()
    b = (ROBOT_DIR / f"{v}_nobatt.xml").read_text().splitlines()
    d = [x for x in difflib.unified_diff(a, b, lineterm="", n=0) if x[:1] in "+-" and x[:3] not in ("+++", "---")]
    removed = [x[1:].strip() for x in d if x[0] == "-"]
    added = [x[1:].strip() for x in d if x[0] == "+"]
    assert len([x for x in removed if x.startswith("<inertial")]) == 1
    assert all(x.startswith("<inertial") or "cad_battery" in x or 'name="battery_collision"' in x for x in removed), removed
    walk = v.startswith("robot_walk")
    holder = [x for x in added if f'name="{HOLDER}"' in x]
    assert len(holder) == (1 if walk else 0)
    assert all(x.startswith("<inertial") or "NO-BATTERY" in x or "Floor detector" in x or x in holder
               for x in added), added


@pytest.mark.parametrize("v", VARIANTS)
def test_holder_collision_exists_and_collides(v):
    m = mujoco.MjModel.from_xml_path(str(ROBOT_DIR / f"{v}_nobatt.xml"))
    g = m.geom(HOLDER)
    assert m.body(m.geom_bodyid[g.id]).name == "trunk_base"
    assert m.geom_contype[g.id] or m.geom_conaffinity[g.id]
    if v.startswith("robot_walk"):  # battery_collision's box stand-in, same contype/conaffinity
        bat = mujoco.MjModel.from_xml_path(str(ROBOT_DIR / f"{v}.xml"))
        b = bat.geom("battery_collision")
        assert m.geom_type[g.id] == mujoco.mjtGeom.mjGEOM_BOX
        assert (m.geom_contype[g.id], m.geom_conaffinity[g.id], m.geom_group[g.id]) == \
               (bat.geom_contype[b.id], bat.geom_conaffinity[b.id], bat.geom_group[b.id])


def test_nobatt_home_differs_only_in_hip_pitch_and_ankle():
    h, n = mc.HOME_FRAME.joint_pos, mc.NOBATT_HOME_FRAME.joint_pos
    assert list(h) == list(n)
    changed = {k for k in h if h[k] != n[k]}
    assert changed == {r".*left_hip_pitch.*", r".*right_hip_pitch.*", r".*left_ankle.*", r".*right_ankle.*"}
    assert n[r".*left_hip_pitch.*"] == mc.NOBATT_HOME_HIP_PITCH == -n[r".*right_hip_pitch.*"]
    # feet flat: left foot pitch = hip_pitch - knee + ankle = 0 (same knee as HOME_FRAME)
    assert n[r".*left_ankle.*"] == mc.NOBATT_HOME_ANKLE == -n[r".*right_ankle.*"]
    assert n[r".*left_hip_pitch.*"] - n[r".*left_knee.*"] + n[r".*left_ankle.*"] == pytest.approx(0, abs=1e-4)


def test_nobatt_robot_cfgs_mirror_the_battery_ones():
    pairs = ((mc.MICRODUCK_WALK_ROBOT_CFG, mc.MICRODUCK_WALK_NOBATT_ROBOT_CFG),
             (mc.MICRODUCK_WALK_BACKLASH_ROBOT_CFG, mc.MICRODUCK_WALK_BACKLASH_NOBATT_ROBOT_CFG),
             (mc.MICRODUCK_STANDUP_ROBOT_CFG, mc.MICRODUCK_STANDUP_NOBATT_ROBOT_CFG),
             (mc.MICRODUCK_BACKLASH_ROBOT_CFG, mc.MICRODUCK_BACKLASH_NOBATT_ROBOT_CFG),
             (mc.MICRODUCK_ALLCOLLISIONS_ROBOT_CFG, mc.MICRODUCK_ALLCOLLISIONS_NOBATT_ROBOT_CFG),
             (mc.MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG, mc.MICRODUCK_ALLCOLLISIONS_BACKLASH_NOBATT_ROBOT_CFG))
    for bat, nob in pairs:
        assert nob.collisions == bat.collisions
        assert nob.articulation.soft_joint_pos_limit_factor == bat.articulation.soft_joint_pos_limit_factor
        assert [type(a) for a in nob.articulation.actuators] == [type(a) for a in bat.articulation.actuators]
        # same actuators; the battery tasks' supply values until the tether is measured
        assert nob.articulation.actuators == bat.articulation.actuators
        backlash = bat.init_state is mc.BACKLASH_HOME_FRAME
        assert nob.init_state is (mc.NOBATT_BACKLASH_HOME_FRAME if backlash else mc.NOBATT_HOME_FRAME)
        assert "nobatt" in nob.spec_fn.__name__ and nob.spec_fn.__name__.replace("_nobatt", "") == bat.spec_fn.__name__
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
            (s,) = [s for s in cfg.scene.sensors if s.name == cfg.terminations["battery_ground"].params["sensor_name"]]
            assert s.primary.pattern == r"^batteryholder_collision$"
    assert load_rl_cfg("Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-LightDR").experiment_name not in exps
    # the battery tasks keep the battery model and the pack detector
    for task in ("Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase", "Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-LightDR"):
        cfg = load_env_cfg(task)
        assert cfg.scene.entities["robot"].spec_fn is mc.get_walk_backlash_spec
        (s,) = [s for s in cfg.scene.sensors if s.name == "battery_ground_contact"]
        assert s.primary.pattern == r"^battery_collision$"
        assert cfg.events["reset_base"].params["pose_range"]["z"][0] == mc.HOME_TRUNK_Z


def test_nobatt_differs_from_battery_task_only_in_robot_sensor_spawn_z_and_reference():
    from mjlab.tasks.registry import load_env_cfg
    for suffix in ("", "-LightDR"):
        bat = load_env_cfg("Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase" + suffix)
        nob = load_env_cfg("Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-NoBatt" + suffix)
        assert set(bat.events) == set(nob.events) and set(bat.rewards) == set(nob.rewards)
        assert set(bat.terminations) == set(nob.terminations)
        for k in bat.events:
            if k != "reset_base":
                assert bat.events[k] == nob.events[k], k
        for k in bat.rewards:
            if k in ("imitation", "contact_match"):  # the robot's own reference table, nothing else
                assert bat.rewards[k].params.get("reference", "battery") == "battery"
                assert nob.rewards[k].params["reference"] == "nobatt"
                assert replace(nob.rewards[k], params={**nob.rewards[k].params, "reference": "battery"}) == \
                    replace(bat.rewards[k], params={**bat.rewards[k].params, "reference": "battery"}), k
                continue
            assert bat.rewards[k] == nob.rewards[k], k
        assert bat.observations == nob.observations and bat.commands == nob.commands
        zb, zn = (c.events["reset_base"].params["pose_range"]["z"] for c in (bat, nob))
        dz = mc.NOBATT_HOME_TRUNK_Z - mc.HOME_TRUNK_Z
        assert zn == pytest.approx((zb[0] + dz, zb[1] + dz))
        assert [s.name for s in bat.scene.sensors] == [s.name for s in nob.scene.sensors]
        bat_act = bat.scene.entities["robot"].articulation.actuators
        nob_act = nob.scene.entities["robot"].articulation.actuators
        assert bat_act == nob_act  # LightDR narrows the same supply ranges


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
        assert obs["actor"].shape == (4, 63)  # as the battery phase-walk task (61 + phase)
        assert env.action_manager.total_action_dim == 14
        # the termination's sensor is on the holder geom of the no-battery model
        i = [k for k in range(m.nsensor) if m.sensor(k).name.startswith("battery_ground_contact")]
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

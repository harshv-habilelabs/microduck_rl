"""Head pose commands stay inside the CAD collision-free (neck_pitch, head_pitch) map.

On the CAD-built robot the old ±1.10 rad command boxes for neck_pitch and
head_pitch include poses where the head hits the body. cad/head_pose_map.py
measures, for each neck angle, the head_pitch interval that is clear for every
head_yaw/head_roll; the command sampler keeps samples inside it.
"""
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg
from mjlab_microduck.tasks import mdp as M

ROOT = Path(__file__).resolve().parents[1]
MAP = ROOT / "cad/head_pose_map.json"
HOME = (0.3491, 0.3491)


def _term(tmp_map, ranges):
    """A UniformPoseCommand without an env: only what _constrain_pair uses."""
    t = object.__new__(M.UniformPoseCommand)
    t.cfg = M.UniformPoseCommandCfg(
        resampling_time_range=(1.0, 1.0), ranges=ranges,
        pair_map=M.PairMapCfg(path=str(tmp_map), home=HOME))
    m = M.load_head_pose_map(str(tmp_map))
    f = lambda k: torch.tensor(m[k], dtype=torch.float32)
    t._pair = (f("neck_pitch"), f("head_pitch_lo"), f("head_pitch_hi"))
    t._command = torch.zeros(4000, len(ranges))
    return t


def _free(m, qn):
    return (np.interp(qn, m["neck_pitch"], m["head_pitch_lo"]),
            np.interp(qn, m["neck_pitch"], m["head_pitch_hi"]))


def test_sampler_keeps_pairs_inside_a_synthetic_map(tmp_path, monkeypatch):
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"neck_pitch": [-1.0, 0.3491, 1.0],
                             "head_pitch_lo": [0.0, -0.5, 0.3],
                             "head_pitch_hi": [1.2, 1.2, 0.5]}))
    ranges = ((-1.5, 1.5), (-1.1, 1.1), (-1.4, 1.4), (-0.3, 0.3))
    t = _term(p, ranges)
    monkeypatch.setattr(M.UniformPoseCommand, "device", property(lambda s: "cpu"), raising=False)
    ids = torch.arange(4000)
    for i, (lo, hi) in enumerate(ranges):
        t._command[:, i].uniform_(lo, hi)
    yaw_before = t._command[:, 2].clone()
    t._constrain_pair(ids)
    m = json.loads(p.read_text())
    qn = (t._command[:, 0] + HOME[0]).numpy()
    qh = (t._command[:, 1] + HOME[1]).numpy()
    lo, hi = _free(m, qn)
    assert qn.min() >= -1.0 - 1e-6 and qn.max() <= 1.0 + 1e-6
    assert np.all(qh >= lo - 1e-5) and np.all(qh <= hi + 1e-5)
    assert torch.equal(t._command[:, 2], yaw_before)          # other dims untouched
    # where the free interval and the curriculum range overlap, samples stay in the range
    d = t._command[:, 1].numpy()
    assert np.all((d >= -1.1 - 1e-5) & (d <= 1.1 + 1e-5))


def test_real_map_is_valid_and_contains_home():
    m = M.load_head_pose_map(str(MAP))
    lo, hi = _free(m, HOME[0])
    assert lo <= HOME[1] <= hi, "HOME (and the zero command) must be collision-free"
    model = mujoco.MjModel.from_xml_path(str(ROOT / "src/mjlab_microduck/robot/microduck/robot_walk.xml"))
    nl = model.jnt_range[model.joint("neck_pitch").id]
    hl = model.jnt_range[model.joint("head_pitch").id]
    assert m["neck_pitch"][0] >= nl[0] - 1e-4 and m["neck_pitch"][-1] <= nl[1] + 1e-4
    assert min(m["head_pitch_lo"]) >= hl[0] - 1e-4 and max(m["head_pitch_hi"]) <= hl[1] + 1e-4


@pytest.mark.parametrize("task", ["Mjlab-Velocity-Flat-MicroDuck",
                                  "Mjlab-Velocity-Flat-Backlash-MicroDuck"])
def test_walk_head_command_uses_the_map(task):
    for play in (False, True):
        c = load_env_cfg(task, play=play).commands["head_pose"]
        assert c.pair_map is not None and c.pair_map.dims == (0, 1)
        assert Path(c.pair_map.path) == Path("cad/head_pose_map.json")
        assert c.pair_map.home == HOME

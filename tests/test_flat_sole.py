"""The feet collide through a flat sole (cad/build_mjcf.py FOOT_SOLE_CUT_MM, 2026-12-20).

The CAD "Foot Trial" sole is faceted and rolled ~3 deg; its raw hull stood on the inner
edge (lowest 0.5 mm: 56 % of the sole's length, 2 % of its width). With the robot upright
at HOME, the lowest 0.5 mm of each foot collision must span at least half the sole's
length AND width (the measure of pretrain_gate.sole_contact_spans), on every model.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from mjlab_microduck.robot import microduck_constants as mc

RD = Path(mc.__file__).parent / "microduck"
MODELS = [f"robot_{f}{b}{n}.xml" for f in ("walk", "groundcontact", "allcollisions")
          for b in ("", "_backlash") for n in ("", "_nobatt")]
BAND_M, SPAN = 0.0005, 0.5


def _spans(xml, hip, z_expected):
    m = mujoco.MjModel.from_xml_path(str(RD / xml))
    d = mujoco.MjData(m)
    for s, sg in (("left", 1), ("right", -1)):
        for j, v in (("hip_pitch", hip), ("knee", mc.HOME_KNEE), ("ankle", round(mc.HOME_KNEE - hip, 4))):
            d.qpos[m.jnt_qposadr[m.joint(f"{s}_{j}").id]] = sg * v
    mujoco.mj_forward(m, d)
    out, lows = {}, []
    for s in ("left", "right"):
        g = m.geom(f"{s}_foot_collision").id
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        w = d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T
        z = w[:, 2] - w[:, 2].min()
        sole, patch = w[z < 0.004], w[z < BAND_M]
        out[s] = (np.ptp(patch[:, 0]) / np.ptp(sole[:, 0]), np.ptp(patch[:, 1]) / np.ptp(sole[:, 1]))
        lows.append(w[:, 2].min() - d.xpos[m.body("trunk_base").id, 2])
    # trunk origin above the lowest sole point at HOME = the HOME trunk height
    assert abs(-min(lows) - z_expected) < 2e-4, (xml, -min(lows), z_expected)
    return out


@pytest.mark.parametrize("xml", MODELS)
def test_sole_is_flat_at_home(xml):
    nobatt = xml.endswith("_nobatt.xml")
    hip = mc.NOBATT_HOME_HIP_PITCH if nobatt else mc.HOME_HIP_PITCH
    z = mc.NOBATT_HOME_TRUNK_Z if nobatt else mc.HOME_TRUNK_Z
    for side, (sx, sy) in _spans(xml, hip, z).items():
        assert sx >= SPAN and sy >= SPAN, f"{xml} {side}: lowest 0.5 mm spans {sx:.0%} x {sy:.0%} of the sole"

"""Diagnostic only: swap the sim's foot collision hulls for flat boxes (fitting/diagnosis sim, NOT the
generator, NOT training).

The generated model's foot collision is the convex hull of the CAD foot mesh. At HOME (standing,
deployment sim) each hull touches the floor on its inner edge only: the outer edge of the sole sits
~2 mm higher (the sole is rolled ~2-4 deg about x at HOME), and along that inner edge the hull has a
~0.7 mm crown at x ~ +11 mm (heel point x -5 mm, toe x +32 mm). The CoM is at x ~ +14 mm, so in pitch
the robot rocks on that crown, 2-3 mm behind the CoM, until the heel touches (~2.5 deg). The real robot
stands flat on its soles and tips ~7 deg back / ~8 deg forward.

`flat_foot_hook(home_q)` returns a spec hook (for servo_replay_fit.Replay(spec_hook=...)) that replaces
each `<side>_foot_collision` with a box: the sole's x/y extent (vertices within 3 mm of the lowest point,
measured with the robot standing at HOME), 4 mm thick, bottom face level with the floor at that pose.
"""

from __future__ import annotations

import numpy as np
import mujoco

_CACHE = {}


def sole_boxes(standing_cls, home_q, params=None):
    """{geom_name: (body_name, pos_b, quat_b, half_size)} from a settled default-foot sim."""
    key = tuple(np.round(home_q, 5))
    if key in _CACHE:
        return _CACHE[key]
    S = standing_cls(params or {"delay_ms": 20.0, "kp": 32.0})
    S.reset(home_q, settle=2.0)
    m, d = S.rp.model, S.rp.data
    out = {}
    for g in S.feet:
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        Rg = d.geom_xmat[g].reshape(3, 3)
        w = d.geom_xpos[g] + v @ Rg.T
        zmin = w[:, 2].min()
        sole = w[w[:, 2] < zmin + 0.003]
        # yaw of the trunk; box axes = trunk yaw frame, level
        Rt = d.xmat[S.trunk].reshape(3, 3)
        yaw = np.arctan2(Rt[1, 0], Rt[0, 0])
        Ry = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        loc = sole @ Ry  # coordinates in the yaw frame
        lo, hi = loc[:, :2].min(0), loc[:, :2].max(0)
        h = 0.002
        c_loc = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, zmin + h])
        c = Ry @ c_loc
        b = m.geom_bodyid[g]
        Rb, pb = d.xmat[b].reshape(3, 3), d.xpos[b]
        pos_b = Rb.T @ (c - pb)
        Rbox_b = Rb.T @ Ry
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, Rbox_b.flatten())
        out[m.geom(g).name] = (m.body(b).name, pos_b, q, np.array([(hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2, h]))
    _CACHE[key] = out
    return out


def flat_foot_hook(boxes):
    def hook(spec):
        for name, (_, pos, quat, size) in boxes.items():
            g = spec.geom(name)
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.meshname = ""
            g.size = size
            g.pos = pos
            g.quat = quat
    return hook

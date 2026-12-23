#!/usr/bin/env python
"""Feetech SCS0009 and its three output attachments, from the vendor model.

Input: the user's "Feetech motor and gears.stl" (one STL, mm: the servo with
its shaft along +x, and beside it a disc, a one-sided horn and a two-sided
horn). Output, next to this file, everything in the servo frame that
cad/head/design_head.py uses (design_head.SC):

    servo +y   from the shaft face toward the case bottom (shaft along -y)
    spline     axis at x 0, z -5.7; tip at y -27.0
    case       x +-6.05, y -24.1..1.5, z +-11.65 (ears z +-16.4)

  scs0009_visual.stl       the vendor mesh as it is (not watertight)
  scs0009.stl              watertight solid of it (0.2 mm voxel fill), for
                           mass, collision and the booleans
  horn_double[_visual].stl two-sided horn, arms along servo +-z
  horn_single[_visual].stl one-sided horn, arm toward servo -z
  horn_disc[_visual].stl   18 mm disc
Each attachment sits on the spline as fitted: its socket face 0.25 mm off
the case (servo y -24.35), the 3 mm socket over the 2.65 mm of spline.

Measured off the mesh (2026-12-09): shaft 4.0 mm across, 2.95 mm proud of
the case; two-sided horn hub 5.8 x 4.3 mm, arms 5.7 wide x 1.5 thick, 34.5
mm tip to tip, 4 holes a side (first one 7 mm from the axis); disc 18 x 3.5.

The STL came from outside the repo: run this with `python -I`, on a copy.

    python -I cad/head/feetech/extract_feetech.py <copy of the vendor STL>
"""
from __future__ import annotations

import sys
from pathlib import Path

import manifold3d as mf
import numpy as np
import trimesh

OUT = Path(__file__).resolve().parent
# vendor frame: shaft +x, axis (y, z) = (-2.842, 274.229), spline tip x 33.71
AX_Y, AX_Z, TIP_X = -2.842, 274.229, 33.71
R_SERVO = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)     # vendor -> servo, det +1
# attachments: hub axis along vendor +z; (x, y) of the axis, z of the socket face
HUB = {"horn_double": (108.656, 0.0, 262.47), "horn_single": (108.656, 0.0, 257.29),
       "horn_disc": (65.912, -9.687, 256.53)}
SEAT_Y = -24.35


def solidify(m, pitch):
    vg = m.voxelized(pitch).fill()
    s = vg.marching_cubes
    s.apply_transform(vg.transform)
    s = trimesh.Trimesh(s.vertices, s.faces, process=True)
    trimesh.repair.fix_normals(s)
    mm = mf.Manifold(mf.Mesh(vert_properties=np.asarray(s.vertices, np.float32),
                             tri_verts=np.asarray(s.faces, np.uint32))).simplify(pitch * 0.25)
    g = mm.to_mesh()
    s = trimesh.Trimesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts), process=True)
    assert s.is_watertight, "voxel solid not watertight"
    return s


def main(src):
    t = trimesh.load(src)
    cs = t.split(only_watertight=False)
    servo = trimesh.util.concatenate([c for c in cs if c.bounds[1][0] < 34.0])
    att = [c for c in cs if c.bounds[0][0] > 50.0]
    disc = [c for c in att if c.extents[0] > 17 and c.extents[1] > 17]
    rest = [c for c in att if not any(c is d for d in disc)]
    parts = {"horn_single": [c for c in rest if c.bounds[0][2] < 255.0],
             "horn_double": [c for c in rest if c.bounds[0][2] >= 255.0], "horn_disc": disc}
    v = (servo.vertices - (TIP_X, AX_Y, AX_Z)) @ R_SERVO.T + (0.0, -27.0, -5.7)
    out = {"scs0009": trimesh.Trimesh(v, servo.faces, process=False)}
    for k, cl in parts.items():
        m = trimesh.util.concatenate(cl)
        cx, cy, fz = HUB[k]
        d = m.vertices - (cx, cy, fz)              # socket face at z 0, horn toward -z
        out[k] = trimesh.Trimesh(np.column_stack([-d[:, 1], SEAT_Y + d[:, 2], -5.7 + d[:, 0]]),
                                 m.faces, process=False)
    for k, m in out.items():
        m.export(OUT / f"{k}_visual.stl")
        s = solidify(m, 0.2 if k == "scs0009" else 0.1)
        s.export(OUT / f"{k}.stl")
        print(f"{k:12s} visual {len(m.faces):6d} f  solid {len(s.faces):5d} f {s.volume:7.1f} mm3  "
              f"bbox {np.round(s.bounds, 2).tolist()}")


if __name__ == "__main__":
    main(sys.argv[1])

#!/usr/bin/env python3
"""Second stage of the model generator: put the ROBOT's measurements on the CAD model.

`cad/build_mjcf.py` writes robot_*_nobatt.xml from the CAD (geometry, part masses) and
calls `apply()` on each. This stage changes only what was measured on the robot on
2026-12-20 (docs/handoff_v5_model_20261220.md, model "v5b"; every number is in
robot/robot_facts_nobatt.json):

1. SOLE. The foot's collision mesh becomes the convex hull of the CAD foot with the
   fore-aft relief of the sole removed where it is under SOLE_FLATTEN_BELOW_MM
   (each vertex moved down by the lowest CAD height at its x). Only the lowest
   SOLE_BAND_MM of the foot are kept: a hull of the whole foot touches the floor with
   the toe cap when the robot leans, and the forward tip then comes 2 deg late. The lateral shape of
   the CAD sole is kept (the outer edge stays ~2.2 mm above the inner rail).
   Replaces the flat cut of build_mjcf.FOOT_SOLE_CUT_MM. Why: on the raw CAD rocker
   the sim's fore-aft tip window is 9 deg wide, with the 2.5 mm flat cut 21 deg; the
   robot's is 14 deg. With this sole the sim's is 16.5 deg, its centre within 0.75 deg
   of the robot's at every neck angle (scripts/robot_regression.py). A flatten
   threshold of 0.5 or 0.3 mm gives 10 deg and a shifted centre.
   (The robot session's scratch model put 51 one-mm spheres per foot on the same
   surface. With the 2026-12-20 servo refit that model's window is the right width
   but 1.25 deg too far forward. The hull keeps the geom name every sensor, friction
   and randomisation term uses.)
2. TRUNK CoM SHIFT, PROVISIONAL. The total CoM is measured by the tip windows; the
   CAD model is TOTAL_COM_SHIFT_MM behind it. The whole difference is put on
   trunk_base as a CoM shift along trunk +x. Label, verbatim: "total CoM measured by
   tip windows 2026-12-20; attribution to trunk assumed". It is known to be
   NON-PHYSICAL: the trunk CoM lands at about +67.5 mm, outside the trunk shell
   (-61.8 to +41.2 mm). Every task randomises the trunk CoM x by at least +-13 mm.

Run on its own (the *_nobatt.xml must be the CAD stage's output, not already measured):

    python -I cad/measured_model.py            # all four *_nobatt.xml
"""

from __future__ import annotations

import json
import math
import re
import struct
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROBOT_DIR = HERE.parent / "src" / "mjlab_microduck" / "robot" / "microduck"
MARK = "MEASURED MODEL v5b"

# --- measured on the robot, 2026-12-20 (robot_facts_nobatt.json: measured_model) -----
TOTAL_COM_SHIFT_MM = 14.0     # total CoM: least-squares fit to the robot's 12 tip points in two poses (friend 2026-12-20 + G 2026-12-21, elliptic contact), RMS 2.07 deg, refitted 2026-12-22 on the part-mass rebuild (ST3215 55 g, slicer x 36/46, one fastener line, head not forced); was 12.8 (RMS 1.56) on the calibrated masses. Becomes a randomised range in training
TRUNK_SHIFT_LABEL = "total CoM measured by tip windows 2026-12-20; attribution to trunk assumed"
SOLE_FLATTEN_BELOW_MM = 1.0   # fore-aft relief below this is removed
SOLE_BAND_MM = 6.0            # the sole = the CAD foot within this height of its lowest point
# Where the real foot pivots, inside the CAD sole's ends (FITTED 2026-12-22): the sole's contact
# edges are moved in along the foot by these, at the toe and the heel. Least-squares fit to the
# robot's 13 balance points (the 12 ankle tip points, friend 2026-12-20 + pose G 2026-12-21, and the
# neck-only forward tip from G, -47 deg, robot_logs/char_20261222_105206): tip RMS 0.93 deg (4.01
# with the full CAD sole), neck tip -47 (was -60), every window 13.5-16 deg (robot 14-16; was 17-19).
# Of sole edges, CoM height, fore-aft shift and head moment, alone or in pairs, the sole edges fit
# best (toe alone 1.25; CoM height alone 4.05; head moment within 17-22 g.m 3.74; fore-aft 2.25).
# Fit: side-session-notes model_rev_20261222/fit13. Cause not established.
SOLE_TOE_INSET_MM = 6.0
SOLE_HEEL_INSET_MM = 4.0
SOLE_MESH = "cad/cad_foot_{side}_sole_measured.stl"

VARIANTS = [f"robot_{f}{b}_nobatt.xml" for f in ("walk", "allcollisions") for b in ("", "_backlash")]


def _write_stl(path: Path, T: np.ndarray):
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(ln > 0, n / np.maximum(ln, 1e-30), 0.0)
    rec = np.zeros(len(T), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, T
    with open(path, "wb") as f:
        f.write(b"cad/measured_model.py".ljust(80, b" "))
        f.write(struct.pack("<I", len(T)))
        f.write(rec.tobytes())


def _subtree(m, root):
    out = [root]
    for i in range(m.nbody):
        if i != root and m.body_parentid[i] in out:
            out.append(i)
    return out


def _pose(m, d):
    """Joint zero, trunk at the origin."""
    mujoco.mj_resetData(m, d)
    d.qpos[:3] = 0
    d.qpos[3:7] = [1, 0, 0, 0]
    mujoco.mj_forward(m, d)


def sole_mesh(m, d, side: str):
    """(hull triangles in the foot body frame [m], flat span along foot x [mm])."""
    from scipy.spatial import ConvexHull

    g = m.geom(f"{side}_foot_collision").id
    fb = m.geom_bodyid[g]
    (k,) = [k for k in range(m.ngeom) if m.geom_bodyid[k] == fb and m.geom_contype[k] == 0
            and m.geom_type[k] == mujoco.mjtGeom.mjGEOM_MESH]            # the CAD (visual) foot
    mid = m.geom_dataid[k]
    V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
    Rb = d.xmat[fb].reshape(3, 3)
    W = (d.geom_xmat[k].reshape(3, 3) @ V.T).T + d.geom_xpos[k]
    Vb = (Rb.T @ (W - d.xpos[fb]).T).T                                   # foot body frame
    down, fx = Rb.T @ np.array([0, 0, -1.0]), Rb.T @ np.array([1.0, 0, 0])   # feet are flat at joint zero
    x, height = Vb @ fx, (Vb @ down).max() - Vb @ down                   # height above the lowest point
    bins = np.arange(x.min(), x.max() + 1e-3, 0.001)
    rel = np.array([height[(x >= b - 0.001) & (x < b + 0.002)].min() if ((x >= b - 0.001) & (x < b + 0.002)).any()
                    else np.nan for b in bins])
    ok = np.isfinite(rel)
    rel = np.interp(bins, bins[ok], rel[ok])                             # lowest CAD height per mm of x
    r = np.interp(x, bins, rel)
    flat = r < SOLE_FLATTEN_BELOW_MM / 1000.0
    span = bins[rel < SOLE_FLATTEN_BELOW_MM / 1000.0]
    P = (Vb + np.outer(np.where(flat, r, 0.0), down))[height < SOLE_BAND_MM / 1000.0]
    P = P[ConvexHull(P).vertices]                                        # the contact edges: in from the CAD ends
    xp = P @ fx
    P = P + np.outer(np.clip(xp, xp.min() + SOLE_HEEL_INSET_MM / 1000.0, xp.max() - SOLE_TOE_INSET_MM / 1000.0) - xp, fx)
    H = ConvexHull(P)
    T = P[H.simplices]
    c = P[H.vertices].mean(0)
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    bad = np.einsum("ij,ij->i", n, T[:, 0] - c) < 0
    T[bad] = T[bad][:, [0, 2, 1]]
    return T, (round(span.min() * 1000, 1), round(span.max() * 1000, 1))


def _fmt(v):
    return " ".join(f"{x:.7g}" for x in np.atleast_1d(v))


def _set_inertial(text: str, body: str, pos, mass: float, scale: float) -> str:
    pat = re.compile(r'(<body name="%s"[^>]*>.*?<inertial )pos="([^"]+)" mass="([^"]+)" fullinertia="([^"]+)"' % body, re.S)
    mo = pat.search(text)
    assert mo, body
    full = np.array([float(x) for x in mo.group(4).split()]) * scale
    return text[:mo.start()] + f'{mo.group(1)}pos="{_fmt(pos)}" mass="{mass:.7g}" fullinertia="{_fmt(full)}"' + text[mo.end():]


def apply(xml: Path) -> dict:
    """Apply the measurements to one CAD-stage *_nobatt.xml, in place. Returns a report."""
    text = xml.read_text()
    if MARK in text:
        raise SystemExit(f"{xml.name}: already carries '{MARK}'; regenerate it from the CAD first")
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    rep = {"file": xml.name}

    # 1 sole
    _pose(m, d)
    for side in ("left", "right"):
        T, span = sole_mesh(m, d, side)
        _write_stl(xml.parent / "assets" / SOLE_MESH.format(side=side), T)
        old = f'<mesh name="cad_foot_{side}_hull" file="cad/cad_foot_{side}_sole.stl" />'
        assert old in text, old
        text = text.replace(old, f'<mesh name="cad_foot_{side}_hull" file="{SOLE_MESH.format(side=side)}" />')
        rep[f"{side}_flat_span_foot_x_mm"] = span

    # 2 trunk: carries the whole total-CoM difference (mass unchanged)
    t = m.body("trunk_base").id
    tm = m.body_mass[t]
    total = m.body_mass[1:].sum()
    shift = TOTAL_COM_SHIFT_MM / 1000.0 * total / tm
    ipos = m.body_ipos[t] + d.xmat[t].reshape(3, 3).T @ np.array([shift, 0, 0])
    text = _set_inertial(text, "trunk_base", ipos, tm, 1.0)
    rep.update(trunk_base_g=round(tm * 1000, 1),
               trunk_ipos_x_mm=[round(m.body_ipos[t][0] * 1000, 2), round(ipos[0] * 1000, 2)],
               trunk_shift_label=TRUNK_SHIFT_LABEL)

    note = (f"<!-- {MARK} (cad/measured_model.py): sole = CAD footprint with fore-aft relief under "
            f"{SOLE_FLATTEN_BELOW_MM:g} mm flattened, contact edges {SOLE_TOE_INSET_MM:g} mm in at the toe and "
            f"{SOLE_HEEL_INSET_MM:g} mm at the heel (fitted); trunk CoM shift = "
            f"{TRUNK_SHIFT_LABEL} (PROVISIONAL, non-physical: outside the trunk shell). -->\n")
    text = text.replace('<mujoco model="microduck">', note + '<mujoco model="microduck">', 1)
    xml.write_text(text)

    m2 = mujoco.MjModel.from_xml_path(str(xml))
    d2 = mujoco.MjData(m2)
    _pose(m2, d2)
    neck = m2.body("neck").id
    head = [i for i in _subtree(m2, neck) if i != neck]
    rep.update(total_g=round(m2.body_mass[1:].sum() * 1000, 1),
               head_past_neck_link_g=round(m2.body_mass[head].sum() * 1000, 1))
    return rep


def main() -> int:
    for v in VARIANTS:
        print(json.dumps(apply(ROBOT_DIR / v)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

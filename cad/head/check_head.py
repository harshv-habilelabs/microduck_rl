#!/usr/bin/env python
"""Checks on the head design (cad/head/stl), before it goes into the sim.

  1. fit      parts fixed in the head (jaw_soft) sit inside the shell's hull
              and no deeper than FIT_DEEP mm in its walls
  2. motion   nothing fixed in the head touches the parts that move inside or
              under it (yaw stage, pod, neck arm) anywhere in the head-joint
              box HEAD_BOX: depth > DEEP mm over > AREA mm2 is a hit
  3. budget   mass above head_pitch x CoM distance from its axis, against the
              SCS0009 limit in docs/head_spec.md (4.9 g.m)

    python -I cad/head/check_head.py
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
D = HERE / "stl"
PIT, DEEP, AREA, FIT_DEEP, DENS = 0.4, 0.5, 2.0, 0.8, 4.0
# Head-joint box the head must move through freely (deg). Command curriculum:
# head_pitch HOME(+20) +-63, head_yaw +-80, head_roll +-17.8.
HEAD_BOX = {"head_pitch": (-45, 85), "head_yaw": (-90, 90), "head_roll": (-20, 20)}
import build_mjcf as _bm  # noqa: E402  masses of bought parts: one table, in the generator
LUMP_G = {"scs0009": _bm.SCS0009_G, **_bm.LUMP_G}
# parts built to bolt or glue onto the shell (they meet its walls by design)
ATTACHED = ("roll_bulkhead", "jaw_servo_mount", "jaw_pin_post", "jaw_horn")
# a servo and the part that holds it (voxel fill closes the mount's opening),
# and the jaw horn on its spline and in the jaw cheek's hub pocket
MOUNTED = [{"head_roll_servo", "roll_bulkhead"}, {"jaw_servo", "jaw_servo_mount"}, {"jaw_servo", "jaw_horn"}]
# a horn is pressed onto its own servo's spline
HORN_OF = {"head_pitch_horn": "head_pitch_servo", "head_yaw_horn": "head_yaw_servo", "head_roll_horn": "head_roll_servo"}
BUDGET_GM = 4.9

J = json.loads((D / "head_design.json").read_text())
A = {k: np.array(v) for k, v in J["anchors"].items()}
AX = {"head_pitch": np.array([0, 1.0, 0]), "head_yaw": np.array([0, 0, 1.0]), "head_roll": np.array([-1.0, 0, 0])}
CHAIN = ["neck", "neck_pitch", "yaw_roll_motion", "jaw_soft"]
JOINT_OF = {"neck_pitch": "head_pitch", "yaw_roll_motion": "head_yaw", "jaw_soft": "head_roll"}


def rot(axis, deg):
    a = np.radians(deg); k = axis / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def pose(q):
    """Body -> neck-frame transforms (R, t) for joint angles q (deg); CAD pose
    coordinates, neck fixed."""
    T = {"neck": (np.eye(3), np.zeros(3))}
    R, t = np.eye(3), np.zeros(3)
    for b in CHAIN[1:]:
        j = JOINT_OF[b]
        Rj = rot(AX[j], q.get(j, 0.0))
        # rotation about the anchor, composed onto the parent transform
        R, t = R @ Rj, R @ (A[j] - Rj @ A[j]) + t
        T[b] = (R, t)
    return T


def load():
    parts = {}
    rng = np.random.default_rng(0)
    for n, v in J["parts"].items():
        t = trimesh.load(D / f"{n}.stl")
        P, _ = trimesh.sample.sample_surface(t, int(t.area * DENS) + 1, seed=int(rng.integers(1 << 30)))
        vg = t.voxelized(PIT).fill()
        # padded: scipy's EDT does not count outside the (bbox-cropped) array as empty
        dist = ndimage.distance_transform_edt(np.pad(vg.matrix, 1))[1:-1, 1:-1, 1:-1].astype(np.float32) * PIT
        parts[n] = dict(body=v["body"], kind=v["kind"], tm=t, P=P, area_pt=t.area / len(P), grid=(vg, dist))
    return parts


def depth(points, part):
    vg, dist = part["grid"]
    idx = vg.points_to_indices(points)
    ok = np.all((idx >= 0) & (idx < np.array(dist.shape)), axis=1)
    d = np.zeros(len(points), np.float32)
    d[ok] = dist[tuple(idx[ok].T)]
    return d


def fit(parts):
    print("== 1. fit (head-fixed parts vs shell and each other)")
    shells = [p for n, p in parts.items() if n.startswith("shell_")]
    hull = trimesh.util.concatenate([parts["shell_top_head_shell"]["tm"], parts["shell_bottom_head_shell"]["tm"]]).convex_hull
    N, c = hull.face_normals, (hull.face_normals * hull.triangles[:, 0]).sum(1)
    bad = 0
    for n, p in parts.items():
        if p["body"] != "jaw_soft" or n.startswith("shell_"):
            continue
        out = ((p["P"] @ N.T - c) > 0.3).any(1).mean() * 100
        others = [(k, v) for k, v in parts.items() if v["body"] == "jaw_soft" and k != n
                  and not (n in ATTACHED and k.startswith("shell_"))
                  and {n, k} not in MOUNTED]
        walls = [(s_n, float(d.max())) for s_n, s in others
                 for d in [depth(p["P"], s)] if d.max() > FIT_DEEP]
        ok = out < 0.5 and not walls
        bad += not ok
        print(f"   {'ok ' if ok else 'BAD'} {n:18s} outside hull {out:4.1f}%  deeper than {FIT_DEEP} mm in: "
              + (", ".join(f"{a} {b:.1f}" for a, b in walls) or "-"))
    return bad


def motion(parts):
    print("== 2. motion (head-fixed vs moving parts over HEAD_BOX)")
    hits = {}
    fixed = [n for n, p in parts.items() if p["body"] == "jaw_soft"]
    for m, pm in parts.items():
        if pm["body"] in ("jaw_soft", "neck"):     # neck vs head: the joint-limit sweep's job
            continue
        # only the joints between this part's body and the head move it relative to the head
        js = [JOINT_OF[b] for b in CHAIN[CHAIN.index(pm["body"]) + 1:]]
        step = 5.0 if len(js) < 3 else 10.0
        grid = [np.arange(HEAD_BOX[j][0], HEAD_BOX[j][1] + 1e-9, step) for j in js]
        for qs in itertools.product(*grid):
            q = dict(zip(js, qs))
            T = pose(q)
            Rh, th = T["jaw_soft"]
            Rm, tm = T[pm["body"]]
            H = ((pm["P"] @ Rm.T + tm) - th) @ Rh          # head frame (CAD pose coords)
            lo, hi = H.min(0), H.max(0)
            for f in fixed:
                if HORN_OF.get(m) == f:
                    continue
                b = parts[f]["tm"].bounds
                if np.any(hi < b[0]) or np.any(lo > b[1]):
                    continue
                d = depth(H, parts[f])
                a = (d > DEEP).sum() * pm["area_pt"]
                if a > AREA:
                    k = (m, f)
                    if k not in hits or a > hits[k][0]:
                        hits[k] = (round(float(a), 1), {j: float(v) for j, v in q.items()}, 0)
                    hits[k] = (max(hits[k][0], a), hits[k][1], hits[k][2] + 1)
    for (m, f), (a, q, n) in sorted(hits.items(), key=lambda x: -x[1][0]):
        print(f"   HIT {m} -> {f}: worst {a:.1f} mm2 at {q}, {n} poses")
    if not hits:
        print("   none")
    return hits


def budget(parts):
    sys.path.insert(0, str(HERE.parent))
    import build_mjcf as bm
    print("== 3. budget")
    M, S = 0.0, np.zeros(3)
    per = {}
    for n, p in parts.items():
        if p["kind"] == "printed":
            m0, m1, _ = bm.printed_props(bm.consistent_winding(np.asarray(p["tm"].triangles)), n)
            c = m1 / m0
        else:
            m0, c = LUMP_G[p["kind"]], p["tm"].center_mass
        per.setdefault(p["body"], [0.0, np.zeros(3)])
        per[p["body"]][0] += m0; per[p["body"]][1] += m0 * c
        if p["body"] != "neck":
            M += m0; S += m0 * c
    for b, (m, s) in per.items():
        print(f"   {b:16s} {m:6.1f} g  CoM {np.round(s / m, 1)}")
    c = S / M
    r = np.linalg.norm((c - A["head_pitch"])[[0, 2]])
    print(f"   above head_pitch {M:.1f} g CoM {np.round(c, 1)}, "
          f"{r:.1f} mm from the axis: {M * r / 1000:.2f} g.m (limit {BUDGET_GM})")
    return M * r / 1000


def main():
    parts = load()
    bad = fit(parts)
    hits = motion(parts)
    gm = budget(parts)
    ok = bad == 0 and not hits and gm <= BUDGET_GM
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

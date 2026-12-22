#!/usr/bin/env python
"""Collision-free (neck_pitch, head_pitch) map from the CAD.

For each neck_pitch (absolute joint angle, grid over the neck's joint range,
step <= 2 deg) gives the head_pitch interval [lo, hi] (absolute, rad) in which
the head and neck parts keep CLEARANCE_MM from every other part of the robot
for EVERY head_yaw and head_roll in their joint ranges (worst case).

Geometry: the real part surfaces (user CAD STLs for trunk, legs and neck servo;
cad/head/stl for the head), never the MJCF convex hulls. Kinematics (joint
axes, body frames): robot_walk.xml, which cad/build_mjcf.py made from the same
CAD. Joint ranges: that XML (from cad/head_limits_sweep.json).

Clearance: every part's surface is point-sampled (DENS pts/mm2, ~0.5 mm apart).
A pose is free when the closest pair of sampled points between a head-chain part
and any other part is >= CLEARANCE_MM + SAMPLE_MM (3.0 + 0.5): the 0.5 mm covers
the sample spacing, so the true surface gap is >= ~3 mm. Surface sampling alone
cannot see a part buried entirely inside another; such poses cannot be reached
from HOME without crossing a surface, so the map keeps only the free cells
connected to HOME (flood fill over the grid).

head_yaw is handled exactly (not sampled): in the frame of the yaw link at
yaw 0, a head point and an obstacle point at cylindrical (rho, theta, z) about
the yaw axis are closest at yaw = theta_q - theta_h, clipped to the yaw range.
head_roll is sampled (N_ROLL values including both ends, <= ~0.6 mm motion
between samples at the head's far edge).

Pairs checked:
  head links (neck_pitch, yaw_roll_motion, jaw_soft) vs trunk + legs   -> margin
  yaw_roll_motion, jaw_soft vs the neck link (neck servo, neck_cap, neck_arm,
    head_pitch_horn)                                                    -> margin
  neck link vs trunk + legs: per neck_pitch only, reported (the neck servo case
    is bolted between the trunk shells, so its side faces sit close to them by
    design and keep a constant gap as it turns; see `neck_link`)
Not checked here: parts on adjacent links across a single joint (neck_pitch
link vs neck link; jaw_soft vs neck_pitch link etc.): joint-limit sweep and
cad/head/check_head.py.

Legs: the map is against legs at HOME. --legs also computes it against
(a) no legs, (b) the union of leg poses over hip_yaw x hip_roll ranges and
(c) each leg joint swept alone over its full range, and prints what changes.

    python -I cad/head_pose_map.py <asm_stl_dir> <battery_stl_dir> [--legs] [--png out.png]

Writes cad/head_pose_map.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_mjcf as bm  # noqa: E402

XML = HERE.parent / "src/mjlab_microduck/robot/microduck/robot_walk_nobatt.xml"
OUT = HERE / "head_pose_map.json"
CLEARANCE_MM = 3.0
SAMPLE_MM = 0.5
DENS = 4.0            # surface samples per mm2, head chain + neck link
DENS_OBS = 2.0        # surface samples per mm2, trunk and legs
CAP_MM = 6.0          # clearances are measured up to this (beyond = "far")
NECK_STEP_DEG = 2.0
HP_STEP_DEG = 1.0
N_ROLL = 41
# Legs at the backward-knee HOME of robot_walk.xml (microduck_constants HOME_FRAME,
# 2026-12-18; the knee-0 HOME 0.3467 before). The no-battery HOME differs only in
# hip pitch / ankle (0.7658 / 0.3058), legs far below the head either way.
HOME_LEGS = {"left_hip_pitch": 0.8625, "left_knee": 1.0716, "left_ankle": 0.2091,
             "right_hip_pitch": -0.8625, "right_knee": -1.0716, "right_ankle": -0.2091}
HOME_NECK = 0.3491
HOME_HP = 0.3491
OLD_BOX = 1.10        # old curriculum: neck/head pitch deltas +-1.10 rad around HOME
HEAD_CHAIN = ("neck_pitch", "yaw_roll_motion", "jaw_soft")
# Pairs left out of the map, with why (both reported, not hidden):
#  roll_bracket (yaw link) - neck_arm and - head_pitch_horn (neck link): 0.5-0.7 mm
#    (arm) and 1.5 mm (horn) apart at head_yaw ~-40 and <= -130 deg, the SAME at
#    every head_pitch (the arm's hub and the horn are round about the head_pitch
#    axis), so no head_pitch choice avoids it: a head-design / yaw-range question
#    for cad/head, not a map input.
#  Body to Neck M (neck servo case = neck link) - Body_Left/Body_Right: the trunk
#    shells clamp the case's horns, ~0 mm at every neck_pitch by design.
SKIP_HEAD = {("roll_bracket", "neck_arm"), ("roll_bracket", "head_pitch_horn")}
SKIP_NECK = {(bm.NECK_SERVO, "Body_Left"), (bm.NECK_SERVO, "Body_Right")}
# Inside the head chain (yaw link and head vs the neck link) the design's own gaps
# are under 3 mm everywhere (shell_bottom_head_shell - neck_arm 2.9 mm at HOME), so
# there the map only asks for no contact: >= INTERNAL_MM between surfaces.
INTERNAL_MM = 0.5
STOP_MM = 1.0         # a cell closer than this is not refined further (only its "< 1 mm" matters)


def surface_points(T, rng, dens=DENS):
    a = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2
    n = int(a.sum() * dens) + 1
    idx = rng.choice(len(a), n, p=a / a.sum())
    r1 = np.sqrt(rng.random(n)); r2 = rng.random(n); Tr = T[idx]
    return (1 - r1)[:, None] * Tr[:, 0] + (r1 * (1 - r2))[:, None] * Tr[:, 1] + (r1 * r2)[:, None] * Tr[:, 2]


class Robot:
    def __init__(self, asm, bat):
        self.m = mujoco.MjModel.from_xml_path(str(XML)); self.d = mujoco.MjData(self.m)
        m = self.m
        get, _ = bm.load_parts(Path(asm), Path(bat))
        owner = {}
        for n in bm.TRUNK["printed"] + bm.TRUNK["servos"] + [bm.TRUNK["battery"]]:
            owner[n] = "trunk_base"
        owner[bm.NECK_SERVO] = bm.NECK_BODY
        for n, v in bm.head_design()["parts"].items():
            owner[n] = v["body"]                 # every head part, bought ones too
        for Sd, side in (("Left", 0), ("Right", 1)):
            for lb, rb, j, pr, sv in bm.LEG:
                for p in pr + sv:
                    owner[p % Sd] = (lb, rb)[side]
        self.X0, self.R0 = self.fk({})
        rng = np.random.default_rng(0)
        self.names, self.body, self.local = [], [], []   # per part: body-frame points (mm)
        for i, (n, b) in enumerate(owner.items()):
            bid = m.body(b).id
            moving = b in HEAD_CHAIN or b == bm.NECK_BODY
            P = surface_points(get(n), rng, DENS if moving else DENS_OBS)
            self.names.append(n); self.body.append(bid)
            self.local.append(((P - self.X0[bid]) @ self.R0[bid]).astype(np.float64))
        self.jr = {m.joint(j).name: tuple(m.jnt_range[j]) for j in range(m.njnt) if m.jnt_type[j] == 3}
        self.bid = {b: m.body(b).id for b in ("trunk_base", bm.NECK_BODY) + HEAD_CHAIN}
        self.leg_bodies = {m.body(x).id for lb, rb, *_ in bm.LEG for x in (lb, rb)}
        print(f"{len(self.names)} parts, {sum(len(p) for p in self.local)} surface points", flush=True)

    def fk(self, q):
        m, d = self.m, self.d
        d.qpos[:] = 0; d.qpos[3] = 1
        for k, v in q.items():
            d.qpos[m.jnt_qposadr[m.joint(k).id]] = v
        mujoco.mj_kinematics(m, d)
        return d.xpos.copy() * 1000, d.xmat.reshape(-1, 3, 3).copy()

    def parts_of(self, pred):
        return [i for i, b in enumerate(self.body) if pred(b)]

    def cloud(self, idx, X, R):
        P = [self.local[i] @ R[self.body[i]].T + X[self.body[i]] for i in idx]
        lab = np.concatenate([np.full(len(self.local[i]), i, np.int32) for i in idx])
        return np.concatenate(P), lab


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class HeadMap:
    """Clearance of the head chain over a (neck_pitch, head_pitch) grid,
    worst case over head_yaw (exact) and head_roll (sampled)."""

    def __init__(self, rb: Robot, yaw_range, roll_range):
        self.rb = rb; b = rb.bid
        self.ylo, self.yhi = yaw_range
        self.rolls = np.linspace(roll_range[0], roll_range[1], N_ROLL)
        self.i_np = rb.parts_of(lambda x: x == b["neck_pitch"])
        self.i_yaw = rb.parts_of(lambda x: x == b["yaw_roll_motion"])
        self.i_jaw = rb.parts_of(lambda x: x == b["jaw_soft"])
        self.i_neck = rb.parts_of(lambda x: x == b[bm.NECK_BODY])
        ix = {n: i for i, n in enumerate(rb.names)}
        self.skip = [(ix[a], ix[b_]) for a, b_ in SKIP_HEAD if a in ix and b_ in ix]   # stand-in head part names
        yb = b["yaw_roll_motion"]
        # head points in the yaw link frame, per roll: (rho, z) trees, theta, rho
        self.H = []
        for r in self.rolls:
            X, R = rb.fk({"head_roll": r})
            P, lab = rb.cloud(self.i_yaw + self.i_jaw, X, R)
            L = (P - X[yb]) @ R[yb]
            rho = np.hypot(L[:, 0], L[:, 1])
            self.H.append((cKDTree(np.c_[rho, L[:, 2]]), np.arctan2(L[:, 1], L[:, 0]), rho, L[:, 2], lab))
        allz = np.concatenate([h[3] for h in self.H]); allr = np.concatenate([h[2] for h in self.H])
        # (rho, z) raster of the head's surfaces of revolution, dilated by CAP_MM: prefilter
        self.r0 = np.array([0.0, allz.min() - CAP_MM - 2]); self.dc = 1.0
        shp = (int((allr.max() + CAP_MM + 2) / self.dc) + 2, int((allz.max() - self.r0[1] + CAP_MM + 2) / self.dc) + 2)
        occ = np.zeros(shp, bool)
        ij = ((np.c_[allr, allz] - self.r0) / self.dc).astype(int); occ[ij[:, 0], ij[:, 1]] = True
        dist = ndimage.distance_transform_edt(~occ) * self.dc
        self.raster = dist <= CAP_MM + 1.5 * self.dc
        self.reach = float(np.sqrt(allr.max() ** 2 + max(abs(allz.min()), abs(allz.max())) ** 2)) + CAP_MM

    def set_obstacles(self, P, lab):
        """Obstacles for the head chain: trunk/legs points (trunk frame, fixed)."""
        self.obsP, self.obsL = P, lab
        self.tree = cKDTree(P)

    def cell(self, qn, qh, ext_only=False):
        """Min clearance (mm, capped at CAP_MM) of the head chain, as
        ((ext, why), (int, why)): ext = vs trunk/legs, int = yaw_roll_motion and
        jaw_soft vs the neck link. why = (head part, other part, yaw deg, roll deg)."""
        rb = self.rb; b = rb.bid; yb = b["yaw_roll_motion"]
        X, R = rb.fk({"neck_pitch": qn, "head_pitch": qh})
        ext = (CAP_MM, None)
        # 1. neck_pitch link (no yaw/roll) vs trunk/legs
        P, lab = rb.cloud(self.i_np, X, R)
        dd, ii = self.tree.query(P, distance_upper_bound=CAP_MM)
        k = int(np.argmin(dd))
        if dd[k] < ext[0]:
            ext = (float(dd[k]), (rb.names[lab[k]], rb.names[self.obsL[ii[k]]], None, None))
        # 2. yaw_roll_motion + jaw_soft vs trunk/legs, and vs the neck link, in the yaw-0 frame
        c = X[yb]
        near = np.flatnonzero(np.sum((self.obsP - c) ** 2, axis=1) < self.reach ** 2)
        ext = self._yawroll(self.obsP[near], self.obsL[near], c, R[yb], ext)
        if ext_only:
            return ext, (CAP_MM, None)
        Nk, Nl = rb.cloud(self.i_neck, X, R)
        intl = self._yawroll(Nk, Nl, c, R[yb], (CAP_MM, None), self.skip)
        return ext, intl

    def _yawroll(self, Q, QL, c, Ry, best, skip=None):
        rb = self.rb
        L = (Q - c) @ Ry
        rho = np.hypot(L[:, 0], L[:, 1])
        ij = ((np.c_[rho, L[:, 2]] - self.r0) / self.dc).astype(int)
        ok = np.all((ij >= 0) & (ij < np.array(self.raster.shape)), axis=1)
        ok[ok] = self.raster[ij[ok, 0], ij[ok, 1]]
        if not ok.any():
            return best
        L, rho, QL = L[ok], rho[ok], QL[ok]
        th = np.arctan2(L[:, 1], L[:, 0]); z = L[:, 2]
        Qz = np.c_[rho, z]

        def d3(qi, hi, thh, rhh, zh, lab_):
            delta = wrap(th[qi] - thh[hi])                       # yaw that lines them up
            inside = (delta >= self.ylo) & (delta <= self.yhi)
            e_lo, e_hi = np.abs(wrap(delta - self.ylo)), np.abs(wrap(delta - self.yhi))
            gap = np.where(inside, 0.0, np.minimum(e_lo, e_hi))
            yaw = np.where(inside, delta, np.where(e_lo < e_hi, self.ylo, self.yhi))
            d2 = (rho[qi] - rhh[hi]) ** 2 + 2 * rho[qi] * rhh[hi] * (1 - np.cos(gap)) + (z[qi] - zh[hi]) ** 2
            if skip:
                for a_, b_ in skip:
                    d2[(lab_[hi] == a_) & (QL[qi] == b_)] = np.inf
            return d2, yaw

        def take(d2, yaw, qi, hi, lab, roll, best):
            k = int(np.argmin(d2))
            if d2[k] < best[0] ** 2:
                return (float(np.sqrt(d2[k])), (rb.names[lab[hi[k]]], rb.names[QL[qi[k]]],
                                                round(float(np.degrees(yaw[k])), 1), round(float(np.degrees(roll)), 1)))
            return best
        # pre-pass: each obstacle point's nearest head point in (rho, z) gives an
        # achievable distance -> an upper bound that shrinks the exact search below
        for roll, (tree, thh, rhh, zh, lab) in zip(self.rolls, self.H):
            d2d, hi = tree.query(Qz, distance_upper_bound=best[0])
            s = np.isfinite(d2d)
            if s.any():
                qi = np.flatnonzero(s); hi = hi[s]
                d2, yaw = d3(qi, hi, thh, rhh, zh, lab)
                best = take(d2, yaw, qi, hi, lab, roll, best)
            if best[0] < STOP_MM:
                return best
        for roll, (tree, thh, rhh, zh, lab) in zip(self.rolls, self.H):
            if best[0] < STOP_MM:
                break
            pairs = tree.query_ball_point(Qz, r=best[0])
            nq = np.fromiter((len(p) for p in pairs), int, len(pairs))
            if nq.sum() == 0:
                continue
            qi = np.repeat(np.arange(len(pairs)), nq); hi = np.concatenate([p for p in pairs if p]).astype(int)
            d2, yaw = d3(qi, hi, thh, rhh, zh, lab)
            best = take(d2, yaw, qi, hi, lab, roll, best)
        return best

    def run(self, neck, hp, tag="", cells=None, ext_only=False):
        """Clearance grids. cells: optional boolean mask of cells to compute
        (others stay at CAP_MM)."""
        E = np.full((len(neck), len(hp)), CAP_MM, np.float32); I = E.copy(); WE, WI = {}, {}
        t0 = time.time()
        for a, qn in enumerate(neck):
            for k, qh in enumerate(hp):
                if cells is not None and not cells[a, k]:
                    continue
                (E[a, k], we), (I[a, k], wi) = self.cell(qn, qh, ext_only)
                if we is not None:
                    WE[(a, k)] = we
                if wi is not None:
                    WI[(a, k)] = wi
            if a % 10 == 0:
                print(f"  {tag}: neck {np.degrees(qn):7.1f} deg  {time.time() - t0:6.0f} s", flush=True)
        return E, I, WE, WI


def neck_link(rb, neck, obsP, obsL):
    """Min clearance of the neck link (neck servo case, neck_cap, neck_arm,
    pitch horn) to trunk/legs per neck_pitch, SKIP_NECK pairs left out."""
    tree = cKDTree(obsP)
    i_neck = rb.parts_of(lambda x: x == rb.bid[bm.NECK_BODY])
    ix = {n: i for i, n in enumerate(rb.names)}
    skip = [(ix[a], ix[b]) for a, b in SKIP_NECK]
    out = []
    for qn in neck:
        X, R = rb.fk({"neck_pitch": qn, **HOME_LEGS})
        P, lab = rb.cloud(i_neck, X, R)
        dd, ii = tree.query(P, k=8, distance_upper_bound=CAP_MM)
        ol = np.where(np.isfinite(dd), obsL[np.minimum(ii, len(obsL) - 1)], -1)
        for a, b in skip:
            dd[(lab[:, None] == a) & (ol == b)] = np.inf
        k = np.unravel_index(np.argmin(dd), dd.shape)
        d = float(min(dd[k], CAP_MM))
        out.append((d, rb.names[lab[k[0]]] if d < CAP_MM else None, rb.names[ol[k]] if d < CAP_MM else None))
    return out


def free_intervals(F, hp, neck):
    """Flood fill of free cells from HOME; per neck column the run containing
    HOME head_pitch, else the longest run. Returns lo, hi index arrays (-1 = none)
    and notes on columns with more than one run."""
    a0 = int(np.argmin(np.abs(neck - HOME_NECK))); k0 = int(np.argmin(np.abs(hp - HOME_HP)))
    if not F[a0, k0]:
        raise SystemExit(f"HOME cell (neck {np.degrees(neck[a0]):.1f}, head_pitch {np.degrees(hp[k0]):.1f} deg) is not free: "
                         "not free")
    lab, _ = ndimage.label(F)
    G = lab == lab[a0, k0]
    lo = np.full(len(neck), -1); hi = np.full(len(neck), -1); notes = []
    for a in range(len(neck)):
        runs, k = [], 0
        while k < len(hp):
            if G[a, k]:
                s = k
                while k < len(hp) and G[a, k]:
                    k += 1
                runs.append((s, k - 1))
            k += 1
        if not runs:
            continue
        pick = [r for r in runs if r[0] <= k0 <= r[1]] or [max(runs, key=lambda r: r[1] - r[0])]
        lo[a], hi[a] = pick[0]
        if len(runs) > 1 or (F[a] != G[a]).any():
            notes.append(dict(neck_deg=round(float(np.degrees(neck[a])), 1),
                              runs_deg=[[round(float(np.degrees(hp[s])), 1), round(float(np.degrees(hp[e])), 1)] for s, e in runs],
                              free_but_unconnected=int((F[a] & ~G[a]).sum())))
    return lo, hi, G, notes


def leg_unions(rb):
    """Leg pose sets for the leg check: name -> list of q dicts (legs only)."""
    legj = [j for j in rb.jr if any(j.endswith(s) for s in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"))]
    yr = []
    for f1 in np.linspace(0, 1, 5):
        for f2 in np.linspace(0, 1, 5):
            q = dict(HOME_LEGS)
            for side in ("left", "right"):
                for j, f in (("hip_yaw", f1), ("hip_roll", f2)):
                    lo, hi = rb.jr[f"{side}_{j}"]; q[f"{side}_{j}"] = lo + f * (hi - lo)
            yr.append(q)
    one = []
    for j in legj:
        lo, hi = rb.jr[j]
        for v in np.linspace(lo, hi, int(np.ceil(np.degrees(hi - lo) / 10)) + 1):
            one.append({**HOME_LEGS, j: v})
    return {"hip_yaw x hip_roll over their ranges (5x5, both legs)": yr,
            "each leg joint alone over its range (10 deg steps)": one}


def obstacle_cloud(rb, leg_poses, centre, radius, dedupe=None):
    """Trunk points + union of leg points over leg_poses (None = no legs), kept
    within `radius` of `centre` (the head's reach). dedupe (mm): keep one leg
    point per cube of that size (for unions of many poses)."""
    i_tr = rb.parts_of(lambda x: x == rb.bid["trunk_base"])
    i_leg = rb.parts_of(lambda x: x in rb.leg_bodies)
    X, R = rb.fk(HOME_LEGS)
    P, L = rb.cloud(i_tr, X, R)
    Ps, Ls = [P], [L]
    for q in leg_poses or []:
        X, R = rb.fk(q)
        P, L = rb.cloud(i_leg, X, R)
        s = np.sum((P - centre) ** 2, axis=1) < radius ** 2
        Ps.append(P[s]); Ls.append(L[s])
        if dedupe and len(Ps) > 2:
            P2, L2 = np.concatenate(Ps[1:]), np.concatenate(Ls[1:])
            _, u = np.unique(np.floor(P2 / dedupe).astype(np.int32), axis=0, return_index=True)
            Ps, Ls = [Ps[0], P2[u]], [Ls[0], L2[u]]
    P, L = np.concatenate(Ps), np.concatenate(Ls)
    s = np.sum((P - centre) ** 2, axis=1) < radius ** 2
    return P[s], L[s]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("asm"); ap.add_argument("bat")
    ap.add_argument("--legs", action="store_true")
    ap.add_argument("--png")
    ap.add_argument("--yaw", type=float, help="override |head_yaw| range (rad), for comparison runs")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--head", choices=("designer", "standin"), default="designer",
                    help="head source, as cad/build_mjcf.py (default designer, needs --head-dir)")
    ap.add_argument("--head-dir", type=Path, help="designer head STL dir")
    a = ap.parse_args()
    bm.use_head(a.head, a.head_dir)
    t0 = time.time()
    rb = Robot(a.asm, a.bat)
    D = np.degrees
    nlo, nhi = rb.jr["neck_pitch"]; hlo, hhi = rb.jr["head_pitch"]
    yaw = rb.jr["head_yaw"] if a.yaw is None else (-a.yaw, a.yaw)
    roll = rb.jr["head_roll"]
    neck = np.linspace(nlo, nhi, int(np.ceil(D(nhi - nlo) / NECK_STEP_DEG)) + 1)
    hp = np.linspace(hlo, hhi, int(np.ceil(D(hhi - hlo) / HP_STEP_DEG)) + 1)
    hm = HeadMap(rb, yaw, roll)
    X, R = rb.fk({})
    centre = X[rb.bid[bm.NECK_BODY]]
    # head reach about the neck axis: farthest head-chain point from the neck body origin + margin
    i_head = rb.parts_of(lambda x: x in {rb.bid[n] for n in HEAD_CHAIN} | {rb.bid[bm.NECK_BODY]})
    P, _ = rb.cloud(i_head, X, R)
    radius = float(np.max(np.linalg.norm(P - centre, axis=1))) + CAP_MM + 5
    obsP, obsL = obstacle_cloud(rb, [HOME_LEGS], centre, radius)
    print(f"head reach {radius:.0f} mm; {len(obsP)} obstacle points near it; setup {time.time() - t0:.0f} s", flush=True)
    th = CLEARANCE_MM + SAMPLE_MM; th_i = INTERNAL_MM + SAMPLE_MM

    nl = neck_link(rb, neck, obsP, obsL)
    print(f"\nneck link vs trunk/legs at HOME (min sampled distance, capped {CAP_MM:.0f} mm; {sorted(SKIP_NECK)} left out):")
    for qn, (d, p1, p2) in list(zip(neck, nl))[::4]:
        print(f"   neck {D(qn):7.1f}  {d:4.1f} mm  {p1} - {p2}")
    k = int(np.argmin([d for d, _, _ in nl]))
    print(f"   closest over the whole neck range: {nl[k][0]:.2f} mm at neck {D(neck[k]):.1f} deg ({nl[k][1]} - {nl[k][2]}). "
          "Not part of the map: it does not depend on head_pitch (report only).", flush=True)

    hm.set_obstacles(obsP, obsL)
    E, I, WE, WI = hm.run(neck, hp, "HOME legs")
    nlc = np.array([d for d, _, _ in nl], np.float32)
    F = (E >= th) & (I >= th_i)
    lo, hi, G, notes = free_intervals(F, hp, neck)
    if a.png:
        np.savez_compressed(Path(a.png).with_suffix(".npz"), E=E, I=I, nl=nlc, neck=neck, hp=hp, G=G)

    def why(i, k):
        if not (0 <= k < len(hp)):
            return "joint limit"
        if F[i, k]:
            return "not connected to HOME"
        ext = E[i, k] < th
        w = WE.get((i, k)) if ext else WI.get((i, k))
        return f"{w[0]}-{w[1]} {(E if ext else I)[i, k]:.1f} mm" + (f" at yaw {w[2]}, roll {w[3]}" if w[2] is not None else "")

    print(f"\nmap: clearance >= {th} mm sampled, worst case over head_yaw {D(yaw[0]):.1f}..{D(yaw[1]):.1f}, "
          f"head_roll {D(roll[0]):.1f}..{D(roll[1]):.1f} deg; legs at HOME")
    for i in range(len(neck)):
        if i % 3 and i != len(neck) - 1:
            continue
        if lo[i] < 0:
            print(f"   neck {D(neck[i]):7.1f}: none")
            continue
        print(f"   neck {D(neck[i]):7.1f}: head_pitch {D(hp[lo[i]]):6.1f} .. {D(hp[hi[i]]):6.1f}   "
              f"lo: {why(i, lo[i] - 1)} | hi: {why(i, hi[i] + 1)}")
    print("columns with more than one free run / unconnected free cells:", notes or "none")
    # old command box: neck/head deltas uniform in +-OLD_BOX around HOME, clipped to joint limits
    gn = np.clip(HOME_NECK + np.linspace(-OLD_BOX, OLD_BOX, 221), nlo, nhi)
    gh = np.clip(HOME_HP + np.linspace(-OLD_BOX, OLD_BOX, 221), hlo, hhi)
    ia = np.abs(neck[None, :] - gn[:, None]).argmin(1); ik = np.abs(hp[None, :] - gh[:, None]).argmin(1)
    bad = ~G[ia[:, None], ik[None, :]]
    # the same box over its unclipped area, restricted to inside the joint limits
    un = HOME_NECK + np.linspace(-OLD_BOX, OLD_BOX, 221); uh = HOME_HP + np.linspace(-OLD_BOX, OLD_BOX, 221)
    inl = ((un >= nlo) & (un <= nhi))[:, None] & ((uh >= hlo) & (uh <= hhi))[None, :]
    ia2 = np.abs(neck[None, :] - np.clip(un, nlo, nhi)[:, None]).argmin(1); ik2 = np.abs(hp[None, :] - np.clip(uh, hlo, hhi)[:, None]).argmin(1)
    free2 = G[ia2[:, None], ik2[None, :]] & inl
    print(f"\nold +-{OLD_BOX} rad command box: {100 * (1 - inl.mean()):.1f}% of its area outside the joint limits; "
          f"{100 * (inl & ~free2).mean():.1f}% inside the limits but not free; {100 * free2.mean():.1f}% free. "
          f"Sampled uniformly and clipped to the limits: {100 * bad.mean():.1f}% of commands not free")
    print(f"free cells {G.sum()} of {G.size} in the joint-limit box ({100 * G.mean():.1f}%)")
    print(f"elapsed {time.time() - t0:.0f} s", flush=True)

    ok = lo >= 0
    J = {"neck_pitch": [round(float(x), 5) for x in neck[ok]],
         "head_pitch_lo": [round(float(hp[i]), 5) for i in lo[ok]],
         "head_pitch_hi": [round(float(hp[i]), 5) for i in hi[ok]],
         "margin_mm": CLEARANCE_MM,
         "neck_link_min_clearance_mm": round(min(d for d, _, _ in nl), 2),
         "margin_method": f"required minimum distance: closest pair of surface samples ({DENS:g}/mm2 head+neck, "
                          f"{DENS_OBS:g}/mm2 trunk+legs) >= {CLEARANCE_MM} + {SAMPLE_MM} mm (sample spacing allowance); "
                          "head-chain parts (neck_pitch, yaw_roll_motion, jaw_soft links) vs trunk and legs at HOME, "
                          f"yaw link and head vs the neck link at >= {INTERNAL_MM} + {SAMPLE_MM} mm only (the head design's own gaps there are < 3 mm); neck link vs trunk checked separately (never below "
                          "neck_link_min_clearance_mm, independent of head_pitch); pairs left out: " + str(sorted(SKIP_HEAD | SKIP_NECK)),
         "yaw_range": [round(float(yaw[0]), 5), round(float(yaw[1]), 5)],
         "roll_range": [round(float(roll[0]), 5), round(float(roll[1]), 5)],
         "neck_pitch_joint_range": [round(float(nlo), 5), round(float(nhi), 5)],
         "head_pitch_joint_range": [round(float(hlo), 5), round(float(hhi), 5)],
         "grid_deg": {"neck_pitch": round(float(D(neck[1] - neck[0])), 3), "head_pitch": round(float(D(hp[1] - hp[0])), 3)},
         "home": {"neck_pitch": HOME_NECK, "head_pitch": HOME_HP, "legs": HOME_LEGS},
         "not_single_interval": notes,
         "source": f"real part surfaces: {Path(a.asm).name}/ + {Path(a.bat).name}/ (user CAD STLs: trunk, legs, neck servo), "
                   f"head: {a.head} ({a.head_dir.name if a.head_dir else 'cad/head/stl'}); kinematics + joint ranges from {XML.relative_to(HERE.parent)}",
         "generated_by": "cad/head_pose_map.py"}
    if not ok.all():
        J["note"] = (f"no free head_pitch for neck_pitch outside [{neck[ok].min():.5f}, {neck[ok].max():.5f}] "
                     f"(joint range [{nlo:.5f}, {nhi:.5f}]): the grid stops there")
    Path(a.out).write_text(json.dumps(J, indent=1) + "\n")
    print("wrote", a.out, flush=True)
    if a.png:
        plot(a.png, neck, hp, E, G, th, (nlo, nhi), (hlo, hhi), lo, hi, yaw)

    if a.legs:
        print("\n== leg check (only the cells that can change are recomputed)", flush=True)
        legparts = {i for i, b in enumerate(rb.body) if b in rb.leg_bodies}
        ix = {n: i for i, n in enumerate(rb.names)}
        # no legs: cells blocked (ext) by a leg part
        cells = np.zeros_like(G)
        for (i, k), w in WE.items():
            if ix[w[1]] in legparts and E[i, k] < th:
                cells[i, k] = True
        variants = [("no legs", None, cells)]
        for name, poses in leg_unions(rb).items():
            variants.append((name, poses, G.copy()))
        for name, poses, cells in variants:
            P2, L2 = obstacle_cloud(rb, poses, centre, radius, dedupe=0.5 if poses else None)
            hm.set_obstacles(P2, L2)
            E2, _, WE2, _ = hm.run(neck, hp, name, cells=cells, ext_only=True)
            E2 = np.where(cells, E2, E)
            _, _, G2, _ = free_intervals((E2 >= th) & (I >= th_i), hp, neck)
            lost = G & ~G2; gained = G2 & ~G
            print(f"   {name}: {len(P2)} obstacle pts, {cells.sum()} cells recomputed; free {G2.sum()} vs {G.sum()} "
                  f"(legs at HOME): lost {lost.sum()}, gained {gained.sum()}")
            for lab_, M in (("lost", lost), ("gained", gained)):
                if M.any():
                    cols = np.unique(np.nonzero(M)[0])
                    print(f"     {lab_} at neck deg {[round(float(D(neck[c])), 1) for c in cols]}")
                    by = {}
                    for (i, k) in zip(*np.nonzero(M)):
                        w = WE2.get((i, k)) or WE.get((i, k))
                        if w:
                            by[w[1]] = by.get(w[1], 0) + 1
                    print("     binding parts:", sorted(by.items(), key=lambda x: -x[1])[:8])
                    # in the old command box?
                    print(f"     of those inside the old command box: {(M[ia[:, None], ik[None, :]]).sum()} grid hits", flush=True)
        print(f"elapsed {time.time() - t0:.0f} s")


def plot(path, neck, hp, E, G, th, nl, hl, lo, hi, yaw):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch, Rectangle
    D = np.degrees

    def edges(x):
        m = (x[1:] + x[:-1]) / 2
        return D(np.r_[x[0] - (m[0] - x[0]), m, x[-1] + (x[-1] - m[-1])])
    fig, ax = plt.subplots(figsize=(9, 7.6), dpi=130)
    ax.pcolormesh(edges(neck), edges(hp), np.where(G, 1.0, np.nan).T, cmap=ListedColormap(["#9fd89f"]), shading="flat")
    cs = ax.contour(D(neck), D(hp), E.T, levels=[1.0, th], colors=["#c00", "#e80"], linewidths=0.8)
    ax.clabel(cs, fmt={1.0: "1 mm", th: f"{th} mm"}, fontsize=7)
    ok = lo >= 0
    ax.plot(D(HOME_NECK), D(HOME_HP), "r*", ms=14)
    ax.add_patch(Rectangle((D(nl[0]), D(hl[0])), D(nl[1] - nl[0]), D(hl[1] - hl[0]), fill=False, ec="b", lw=1.5))
    ax.add_patch(Rectangle((D(HOME_NECK - OLD_BOX), D(HOME_HP - OLD_BOX)), D(2 * OLD_BOX), D(2 * OLD_BOX), fill=False, ec="m", ls="--", lw=1.5))
    h = [Patch(fc="#9fd89f", label="free (map): head_pitch interval per neck_pitch"),
         plt.Line2D([], [], color="#e80", lw=0.8, label=f"trunk/leg clearance {th} mm (sampled) contour"),
         plt.Line2D([], [], color="#c00", lw=0.8, label="trunk/leg clearance 1 mm contour"),
         Patch(fill=False, ec="b", lw=1.5, label="joint limits"),
         Patch(fill=False, ec="m", ls="--", lw=1.5, label=f"old command box HOME +-{OLD_BOX} rad"),
         plt.Line2D([], [], color="r", marker="*", ls="", ms=12, label="HOME")]
    ax.set_xlabel("neck_pitch (deg, absolute)"); ax.set_ylabel("head_pitch (deg, absolute)")
    ax.set_title(f"Collision-free head pitch: >= {CLEARANCE_MM:g} mm to trunk/legs (HOME), >= {INTERNAL_MM:g} mm head vs neck link,\n"
                 f"worst case over head_yaw {D(yaw[0]):.0f}..{D(yaw[1]):.0f} deg and head_roll over its joint range", fontsize=10)
    ax.set_xlim(min(D(nl[0]), D(HOME_NECK - OLD_BOX)) - 5, max(D(nl[1]), D(HOME_NECK + OLD_BOX)) + 5)
    ax.set_ylim(min(D(hl[0]), D(HOME_HP - OLD_BOX)) - 5, max(D(hl[1]), D(HOME_HP + OLD_BOX)) + 5)
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, fontsize=7.5); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path); plt.close(fig); print("wrote", path)


if __name__ == "__main__":
    main()

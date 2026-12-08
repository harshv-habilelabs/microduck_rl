#!/usr/bin/env python
"""SUPERSEDED by cad/build_mjcf.py -- kept for history; main() refuses to run.

Write measured mass, CoM distance and PRINCIPAL MOMENTS into every MJCF.

What this does and does not do, because the distinction matters.

The exact inertia tensor of each link is computable from the meshes (see
cad/build_links.py, tetrahedron integration, self-tested). Its EIGENVALUES --
the principal moments -- are frame-invariant, so they transfer into the MJCF
with no coordinate reasoning at all. This script writes those.

The tensor's ORIENTATION does not transfer for free. It needs the rotation from
the assembly frame to each MJCF body frame, and that rotation is not recoverable
here: the assembly and the MJCF zero pose are different poses (thigh directions
differ by 89.9 deg), and for several links the only two reference directions
available -- the proximal joint axis and the distal offset -- are degenerate or
disagree by a few mm. Guessing it risks permuting a limb's long axis, which
would quietly change swing dynamics.

So each body keeps its existing principal-axis orientation (body_iquat) and its
existing CoM direction, with the magnitudes replaced by measured values:
principal moments exact, CoM distance exact, mass exact. Strictly better than
the mass x length^2 rescaling it replaces, and it cannot mirror anything.

Fully exact tensors need the leg body frames regenerated from CAD, which
changes every quat and therefore every joint range and sign. That is a bigger
change and should wait until a training run shows it matters.
"""
from __future__ import annotations
import re, struct, sys
from pathlib import Path
import numpy as np
import mujoco

PLA = 1.24e-3            # g/mm^3
ST3215, SCS = 68.0, 13.2

# The battery and its holder now come from the CAD as MESHES (Battery.stl,
# BatteryHolder.stl, supplied 2026-12-07), so nothing here is assumed any more.
# Both must sit alongside the assembly parts in the STL directory.
#
# Measured from the meshes, in the assembly frame:
#   Battery        43.0 x 21.0 x 136.0 mm, bbox X -21.5..21.5, Y 55.4..76.4,
#                  Z 21.2..157.2, centroid (0.0, 65.9, 89.2). A perfect box --
#                  mesh volume 122808 mm^3 is 100.0% of its bbox -- so 240 g
#                  gives 1.954 g/cm^3, matching the stated pack.
#   BatteryHolder  printed, mesh volume 8104 mm^3 -> 10.0 g of PLA (solid upper
#                  bound), centroid (-9.7, 61.7, 136.5).
#
# Two things I had WRONG before the meshes arrived, both now corrected:
#   - I assumed the pack stood proud of the rear wall at Y 82.6..103.6. It does
#     not: Y 55.4..76.4 is INSIDE the torso footprint, in the rear bay. It is
#     tucked against the back, not bolted onto it.
#   - I assumed its top was flush with the torso top (Z=170.3). It is at 157.2,
#     and its bottom reaches Z=21.2 -- just above the ankle axis (1.45), a long
#     way below the knee (53.8). It hangs down BEHIND the legs, which are all at
#     Y < 37.2, so it never fouls them fore-aft.
BATT_MASS = 240.0                                  # g, measured pack

# Assembly frame -> MJCF trunk body frame. A 90 deg yaw about Z, established
# three independent ways and no longer a guess:
#   1. signed hip-pair positions: assembly +X (left) -> trunk +Y  (17.34 vs
#      17.50 mm, 0.16 mm apart)
#   2. at the identity root quaternion the trunk frame IS the world frame, so
#      trunk +Z is up; assembly +Z is up (feet z=0, head z=194) -> +Z -> +Z
#   3. right-handedness then forces assembly +Y (rear) -> trunk -X, i.e. trunk
#      +X is FORWARD, which agrees with the feet reaching assembly Y=-41
# This supersedes an earlier wrong reading of mine: I measured the thigh
# directions 89.9 deg apart and concluded the assembly and the MJCF were in
# DIFFERENT POSES. They are not. The tilts from vertical agreed (31.6 vs
# 31.4 deg) and only the azimuth differed -- which is precisely this 90 deg
# frame yaw. Because the trunk is the root, its frame is fixed relative to the
# assembly by R alone, so the trunk's CoM VECTOR and its inertia tensor
# ORIENTATION are both computable here. The legs still are not: each leg body
# frame depends on the joint angles of the assembly pose, which would have to
# be solved for first.
R_A2T = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
ORIGIN_A = np.array([0.0, 14.77, 118.19])   # hip-yaw midpoint, assembly frame
ORIGIN_T = np.array([6.0, 0.0, -5.0])       # the same point, trunk frame


def to_trunk(p_assembly) -> np.ndarray:
    """Map a point from the assembly frame into the MJCF trunk body frame (mm)."""
    return R_A2T @ (np.asarray(p_assembly, float) - ORIGIN_A) + ORIGIN_T

JOINT_PT = {
    "hip_yaw":  (17.34,  14.77, 118.19), "hip_roll": (17.34,  -0.62, 102.60),
    "hip_pitch":(45.36,  23.76, 102.60), "knee":     (45.36,  -6.07,  53.82),
    "ankle":    (80.56,  -6.10,   1.45),
}
# MJCF body -> (printed parts, servo cases, the joint its origin sits on)
LINKS = {
    "trunk_base":     (["Body_Left","Body_Right","Body_Base_Plate","BatteryHolder"],
                       [("Body Inside M left",ST3215),("Body Inside M Right",ST3215),
                        ("Body to Neck M",ST3215),("Battery",BATT_MASS)], None),
    "yaw2roll":       (["Hip_MotorPlate_Left","Yaw_To_Roll_Left"],
                       [("Yaw to Roll Motor Left",ST3215)], "hip_yaw"),
    "bearing_roll":   (["Hip_MotorPlate_Right","Yaw_To_Roll_Right"],
                       [("Yaw to Roll Motor Right",ST3215)], "hip_yaw"),
    "hip_l":          (["Hip_Left"],  [("Cover to Hip M Left",ST3215)],  "hip_roll"),
    "hip_l_2":        (["Hip_Right"], [("Cover to Hip M Right",ST3215)], "hip_roll"),
    "upper_leg_left": (["Shell_Left","Shell_Motor_Cover_Left"],
                       [("Knee to Cover M Left",ST3215)], "hip_pitch"),
    "upper_leg_right":(["Shell_Right","Shell_Motor_Cover_Right"],
                       [("Knee to Cover M Right",ST3215)], "hip_pitch"),
    "leg":            (["Knee_Left"],  [("Knee to Foot M Left",ST3215)],  "knee"),
    "leg_2":          (["Knee_Right"], [("Knee to Foot M Right",ST3215)], "knee"),
    "ankle_left":     (["Foot_Left"],  [], "ankle"),
    "ankle_right":    (["Foot_Right"], [], "ankle"),
}
ALIAS = {"ankle_l_v1": "ankle_left", "ankle_r_v1": "ankle_right"}


def tris(p: Path) -> np.ndarray:
    with open(p, "rb") as f:
        f.read(80); n = struct.unpack("<I", f.read(4))[0]; data = f.read(n*50)
    a = np.frombuffer(bytearray(data), np.uint8).reshape(n, 50)[:, 12:48]
    return a.copy().view("<f4").reshape(n, 3, 3).astype(np.float64)


def props(T, density):
    A, B, C = T[:,0], T[:,1], T[:,2]
    det = np.einsum("ij,ij->i", A, np.cross(B, C))
    vol = det.sum()/6.0
    com = (np.einsum("i,ij->j", det, A+B+C)/4.0)/(6.0*vol)
    Cc = np.array([[2.,1.,1.],[1.,2.,1.],[1.,1.,2.]])/120.0
    Cov = np.zeros((3,3))
    for i in range(T.shape[0]):
        M = np.column_stack((A[i],B[i],C[i])); Cov += det[i]*(M@Cc@M.T)
    Cov -= vol*np.outer(com, com)
    return vol*density, com, (np.trace(Cov)*np.eye(3)-Cov)*density


def box_props(size, mass):
    a,b,c = size
    return mass, np.diag([mass*(b*b+c*c)/12, mass*(a*a+c*c)/12, mass*(a*a+b*b)/12])


def measure(stldir: Path):
    stems = {re.sub(r"\s+"," ",f.stem).strip().casefold(): f for f in stldir.glob("*.stl")}
    get = lambda n: stems[re.sub(r"\s+"," ",n).strip().casefold()]
    out = {}
    for body,(printed, servos, joint) in LINKS.items():
        parts = []
        for n in printed:
            m,c,J = props(tris(get(n)), PLA); parts.append((m,c,J))
        for n,sm in servos:
            m1,c,J1 = props(tris(get(n)), 1.0); parts.append((sm,c,J1*(sm/m1)))
        M = sum(p[0] for p in parts)
        com = sum(p[0]*p[1] for p in parts)/M
        J = np.zeros((3,3))
        for m,c,Ji in parts:
            r = c-com; J += Ji + m*(np.dot(r,r)*np.eye(3)-np.outer(r,r))
        if joint is None:
            # trunk_base is the ROOT, so R_A2T fixes its frame against the
            # assembly outright: CoM offset and tensor orientation are both
            # measured, not inherited. Nothing is read back from the file, so
            # repeated runs cannot compound.
            com_t = to_trunk(com) / 1000.0                 # m, trunk frame
            J_t = R_A2T @ J @ R_A2T.T                      # tensor, trunk frame
            w, V = np.linalg.eigh(J_t)
            o = np.argsort(w)[::-1]; w, V = w[o], V[:, o]
            if np.linalg.det(V) < 0:
                V[:, 2] *= -1.0                            # keep it a rotation
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, np.ascontiguousarray(V.T.flatten()))
            out[body] = dict(mass=M/1000.0, moments=w*1e-9, com_dist=None,
                             com_vec=com_t, quat=q)
            continue
        else:
            jp = np.array(JOINT_PT[joint], float)
            if body.endswith(("_right", "_2", "bearing_roll")) or body == "hip_l_2":
                jp = jp * np.array([-1.0, 1.0, 1.0])     # mirror to the right leg
            d = float(np.linalg.norm(com - jp))/1000.0
        out[body] = dict(mass=M/1000.0, moments=np.sort(np.linalg.eigvalsh(J))[::-1]*1e-9,
                         com_dist=d)
    return out


def main() -> int:
    raise SystemExit("SUPERSEDED by cad/build_mjcf.py, which builds shapes, collisions, joints AND "
                     "full inertia tensors from the CAD together. Running this would overwrite the "
                     "exact tensors with the old rank-matched approximation.")
    stldir, robotdir = Path(sys.argv[1]), Path(sys.argv[2])
    me = measure(stldir)

    ref = mujoco.MjModel.from_xml_path(str(robotdir/"robot_walk.xml"))
    OBJ = mujoco.mjtObj
    plan = {}
    print(f"{'body':18s}{'mass g':>9}{'principal moments g.mm^2 (exact)':>38}"
          f"{'CoM mm':>9}{'was':>9}")
    print("-"*84)
    for body, v in me.items():
        bid = mujoco.mj_name2id(ref, OBJ.mjOBJ_BODY, body)
        old_I = np.sort(ref.body_inertia[bid])[::-1]
        order = np.argsort(ref.body_inertia[bid])[::-1]     # existing axis ranking
        diag = np.empty(3); diag[order] = v["moments"]       # match rank to axis
        ip = ref.body_ipos[bid]; n = np.linalg.norm(ip)
        if v.get("com_vec") is not None:
            # measured outright (trunk): take the vector AND the orientation,
            # and skip the rank-matching -- the eigenvalues already go with the
            # eigenvectors we are writing.
            newpos, newquat = v["com_vec"], v["quat"]
            diag = v["moments"]
        else:
            newpos = ip if (v["com_dist"] is None or n <= 1e-9) \
                     else (ip/n*v["com_dist"])
            newquat = ref.body_iquat[bid]
        plan[body] = dict(mass=v["mass"], pos=newpos, diag=diag, quat=newquat)
        shown = (np.linalg.norm(v["com_vec"])*1000 if v.get("com_vec") is not None
                 else (v["com_dist"]*1000 if v["com_dist"] is not None else float("nan")))
        print(f"{body:18s}{v['mass']*1000:9.1f}   "
              f"({v['moments'][0]*1e9:8.0f},{v['moments'][1]*1e9:8.0f},{v['moments'][2]*1e9:8.0f})"
              f"{shown:9.2f}{n*1000:9.2f}")

    INER = re.compile(r'<inertial\b[^/]*?/>')
    BODY = re.compile(r'<body name="([^"]+)"')
    for f in sorted(robotdir.glob("robot_*.xml")):
        lines = f.read_text().split("\n"); cur=None; n=0
        for i,ln in enumerate(lines):
            mb = BODY.search(ln)
            if mb: cur = ALIAS.get(mb.group(1), mb.group(1))
            mi = INER.search(ln)
            if mi and cur in plan:
                p = plan[cur]
                el = (f'<inertial pos="{" ".join(f"{x:.6g}" for x in p["pos"])}" '
                      f'mass="{p["mass"]:.6g}" '
                      f'quat="{" ".join(f"{x:.6g}" for x in p["quat"])}" '
                      f'diaginertia="{" ".join(f"{x:.6g}" for x in p["diag"])}"/>')
                lines[i] = ln[:mi.start()] + el + ln[mi.end():]; n += 1; cur=None
        f.write_text("\n".join(lines))
        print(f"  {f.name:44s} {n} inertials written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

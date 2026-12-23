"""One model variant, scored on the robot's 13 balance points.
usage: ev.py <checkout> <out_dir> <part friend|G|neck|all> [--front mm] [--back mm] [--dz mm] [--dx mm] [--head k]
  front/back: sole contact edge moved INWARD by this much (mm) at the toe / heel (negative = outward)
  dz: total-CoM height change (mm, put on the trunk), dx: extra total-CoM fore-aft shift (mm, on the trunk)
  head: head lever scale about the neck pitch axis (1 = model); total CoM x held (trunk compensates)
Writes <out_dir>/<part>.json."""
import sys, os, json, math, re, shutil, argparse, time
import numpy as np, mujoco

ap = argparse.ArgumentParser()
ap.add_argument("W"); ap.add_argument("out"); ap.add_argument("part")
for k in ("front", "back", "dz", "dx"):
    ap.add_argument("--" + k, type=float, default=0.0)
ap.add_argument("--head", type=float, default=1.0)
a = ap.parse_args()
sys.path.insert(0, a.W + "/scripts")
import robot_regression as rr  # noqa: E402

SRC = a.W + "/src/mjlab_microduck/robot/microduck"
D = os.path.join(a.out, "robot_" + a.part)
shutil.rmtree(D, ignore_errors=True) if not os.environ.get("KEEP") else None
shutil.copytree(SRC, D)
XML = os.path.join(D, "robot_walk_backlash_nobatt.xml")
m = mujoco.MjModel.from_xml_path(XML); d = mujoco.MjData(m)
mujoco.mj_resetData(m, d); d.qpos[:3] = 0; d.qpos[3:7] = [1, 0, 0, 0]; mujoco.mj_forward(m, d)
text = open(XML).read()
total = m.body_mass[1:].sum()


def set_pos(text, body, pos):
    pat = re.compile(r'(<body name="%s"[^>]*>.*?<inertial )pos="([^"]+)"' % body, re.S)
    mo = pat.search(text); assert mo, body
    return text[:mo.start()] + mo.group(1) + 'pos="%s"' % " ".join(f"{v:.7g}" for v in pos) + text[mo.end():]


def move_world(text, body, dw):
    b = m.body(body).id
    return set_pos(text, body, m.body_ipos[b] + d.xmat[b].reshape(3, 3).T @ dw)


rep = {}
t = m.body("trunk_base").id
dtr = np.array([a.dx, 0.0, a.dz]) / 1000.0 * total / m.body_mass[t]      # total-CoM shift carried by the trunk
if a.head != 1.0:
    heads = ("neck_pitch", "yaw_roll_motion", "jaw_soft")
    j = m.joint("neck_pitch").id
    ax, anc = d.xaxis[j], d.xanchor[j]
    ids = [m.body(h).id for h in heads]
    mh = m.body_mass[ids].sum()
    c = (m.body_mass[ids, None] * d.xipos[ids]).sum(0) / mh
    r = (c - anc) - ax * ((c - anc) @ ax)
    dw = (a.head - 1.0) * r
    for h in heads:
        text = move_world(text, h, dw)
    dtr = dtr - dw * mh / m.body_mass[t]                                   # hold the total CoM
    rep["head_lever_mm"] = [round(float(np.linalg.norm(r)) * 1000, 1), round(float(np.linalg.norm(r)) * 1000 * a.head, 1)]
if np.any(dtr):
    text = move_world(text, "trunk_base", dtr)
open(XML, "w").write(text)

if a.front or a.back:
    from scipy.spatial import ConvexHull
    for side in ("left", "right"):
        g = m.geom(f"{side}_foot_collision").id
        fb = m.geom_bodyid[g]
        fx = d.xmat[fb].reshape(3, 3).T @ np.array([1.0, 0, 0])
        mid = m.geom_dataid[g]
        V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
        # mesh_vert is in the geom (mesh) frame; geom frame -> body frame
        Rg = np.zeros(9); mujoco.mju_quat2Mat(Rg, m.geom_quat[g]); Rg = Rg.reshape(3, 3)
        Vb = V @ Rg.T + m.geom_pos[g]
        x = Vb @ fx
        lo, hi = x.min() + a.back / 1000.0, x.max() - a.front / 1000.0
        Vb2 = Vb + np.outer(np.clip(x, lo, hi) - x, fx)
        H = ConvexHull(Vb2)
        T = Vb2[H.simplices]
        cc = Vb2[H.vertices].mean(0)
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        bad = np.einsum("ij,ij->i", n, T[:, 0] - cc) < 0
        T[bad] = T[bad][:, [0, 2, 1]]
        fname = re.search(r'<mesh name="cad_foot_%s_hull" file="([^"]+)"' % side, text).group(1)
        path = os.path.join(D, "assets", fname)
        with open(path, "wb") as f:
            f.write(b"\0" * 80); f.write(np.uint32(len(T)).tobytes())
            for tri in T:
                nn = np.cross(tri[1] - tri[0], tri[2] - tri[0]); nn = nn / (np.linalg.norm(nn) + 1e-12)
                f.write(np.concatenate([nn, tri.reshape(-1)]).astype("<f4").tobytes()); f.write(b"\0\0")
        rep[f"{side}_sole_x_mm"] = [round(x.min() * 1000, 1), round(x.max() * 1000, 1), round(lo * 1000, 1), round(hi * 1000, 1)]
        # the XML geom has no pos/quat: the STL file frame is the foot body frame

m2 = mujoco.MjModel.from_xml_path(XML); d2 = mujoco.MjData(m2)
mujoco.mj_resetData(m2, d2); mujoco.mj_forward(m2, d2)
rep["total_com_mm_joint_zero"] = np.round(d2.subtree_com[1] * 1000 - d2.xpos[1] * 1000, 2).tolist()
rep["total_g"] = round(float(m2.body_mass[1:].sum()) * 1000, 1)
scene = os.path.join(D, "scene_walk_backlash_nobatt.xml")


def neck_tip(sim):
    """deploy/charrun.py necktip: G still, neck forward 2 deg steps to 30 then 1 deg, 0.5 s glide + 2 s hold;
    runaway = pitch rate > 0.6 rad/s for 3 ticks or pitch > |lean| + 10 deg from the reference."""
    iN = sim.j("neck_pitch")
    sim.reset(); sim.hold(3.0)
    sim.mean_pitch_roll(5.0)
    base = sim.pose.copy()
    ref = sim.mean_pitch_roll(1.0)[0]
    room = min(80.0, math.degrees(base[iN] - sim.m.jnt_range[sim.m.joint("neck_pitch").id][0]))
    lean, tip = 0.0, None
    try:
        while lean < room - 1e-9:
            lean = min(room, lean + (2.0 if lean < 30.0 - 1e-9 else 1.0))
            sim.watch = ("pitch", ref, lean + 10.0)
            q = base.copy(); q[iN] -= math.radians(lean)
            sim.glide(q, 0.5); sim.hold(2.0)
    except rr.Tipped:
        tip = -lean
    sim.watch = None
    return tip


t0 = time.time()
res = dict(params=vars(a), rep=rep)
if a.part in ("friend", "G"):
    sim = rr.StandSim(scene=scene, pose=a.part)
    res["tips"] = rr.tip_windows(sim); res["still"] = rr.still_pose(sim)
elif a.part == "neck":
    sim = rr.StandSim(scene=scene, pose="G")
    res["neck_tip"] = neck_tip(sim); res["still"] = rr.still_pose(sim)
res["secs"] = round(time.time() - t0)
shutil.rmtree(D, ignore_errors=True) if not os.environ.get("KEEP") else None
json.dump(res, open(os.path.join(a.out, a.part + ".json"), "w"), indent=1, default=float)
print("DONE", a.out, a.part, res["secs"])

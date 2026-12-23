"""Weighing poses for charrun parts wsquat / wlean / wsway (2026-12-22), solved on the sim model, sagittal IK only.

M0 = pose G with the two legs made mirror images in the sagittal plane: G's feet differ by 3.6 mm in x, 3.2 mm in z
and 1.0 deg in sole pitch (trunk frame), so on a flat table one sole is on an edge and the two-leg torque pair
L - R is not determinate. Each leg's hip pitch, knee and ankle are solved so both foot sites sit at the mean x, z and
the mean sole pitch; hip yaw/roll, the neck and the head stay at G.
Lean poses: the feet's targets rotated about the whole-robot CoM (sagittal) by -lean, so the trunk pitches by +lean
(IMU pitch +lean) while the CoM stays over the same point of the soles. Squat 'deep': both feet moved |DZ_MM| closer to the trunk
along the ground normal (the trunk lowers; G is only 11 mm short of straight legs).
Run: md_rev_wt/.venv/bin/python deploy/make_weigh_poses.py  (from microduck_rl/)"""
import json, os, numpy as np, mujoco
HERE = os.path.dirname(os.path.abspath(__file__))
XML = os.path.join(HERE, "../../md_rev_wt/src/mjlab_microduck/robot/microduck/robot_walk_nobatt.xml")
LEANS_DEG = (-8.0, 0.0, 8.0)
DZ_MM = -15.0   # negative = feet 15 mm closer to the trunk: a DEEPER crouch (G is 11 mm short of a straight leg)
m = mujoco.MjModel.from_xml_path(XML); d = mujoco.MjData(m)
G = json.load(open(os.path.join(HERE, "pose_G.json")))
names = G["joint_names"]; q0 = dict(zip(names, G["q_rad"]))
def setq(q):
    d.qpos[:] = 0; d.qpos[3] = 1
    for n, v in q.items():
        d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
    mujoco.mj_kinematics(m, d)
def foot(q, s):
    setq(q); i = m.site(f"{s}_foot").id; R = d.site_xmat[i].reshape(3, 3)
    return np.array([d.site_xpos[i][0], d.site_xpos[i][2], np.arctan2(R[0, 2], R[2, 2])])
def com(q):
    setq(q); return (m.body_mass[1:, None] * d.xipos[1:]).sum(0) / m.body_mass[1:].sum()
def ik(q, s, target):
    q = dict(q); js = [f"{s}_hip_pitch", f"{s}_knee", f"{s}_ankle"]
    for _ in range(300):
        e = target - foot(q, s)
        if np.abs(e[:2]).max() < 1e-6 and abs(e[2]) < 1e-6: break
        J = np.zeros((3, 3))
        for k, j in enumerate(js):
            qq = dict(q); qq[j] += 1e-6; J[:, k] = (foot(qq, s) - foot(q, s)) / 1e-6
        dq = np.clip(np.linalg.lstsq(J, e, rcond=None)[0], -0.05, 0.05)   # damped: <= 2.9 deg per step
        for k, j in enumerate(js): q[j] += dq[k]
    return q, float(np.abs(target - foot(q, s)).max())
def Ry2(a, v):  # rotate (x, z) by the trunk-frame rotation Ry(a)
    c, s_ = np.cos(a), np.sin(a); return np.array([c * v[0] + s_ * v[1], -s_ * v[0] + c * v[1]])
fL, fR = foot(q0, "left"), foot(q0, "right")
tgt = (fL + fR) / 2
M0 = dict(q0); res = {}
for s in ("left", "right"):
    M0, res[s] = ik(M0, s, tgt)
c0 = com(M0); cxz = np.array([c0[0], c0[2]])
def ground_offset(q, a):
    """CoM ahead of the mean foot site, measured along the ground (the ground is the trunk frame rotated by Ry(a))."""
    setq(q); f = (d.site_xpos[m.site("left_foot").id] + d.site_xpos[m.site("right_foot").id]) / 2
    r = com(q) - f
    return float(np.cos(a) * r[0] - np.sin(a) * r[2])     # ground x in the trunk frame = Ry(a) ex = (cos a, 0, -sin a)
OFF0 = ground_offset(M0, 0.0)
out = {"_doc": __doc__.split("\n")[0], "joint_names": names, "G_feet_xz_pitch_mm_deg": {
    "left": [fL[0] * 1e3, fL[1] * 1e3, np.degrees(fL[2])], "right": [fR[0] * 1e3, fR[1] * 1e3, np.degrees(fR[2])]},
    "leans_deg": list(LEANS_DEG), "dz_mm": DZ_MM, "poses": {}}
def put(name, q, lean, ik_err):
    out["poses"][name] = {"q_rad": [float(q[n]) for n in names], "trunk_pitch_change_deg": lean,
                          "com_ahead_of_feet_mm": 1e3 * ground_offset(q, -np.radians(lean)),
                          "ik_err": ik_err, "com_trunk_mm": [float(x * 1e3) for x in com(q)]}
put("M0", M0, 0.0, max(res.values()))
for lean in LEANS_DEG:
    a = -np.radians(lean)
    for tag, dz in (("low", 0.0), ("deep", DZ_MM / 1e3)):
        shift = 0.0
        for _ in range(4):        # legs move the CoM a few mm: slide the feet (along the ground) until it is back
            q = dict(M0); err = 0.0
            for s in ("left", "right"):
                p = tgt.copy(); p[1] -= dz; p[0] += shift       # closer to the trunk along its z (deep crouch)...
                xz = cxz + Ry2(a, p[:2] - cxz)                  # ...then the whole ground rotated about the CoM
                q, e = ik(q, s, np.array([xz[0], xz[1], tgt[2] + a]))   # sole pitch rotates with the ground (+a)
                err = max(err, e)
            shift += ground_offset(q, a) - OFF0                # feet forward = CoM less far ahead
        put(f"lean{lean:+.0f} {tag}", q, lean, err)
# check: sole pitch relative to the rotated ground is the same as at M0 for every pose
for k, v in out["poses"].items():
    q = dict(zip(names, v["q_rad"])); fl, fr = foot(q, "left"), foot(q, "right")
    v["sole_pitch_deg"] = [float(np.degrees(fl[2])), float(np.degrees(fr[2]))]
json.dump(out, open(os.path.join(HERE, "pose_weigh.json"), "w"), indent=1)
for k, v in out["poses"].items():
    dq = {n: np.degrees(v["q_rad"][i] - M0[n]) for i, n in enumerate(names) if abs(v["q_rad"][i] - M0[n]) > 1e-9}
    print(f"{k:12s} ik {v['ik_err']:.1e} com+{v['com_ahead_of_feet_mm']:.1f}mm sole {v['sole_pitch_deg'][0]:+.2f}/{v['sole_pitch_deg'][1]:+.2f} "
          + " ".join(f"{n.replace('left_','L').replace('right_','R')}{x:+.1f}" for n, x in dq.items()))
print("G feet", out["G_feet_xz_pitch_mm_deg"])

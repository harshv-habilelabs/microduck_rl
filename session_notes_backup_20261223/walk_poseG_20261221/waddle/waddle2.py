"""Scripted waddle in place, deployment-style sim (robot_regression.StandSim: Feetech BAM ST3215 model as trained,
command delay, encoder through backlash, elliptic contact).
Motion: after a 2 s glide-in of the amplitudes, 20 s judged:
  weight shift: the SAME hip-roll offset on both legs, A sin(2 pi t / T) (moves the trunk sideways; this robot has no
  ankle-roll joint), and a foot lift: the left foot rises h (IK at the pose: foot level, same x) in a raised-cosine
  window of 0.3 T centred at cycle fraction c; the right foot at c + 0.5.
Per run: clearance of the lifted foot = its lowest sole point, max over each lift window (median and min over the
judged lifts); peak |trunk roll| / |pitch| (IMU); stays up 20 s; p95 lag (command sent - encoder) of knees and hip rolls;
trunk drift.
Poses: G (the walk's pose G), k10 / k20 (knees 10 / 20 deg straighter, hip pitch + ankle re-solved so each foot keeps its
x under the trunk and stays level; trunk lifted so the soles touch).
usage: waddle.py <checkout> <out.json> <pose G|k10|k20> [workers] ; env QUICK=n runs the first n grid points"""
import sys, os, json, math, itertools, io, contextlib
import numpy as np
W, OUT, POSE = sys.argv[1], sys.argv[2], sys.argv[3]
NW = int(sys.argv[4]) if len(sys.argv) > 4 else 4
sys.path.insert(0, W + "/scripts"); sys.path.insert(0, W + "/src")
import mujoco
SCENE = W + "/src/mjlab_microduck/robot/microduck/scene_walk_backlash_nobatt.xml"
PLAIN = W + "/src/mjlab_microduck/robot/microduck/scene_walk_nobatt.xml"
SIDES = ("left", "right")


def fk_model():
    mm = mujoco.MjModel.from_xml_path(PLAIN)
    return mm, mujoco.MjData(mm)


def set_pose(mm, dd, q, z, pitch):
    mujoco.mj_resetData(mm, dd)
    dd.qpos[:3] = [0, 0, z]
    dd.qpos[3:7] = [math.cos(pitch / 2), 0, math.sin(pitch / 2), 0]
    for n, v in q.items():
        dd.qpos[mm.jnt_qposadr[mm.joint(n).id]] = v
    mujoco.mj_forward(mm, dd)


def lowest_sole(mm, dd):
    z = []
    for s in SIDES:
        g = mm.geom(f"{s}_foot_collision").id
        mid = mm.geom_dataid[g]
        V = mm.mesh_vert[mm.mesh_vertadr[mid]:mm.mesh_vertadr[mid] + mm.mesh_vertnum[mid]]
        z.append(((dd.geom_xmat[g].reshape(3, 3) @ V.T).T + dd.geom_xpos[g])[:, 2].min())
    return min(z)


def foot_pitch(R):
    return math.atan2(R[0, 2], R[2, 2])


def leg_ik(mm, dd, side, free, target):
    """Damped Newton on a numerical Jacobian (steps <= 0.05 rad) over the `free` joints so that
    target(p0, R0, p, R) = 0 for the foot site; p0, R0 = the site at the start."""
    site = mm.site(f"{side}_foot").id
    p0, R0 = dd.site_xpos[site].copy(), dd.site_xmat[site].reshape(3, 3).copy()
    adr = [mm.jnt_qposadr[mm.joint(j).id] for j in free]

    def err():
        mujoco.mj_forward(mm, dd)
        return np.asarray(target(p0, R0, dd.site_xpos[site].copy(), dd.site_xmat[site].reshape(3, 3).copy()))
    for _ in range(300):
        e = err()
        if np.abs(e).max() < 1e-7:
            break
        J = np.zeros((len(e), len(adr)))
        for i, a in enumerate(adr):
            dd.qpos[a] += 1e-6
            J[:, i] = (err() - e) / 1e-6
            dd.qpos[a] -= 1e-6
        dx = -np.linalg.lstsq(J, e, rcond=None)[0]
        dx *= min(1.0, 0.05 / max(1e-12, np.abs(dx).max()))
        for a, v in zip(adr, dx):
            dd.qpos[a] += v
    e = err()
    assert np.abs(e).max() < 1e-4, (side, e)
    return {j: float(dd.qpos[mm.jnt_qposadr[mm.joint(j).id]]) for j in free}


def make_pose(name):
    with contextlib.redirect_stdout(io.StringIO()):
        import robot_regression as rr
    q, pitch, z = rr.POSES["G"]
    q = dict(q)
    if name == "G":
        return q, pitch, z
    dk = math.radians(float(name[1:]))
    mm, dd = fk_model()
    set_pose(mm, dd, q, z, pitch)
    low0 = lowest_sole(mm, dd)
    for s in SIDES:
        k = f"{s}_knee"
        sign = 1.0 if q[k] > 0 else -1.0
        site = mm.site(f"{s}_foot").id
        p0, R0 = dd.site_xpos[site].copy(), dd.site_xmat[site].reshape(3, 3).copy()
        dd.qpos[mm.jnt_qposadr[mm.joint(k).id]] -= sign * dk          # straighten the knee
        mujoco.mj_forward(mm, dd)
        q.update(leg_ik(mm, dd, s, [f"{s}_hip_pitch", f"{s}_ankle"],
                        lambda _p, _R, p, R, p0=p0, R0=R0: np.r_[p[0] - p0[0], foot_pitch(R) - foot_pitch(R0)]))
        q[k] = float(dd.qpos[mm.jnt_qposadr[mm.joint(k).id]])
    set_pose(mm, dd, q, z, pitch)
    return q, pitch, z - (lowest_sole(mm, dd) - low0)


def lift_offsets(q, z, pitch, h):
    mm, dd = fk_model()
    off = {}
    for s in SIDES:
        set_pose(mm, dd, q, z, pitch)
        js = [f"{s}_hip_pitch", f"{s}_knee", f"{s}_ankle"]
        sol = leg_ik(mm, dd, s, js, lambda p0, R0, p, R: np.r_[p[0] - p0[0], p[2] - p0[2] - h, foot_pitch(R) - foot_pitch(R0)])
        off[s] = np.array([sol[j] - q[j] for j in js])
    return off


def run(args):
    T, A_deg, h_mm, c = args
    with contextlib.redirect_stdout(io.StringIO()):
        import robot_regression as rr
        q, pitch, z = POSEDEF
        rr.POSES["X"] = (q, pitch, z)
        sim = rr.StandSim(scene=SCENE, pose="X")
    m, d = sim.m, sim.d
    off = lift_offsets(q, z, pitch, h_mm / 1000)
    li = {s: [sim.j(f"{s}_hip_pitch"), sim.j(f"{s}_knee"), sim.j(f"{s}_ankle")] for s in SIDES}
    ri = {s: sim.j(f"{s}_hip_roll") for s in SIDES}
    sole = {s: m.geom(f"{s}_foot_collision").id for s in SIDES}

    def sole_z(g):
        mid = m.geom_dataid[g]
        V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        return ((d.geom_xmat[g].reshape(3, 3) @ V.T).T + d.geom_xpos[g])[:, 2].min()
    sim.reset()
    sim.hold(1.0)
    base = sim.pose.copy()
    A = math.radians(A_deg)
    w = 0.3 * T
    xy0 = d.qpos[:2].copy()
    RAMP, JUDGE = 2.0, 20.0
    lifts = {s: [] for s in SIDES}
    floor = 0
    weight = float(m.body_subtreemass[1]) * 9.81
    gsole = {sole[s]: s for s in SIDES}
    f6 = np.zeros(6)
    def foot_load():
        F = {s: 0.0 for s in SIDES}; V = {s: 0.0 for s in SIDES}
        for ci in range(d.ncon):
            c_ = d.contact[ci]
            s_ = gsole.get(c_.geom1) or gsole.get(c_.geom2)
            if s_ is None: continue
            mujoco.mj_contactForce(m, d, ci, f6); F[s_] += f6[0]
        return F
    loads = {s: [] for s in SIDES}; slipv = {s: [] for s in SIDES}; rolls = []; tj = []
    fid = {s: m.site(f"{s}_foot").id for s in SIDES}
    prevf = {s: None for s in SIDES}
    cur = {s: None for s in SIDES}
    roll_pk = pitch_pk = 0.0
    kerr, rerr = [], []
    fell, t = False, 0.0
    for k in range(int((RAMP + JUDGE) / 0.02)):
        t = k * 0.02
        g = min(1.0, t / RAMP)
        qc = base.copy()
        for s in SIDES:
            qc[ri[s]] += g * A * math.sin(2 * math.pi * t / T)
        u = {}
        for i, s in enumerate(SIDES):
            ph = ((t / T - c - 0.5 * i + 0.5) % 1.0 - 0.5) * T      # time from this foot's lift centre
            u[s] = 0.5 * (1 + math.cos(2 * math.pi * ph / w)) if abs(ph) < w / 2 else 0.0
            qc[li[s]] += g * u[s] * off[s]
        sim.tick(qc)
        p, r = sim.pitch_roll()
        if abs(p) > 45 or abs(r) > 45 or d.qpos[2] < 0.5 * z:
            fell = True
            break
        if t >= RAMP:
            roll_pk, pitch_pk = max(roll_pk, abs(r)), max(pitch_pk, abs(p))
            F = foot_load(); rolls.append(r); tj.append(t)
            for s in SIDES:
                loads[s].append(F[s] / weight)
                pf = d.site_xpos[fid[s]][:2].copy()
                if prevf[s] is not None: slipv[s].append(float(np.linalg.norm(pf - prevf[s])) / 0.02)
                prevf[s] = pf
            for s in SIDES:
                kerr.append(abs(qc[li[s][1]] - d.qpos[sim.qadr[li[s][1]]]))
                rerr.append(abs(qc[ri[s]] - d.qpos[sim.qadr[ri[s]]]))
                if u[s] > 0:
                    cur[s] = max(cur[s] if cur[s] is not None else -1e9, sole_z(sole[s]))
                elif cur[s] is not None:
                    lifts[s].append(1000 * cur[s])
                    cur[s] = None
    allv = lifts["left"] + lifts["right"]
    # per cycle: min load fraction of each foot; foot path length per cycle (slide)
    unl, slide = [], []
    n = int(round(T / 0.02))
    for s in SIDES:
        L_ = np.array(loads[s]); S_ = np.array(slipv[s])
        for k0 in range(0, len(L_) - n + 1, n):
            unl.append(L_[k0:k0 + n].min()); slide.append(1000 * S_[k0:min(k0 + n, len(S_))].sum() * 0.02)
    if rolls:
        w_ = 2 * math.pi / T; tt = np.array(tj); A_ = np.c_[np.cos(w_ * tt), np.sin(w_ * tt), np.ones_like(tt)]
        cc = np.linalg.lstsq(A_, np.array(rolls), rcond=None)[0]; roll_amp = math.hypot(cc[0], cc[1])
    else:
        roll_amp = None
    return dict(T=T, sway_deg=A_deg, lift_mm=h_mm, c=c, fell=fell, t_fell=round(t, 2) if fell else None,
                clear_med_mm=round(float(np.median(allv)), 1) if allv else None,
                clear_min_mm=round(float(np.min(allv)), 1) if allv else None,
                clear_L_R=[round(float(np.median(lifts[s])), 1) if lifts[s] else None for s in SIDES],
                roll_pk=round(roll_pk, 1), pitch_pk=round(pitch_pk, 1),
                knee_lag_p95=round(math.degrees(float(np.percentile(kerr, 95))), 1) if kerr else None,
                roll_lag_p95=round(math.degrees(float(np.percentile(rerr, 95))), 1) if rerr else None,
                drift_mm=round(1000 * float(np.linalg.norm(d.qpos[:2] - xy0))),
                dx_mm=round(1000 * float(d.qpos[0] - xy0[0])), dy_mm=round(1000 * float(d.qpos[1] - xy0[1])),
                roll_amp=round(roll_amp, 2) if roll_amp is not None else None,
                unload_med=round(float(np.median(unl)), 3) if unl else None,
                unload_frac20=round(float(np.mean(np.array(unl) < 0.2)), 2) if unl else None,
                slide_mm_cyc=round(float(np.median(slide)), 1) if slide else None)


POSEDEF = make_pose(POSE)
GRID = list(itertools.product((0.8, 1.0, 1.2), (4, 6, 8, 12, 16), (0, 5, 10, 15), (0.0, 0.125, 0.25, 0.375)))
if __name__ == "__main__":
    import multiprocessing as mp
    grid = GRID[: int(os.environ["QUICK"])] if os.environ.get("QUICK") else GRID
    q, pitch, z = POSEDEF
    print("pose", POSE, {k: round(math.degrees(v), 1) for k, v in q.items() if "left" in k}, "spawn z", round(z, 4), flush=True)
    with mp.get_context("fork").Pool(NW) as pool:
        res = []
        for i, r in enumerate(pool.imap(run, grid, chunksize=1)):
            res.append(r)
            json.dump(dict(pose=POSE, pose_deg={k: round(math.degrees(v), 2) for k, v in q.items()}, spawn_z=z,
                           done=len(res), of=len(grid), runs=res), open(OUT, "w"), indent=1)
    print("done", len(res), flush=True)

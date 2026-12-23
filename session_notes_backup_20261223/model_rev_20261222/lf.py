"""Loaded + air refit of the ST3215-HS model. Params p: absolute BAM values (kt, R, armature, friction_base,
friction_viscous, load_friction_*), applied on top of motors/st3215hs.json, in BOTH sims:
  air  : scripts/servo_char_fit (Dec 20 hung-in-air, train blocks), kp = 32 (error gain carries KP_SCALE)
  table: robot_regression.StandSim(pose G) replaying robot_logs/char_20261222_130057 goals (hip yaw sign-corrected)
"""
import csv, json, os, sys, time, contextlib, io
import numpy as np
W = open("/private/tmp/claude-501/s/137930389786/scratchpad/fit13/W").read().strip()
sys.path.insert(0, W + "/scripts")
import mujoco
import robot_regression as rr
LOG = W + "/../microduck_rl/robot_logs/char_20261222_130057_full.csv"
BAMKEYS = None
SHIPPED = json.load(open(W + "/src/mjlab_microduck/motors/st3215hs.json"))
KT = SHIPPED["kt"]; VIN = 12.1

def R_for(counts_per_nm):          # duty 1.0 = 1000 counts -> torque kt*vin/R
    return KT * VIN * counts_per_nm / 1000.0

# ------------------------------------------------------------------ table log
_T = None
def table():
    global _T
    if _T is None:
        R = list(csv.DictReader(open(LOG)))
        names = [k[4:] for k in R[0] if k.startswith("cmd_")]
        f = lambda k: np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in R])
        cmd = np.stack([f("cmd_" + n) for n in names], 1); q = np.stack([f("q_" + n) for n in names], 1)
        ld = np.stack([f("load_" + n) for n in names], 1)
        for n in ("left_hip_yaw", "right_hip_yaw"):       # robot map sign, user 2026-12-22
            j = names.index(n); cmd[:, j] *= -1; q[:, j] *= -1; ld[:, j] *= -1
        g = np.stack([f("g_body_x"), f("g_body_y"), f("g_body_z")], 1)
        _T = dict(names=names, lab=np.array([r["label"] for r in R]), t=f("t_read"), cmd=cmd, q=q, ld=ld,
                  pitch=np.degrees(np.arctan2(g[:, 0], -g[:, 2])))
    return _T

def apply(bm, m, idx_dofs, act_ids, p):
    prm = bm.get_parameters()
    for k, v in SHIPPED.items():
        if k in prm: prm[k].value = v
    for k, v in p.items():
        if k in prm: prm[k].value = float(v)
    m.dof_armature[idx_dofs] = bm.armature.value
    bm.actuator.kp = 32.0 * p.get("kp_rel", 1.0)     # relative to the shipped P law (error gain carries KP_SCALE)
    lim = bm.actuator.vin * bm.kt.value / bm.R.value
    for a in act_ids: m.actuator_forcerange[a] = (-lim, lim)

def stand(p):
    with contextlib.redirect_stdout(io.StringIO()):
        sim = rr.StandSim(pose="G")
    ctrl, idx = sim.bam.parts[0]
    m = sim.m
    dofs = [m.jnt_dofadr[m.joint(sim.names[i]).id] for i in idx]
    acts = [m.actuator(sim.names[i]).id for i in idx]   # actuator names = joint names here
    apply(ctrl.model, m, dofs, acts, p)
    mujoco.mj_setConst(m, sim.d)
    sim.reset()
    return sim

def run_rows(sim, rows):
    """replay goal rows (50 Hz), holding through gaps; returns per-row encoder deg, duty counts, pitch deg"""
    T = table(); names = sim.names
    col = [T["names"].index(n) for n in names]
    ctrl, idx = sim.bam.parts[0]
    enc = np.zeros((len(rows), len(names))); duty = np.full((len(rows), len(names)), np.nan); pitch = np.zeros(len(rows))
    bl = []
    for n in names:
        jid = mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_JOINT, f"passive_{n}_backlash")
        bl.append(sim.m.jnt_qposadr[jid] if jid >= 0 else -1)
    last = sim.q_cmd.copy(); tprev = None
    for k, i in enumerate(rows):
        c = np.radians(T["cmd"][i, col]); c = np.where(np.isnan(c), last, c); last = c
        if tprev is not None and T["t"][i] - tprev > 0.03:
            sim.q_cmd = last.copy(); sim.hold(T["t"][i] - tprev - 0.02)
        tprev = T["t"][i]
        sim.tick(c)
        d = sim.d
        for kk, n in enumerate(names):
            enc[k, kk] = d.qpos[sim.qadr[kk]] + (d.qpos[bl[kk]] if bl[kk] >= 0 else 0.0)
        pd = getattr(ctrl.model.actuator, "prev_duty", None)
        if pd is not None: duty[k, idx] = np.asarray(pd).ravel() * 1000.0
        pitch[k] = sim.pitch_roll()[0]
    return np.degrees(enc), duty, pitch

def rows_between(a, b, after=0):
    T = table(); lab = T["lab"]
    i0 = next(i for i in range(after, len(lab)) if lab[i] == a)
    i1 = max(i for i in range(i0, len(lab)) if lab[i] == b)
    return np.arange(i0, i1 + 1)

SQUAT = ("wsquat G -> M0", "wsquat M0 -> G")
RISES = [("wsquat sit", "wsquat G settle", 0), ("wsquat sit at end", "wlean G settle", 0),
         ("wlean sit at end", "wsway G settle", 0)]

def replay_table(p, which="squat"):
    sim = stand(p); sim.hold(2.0)
    if which == "squat":
        rows = rows_between(*SQUAT)
        return rows, run_rows(sim, rows)
    out = []
    for a, b, _ in RISES:
        rows = rows_between(a, b)
        sim2 = stand(p); sim2.hold(2.0)
        out.append((rows, run_rows(sim2, rows)))
    return out

# ------------------------------------------------------------------ metrics
TJ = ("left_knee", "right_knee", "left_hip_pitch", "right_hip_pitch", "left_ankle", "right_ankle")
def squat_bins(rows, sim_out, NB=6):
    """per lean, joint, pass, knee bin: robot vs sim duty and (cmd - q) error"""
    T = table(); enc, duty, _ = sim_out; names = T["names"]
    lab = T["lab"][rows]; cmd = T["cmd"][rows]; rq = T["q"][rows]; rld = T["ld"][rows]
    sn = rr.StandSim.__init__.__defaults__  # noqa
    out = []
    x = rq[:, names.index("left_knee")]
    for lean in (-8, 0, 8):
        dn = np.where(np.char.startswith(lab.astype(str), f"wsquat lean{lean:+d} down"))[0]
        up = np.where(np.char.startswith(lab.astype(str), f"wsquat lean{lean:+d} up"))[0]
        edges = np.linspace(*np.nanpercentile(x[np.r_[dn, up]], [3, 97]), NB + 1)
        for jn in TJ:
            j = names.index(jn)
            for ps, ii in (("down", dn), ("up", up)):
                for b in range(NB):
                    s = ii[(x[ii] >= edges[b]) & (x[ii] < edges[b + 1])]
                    if len(s) < 5: continue
                    out.append(dict(lean=lean, joint=jn, pas=ps, bin=b,
                                    rd=np.nanmean(rld[s, j]), sd=np.nanmean(duty[s, j]),
                                    re=np.nanmean(cmd[s, j] - rq[s, j]), se=np.nanmean(cmd[s, j] - enc[s, j])))
    return out

def holds(rows, sim_out):
    T = table(); enc, duty, _ = sim_out; names = T["names"]; lab = T["lab"][rows]
    out = []
    for l in ("wsquat M0 settle", "wsquat lean-8 settle", "wsquat lean+0 settle", "wsquat lean+8 settle",
              "wsquat lean-8 M0", "wsquat lean+0 M0", "wsquat lean+8 M0", "wsquat M0 end"):
        s = np.where(lab == l)[0]
        if len(s) == 0: continue
        for jn in TJ:
            j = names.index(jn)
            out.append(dict(seg=l, joint=jn, re=np.nanmean(T["cmd"][rows][s, j] - T["q"][rows][s, j]),
                            se=np.nanmean(T["cmd"][rows][s, j] - enc[s, j]),
                            rd=np.nanmean(T["ld"][rows][s, j]), sd=np.nanmean(duty[s, j])))
    return out

def stuck(c, q, win=5):
    """fraction of 0.1 s windows in which the goal moves > 0.5 deg but the joint < 0.1 deg (stick)"""
    n = (len(c) // win) * win
    dc = np.abs(c[win:n:win] - c[0:n - win:win]); dq = np.abs(q[win:n:win] - q[0:n - win:win])
    mv = dc > 0.5
    return float(np.mean(dq[mv] < 0.1)) if mv.any() else float("nan")

def rise_stats(rows, sim_out):
    T = table(); enc, duty, pitch = sim_out; names = T["names"]; lab = T["lab"][rows]
    s = np.where(lab == next(l for l in dict.fromkeys(lab) if "rise sit -> G" in l))[0]
    r = {}
    for jn in ("left_knee", "right_knee"):
        j = names.index(jn)
        rq, sq = T["q"][rows][s, j], enc[s, j]
        hp = lambda x: x - np.convolve(np.r_[x[0], x[0], x, x[-1], x[-1]], np.ones(5) / 5, "valid")
        r[jn] = dict(err_robot=np.nanmean(T["cmd"][rows][s, j] - rq), err_sim=np.nanmean(T["cmd"][rows][s, j] - sq),
                     duty_robot=np.nanmean(T["ld"][rows][s, j]), duty_sim=np.nanmean(duty[s, j]),
                     q_rms=float(np.sqrt(np.nanmean((sq - rq) ** 2))),
                     jerk_robot=float(np.sqrt(np.nanmean(hp(rq) ** 2))), jerk_sim=float(np.sqrt(np.nanmean(hp(sq) ** 2))),
                     stuck_robot=stuck(T["cmd"][rows][s, j], rq), stuck_sim=stuck(T["cmd"][rows][s, j], sq))
    rp = T["pitch"][rows][s]
    r["pitch"] = dict(robot=float(np.nanmax(np.abs(rp - rp[0]))), sim=float(np.max(np.abs(pitch[s] - pitch[s][0]))))
    return r

def pair_bins(bins):
    """mirrored pair mean (R - L) / 2 per lean, joint type, pass, bin: the load share between the feet in double
    support is indeterminate (and the sim's lateral CoM is not the robot's); the pair mean is not"""
    out = []
    for x in bins:
        if not x["joint"].startswith("left_"): continue
        y = next(z for z in bins if z["joint"] == "right_" + x["joint"][5:] and z["lean"] == x["lean"] and z["pas"] == x["pas"] and z["bin"] == x["bin"])
        out.append(dict(lean=x["lean"], joint=x["joint"][5:], pas=x["pas"], bin=x["bin"],
                        **{k: (y[k] - x[k]) / 2 for k in ("rd", "sd", "re", "se")}))
    return out

def table_loss(bins, sig_d=15.0, sig_e=0.3):
    e = [((b["sd"] - b["rd"]) / sig_d) ** 2 + ((b["se"] - b["re"]) / sig_e) ** 2 for b in pair_bins(bins) if np.isfinite(b["rd"])]
    return float(np.sqrt(np.mean(e)))

# ------------------------------------------------------------------ air
_A = None
def air(p, sub=1):
    global _A
    import servo_char_fit as scf
    if _A is None:
        L = scf.load_char(W + "/../microduck_rl/robot_logs/char_20261220_144029_full.csv"); bl = scf.blocks(L)
        with contextlib.redirect_stdout(io.StringIO()):
            rp = scf.CharReplay()
        _A = (scf, L, bl, rp)
    scf, L, bl, rp = _A
    q = dict(p); q.setdefault("load_friction_scale", 1.0); q["kp_scale"] = p.get("kp_rel", 1.0)
    q.setdefault("delay_ms", 12.790014469419194); q.setdefault("duty_slew", 7.705453733811314); q.setdefault("max_current", 1.5)
    train = [b for b in bl if b["role"] == "train"][::sub]
    valid = [b for b in bl if b["role"] == "valid"]
    st = scf.simulate(rp, L, train, q)
    out = dict(train=scf.train_loss(L, train, st))
    return out, (scf, L, train, st)

def air_valid(p):
    scf, L, bl, rp = _A or (air(p) and _A)
    q = dict(p); q.setdefault("load_friction_scale", 1.0); q["kp_scale"] = p.get("kp_rel", 1.0)
    q.setdefault("delay_ms", 12.790014469419194); q.setdefault("duty_slew", 7.705453733811314); q.setdefault("max_current", 1.5)
    valid = [b for b in bl if b["role"] == "valid"]
    sv = scf.simulate(rp, L, valid, q)
    return scf.train_loss(L, valid, sv)

def hold_slopes(p):
    """static compliance: (cmd - q) against duty over every hold of the squat + rise replays, per joint (robot and
    sim), slope deg per 100 counts; the per-joint calibration offset is the intercept and drops out"""
    T = table(); names = T["names"]
    segs = []
    rows, out = replay_table(p); segs.append((rows, out))
    segs += replay_table(p, "rises")
    res = {}
    for jn in TJ:
        j = names.index(jn); R_, S_ = [], []
        for rows, (enc, duty, _) in segs:
            lab = T["lab"][rows]
            for l in dict.fromkeys(lab):
                if not ("settle" in l or l.endswith(" M0") or l.endswith("M0 end")): continue
                s = np.where(lab == l)[0]
                if len(s) < 20: continue
                s = s[len(s) // 2:]
                c = T["cmd"][rows][s, j]
                R_.append((np.nanmean(T["ld"][rows][s, j]), np.nanmean(c - T["q"][rows][s, j])))
                S_.append((np.nanmean(duty[s, j]), np.nanmean(c - enc[s, j])))
        R_, S_ = np.array(R_), np.array(S_)
        fr = np.polyfit(R_[:, 0], R_[:, 1], 1); fs = np.polyfit(S_[:, 0], S_[:, 1], 1)
        res[jn] = dict(n=len(R_), robot_slope=100 * fr[0], robot_off=fr[1], sim_slope=100 * fs[0], sim_off=fs[1],
                       robot_duty_span=float(np.ptp(R_[:, 0])), sim_duty_span=float(np.ptp(S_[:, 0])),
                       robot_err_span=float(np.ptp(R_[:, 1])), sim_err_span=float(np.ptp(S_[:, 1])))
    return res

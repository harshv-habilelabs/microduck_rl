"""Replay the robot's logged side/fore-aft sway commands (char_20261221_143440, on the table, pose G) in the
deployment-style sim and compare, per segment, steady cycles only: fundamental amplitude and phase (vs the hip-roll /
ankle command) of encoder hip roll, knee, ankle and IMU roll / pitch; robot vs sim.
usage: sway_replay.py <checkout> <log_full.csv> <log_events.csv> <out.json>"""
import sys, csv, json, math, io, contextlib, re
import numpy as np
W, FULL, EV, OUT = sys.argv[1:5]
sys.path.insert(0, W + "/scripts"); sys.path.insert(0, W + "/src")
with contextlib.redirect_stdout(io.StringIO()):
    import robot_regression as rr
SCENE = W + "/src/mjlab_microduck/robot/microduck/scene_walk_backlash_nobatt.xml"
rows = list(csv.DictReader(open(FULL)))
names = None
segs = []
for r in csv.DictReader(open(EV)):
    if r["kind"] == "sway_start":
        m = re.match(r"sway (\S+) T([\d.]+): .* ramp (\d+) cycles, (\d+) steady", r["text"])
        segs.append(dict(name=f"{m[1]} T{m[2]}", kind=m[1], T=float(m[2]), ramp=int(m[3]), steady=int(m[4]), t0=float(r["t"])))
    if r["kind"] == "sway_end":
        segs[-1]["t1"] = float(r["t"])
with contextlib.redirect_stdout(io.StringIO()):
    sim = rr.StandSim(scene=SCENE, pose="G")
J = sim.names
def f(x):
    try: return float(x)
    except: return math.nan
t = np.array([f(r["t_read"]) for r in rows])
cmd = np.array([[f(r.get("cmd_" + n, "")) for n in J] for r in rows])
enc = np.array([[f(r.get("q_" + n, "")) for n in J] for r in rows])
g = np.array([[f(r["g_body_x"]), f(r["g_body_y"]), f(r["g_body_z"])] for r in rows])
# robot IMU pitch / roll from gravity in the body frame (same formulas as the harness: pitch = atan2(gx, -gz), roll = atan2(-gy, -gz))
rob_pitch = np.degrees(np.arctan2(g[:, 0], -g[:, 2])); rob_roll = np.degrees(np.arctan2(-g[:, 1], -g[:, 2]))

def fund(tt, y, T):
    ok = np.isfinite(y)
    tt, y = tt[ok], y[ok]
    w = 2 * math.pi / T
    A = np.c_[np.cos(w * tt), np.sin(w * tt), np.ones_like(tt)]
    c, s, _ = np.linalg.lstsq(A, y, rcond=None)[0]
    return math.hypot(c, s), math.atan2(-s, c)   # y ~ amp cos(w t + ph)

res = []
for sg in segs:
    i0 = np.searchsorted(t, sg["t0"] - 3.0); i1 = np.searchsorted(t, sg["t1"])
    tt = t[i0:i1]; C = cmd[i0:i1].copy()
    # fill missing cmd ticks forward
    for k in range(len(C)):
        for jj in range(C.shape[1]):
            if not np.isfinite(C[k, jj]): C[k, jj] = C[k - 1, jj] if k else enc[i0, jj]
    # sim: start in G, glide 2 s to the first logged command, then step the log's commands at its own tick times
    sim.reset(); sim.hold(1.0)
    sim.glide(np.radians(C[0]), 2.0)
    sp, sr, sq = [], [], []
    ts = tt[0]
    k = 0; simt = tt[0]
    while k < len(tt):
        sim.tick(np.radians(C[k]))
        simt += 0.02
        p, r = sim.pitch_roll(); sp.append(p); sr.append(r)
        sq.append(np.degrees([sim.d.qpos[sim.qadr[i]] for i in range(len(J))]))
        while k < len(tt) and tt[k] <= simt: k += 1
    st = tt[0] + 0.02 * np.arange(1, len(sp) + 1)
    sp, sr, sq = np.array(sp), np.array(sr), np.array(sq)
    a = sg["t0"] + sg["ramp"] * sg["T"]; b = sg["t1"] - 0.1
    mr = (tt >= a) & (tt <= b); ms = (st >= a) & (st <= b)
    drv = "hip_roll" if sg["kind"] == "side" else "ankle"
    jd = J.index("left_" + drv)
    ca, cph = fund(tt[mr], C[mr, jd], sg["T"])
    out = dict(seg=sg["name"], cmd_amp=round(ca, 2))
    def rel(tt_, y, T):
        a_, p_ = fund(tt_, y, T)
        return [round(a_, 2), round(((math.degrees(cph - p_) + 180) % 360) - 180, 1)]   # amp, lag deg vs command
    for n in ("left_hip_roll", "right_hip_roll", "left_knee", "right_knee", "left_ankle", "right_ankle"):
        j = J.index(n)
        out[n] = dict(robot=rel(tt[mr], enc[i0:i1][mr, j], sg["T"]), sim=rel(st[ms], sq[ms, j], sg["T"]),
                      cmd=rel(tt[mr], C[mr, j], sg["T"]))
    out["imu_roll"] = dict(robot=rel(tt[mr], rob_roll[i0:i1][mr], sg["T"]), sim=rel(st[ms], sr[ms], sg["T"]))
    out["imu_pitch"] = dict(robot=rel(tt[mr], rob_pitch[i0:i1][mr], sg["T"]), sim=rel(st[ms], sp[ms], sg["T"]))
    out["mean_roll"] = dict(robot=round(float(np.nanmean(rob_roll[i0:i1][mr])), 2), sim=round(float(sr[ms].mean()), 2))
    out["mean_pitch"] = dict(robot=round(float(np.nanmean(rob_pitch[i0:i1][mr])), 2), sim=round(float(sp[ms].mean()), 2))
    res.append(out)
    print(json.dumps(out), flush=True)
json.dump(res, open(OUT, "w"), indent=1)

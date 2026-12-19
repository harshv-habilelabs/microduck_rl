"""Check a ST3215-HS servo model against the robot STANDING on the table (deploy/balance_probe_*.csv).

Free-base no-battery backlash robot on the floor (same sim as scripts/servo_replay_fit.py,
trunk not welded), the 10 leg joints driven by the logged cmd_<joint> stream (dead time D),
neck/head held at HOME.

  sine : squat sines 0.5/1/2 Hz; gain/lag of knee, hip_pitch, ankle (sim vs real)
  lean : open-loop ankle leans (deploy/balance_probe.py `go` profile: 1 s cosine ramp + 1 s
         hold, from HOME each time); the angle where |pitch - pitch_HOME| > 12 deg or the
         body rate > 1.5 rad/s (the probe's abort rule) or the robot falls.

    uv run scripts/servo_standing_check.py --params bench_params/st3215hs/m6_robot_fit_20261219.json
    uv run scripts/servo_standing_check.py                      # current model, D = 20 ms
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mujoco  # noqa: E402

import servo_replay_fit as srf  # noqa: E402

ROOT = srf.ROOT
LOGS = [os.path.join(ROOT, "deploy", f) for f in ("balance_probe_131135.csv", "balance_probe_131358.csv")]
LEGS = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
        "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"]


def load(path):
    rows = list(csv.DictReader(open(path)))
    f = lambda k: np.array([float(r[k]) for r in rows])
    return dict(t=f("t"), test=np.array([r["test"] for r in rows]), step=np.array([r["step"] for r in rows]),
                pitch=f("pitch"), cmd=np.c_[[f(f"cmd_{n}") for n in LEGS]].T, q=np.c_[[f(f"q_{n}") for n in LEGS]].T)


class Standing:
    def __init__(self, params, spec_hook=None):
        self.rp = rp = srf.Replay(fixed=False, spec_hook=spec_hook)
        rp.apply(params)
        self.D = params.get("delay_ms", 20.0) / 1000.0
        m = rp.model
        self.free = m.jnt_qposadr[m.joint("trunk_base_freejoint").id]
        self.trunk = m.body("trunk_base").id
        self.li = np.array([rp.joints.index(n) for n in LEGS])
        self.feet = [m.geom(f"{s}_foot_collision").id for s in ("left", "right")]

    def enc(self):
        rp, d = self.rp, self.rp.data
        return d.qpos[rp.qadr] + d.qpos[rp.bl] * rp.blmask

    def pitch(self):
        R = self.rp.data.xmat[self.trunk].reshape(3, 3)
        g = R.T @ np.array([0, 0, -1.0])
        return math.degrees(math.atan2(g[0], -g[2])), float(np.linalg.norm(self.rp.data.qvel[3:6]))

    def reset(self, q_legs, settle=1.5):
        rp, m, d = self.rp, self.rp.model, self.rp.data
        mujoco.mj_resetData(m, d)
        rp.prev_duty = None
        q = rp.home.copy()
        q[self.li] = q_legs
        d.qpos[rp.qadr] = q
        d.qpos[self.free + 3:self.free + 7] = [1, 0, 0, 0]
        d.qpos[self.free + 2] = 0.3
        mujoco.mj_forward(m, d)
        low = min(self._lowest(g) for g in self.feet)
        d.qpos[self.free + 2] = 0.3 - low + 0.001
        mujoco.mj_forward(m, d)
        for ctrl, idx in rp.parts:
            ctrl.reset(d.qpos)
            ctrl.last_ts = d.time
        self.tgt = q.copy()
        for _ in range(int(settle / rp.dt)):
            self.step()

    def _lowest(self, g):
        m, d = self.rp.model, self.rp.data
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        else:
            h = m.geom_size[g]
            v = np.array([[x, y, z] for x in (-h[0], h[0]) for y in (-h[1], h[1]) for z in (-h[2], h[2])])
        return float((d.geom_xpos[g, 2] + v @ d.geom_xmat[g].reshape(3, 3)[2]).min())

    def step(self):
        rp = self.rp
        for ctrl, idx in rp.parts:
            ctrl.q_target = self.tgt[idx].copy()
            ctrl.update()
        mujoco.mj_step(rp.model, rp.data)

    def play(self, t, cmd):
        """Feed cmd (N x 10 at times t, t[0] = 0) with dead time D; encoder + pitch at t (+1 ms)."""
        dt = self.rp.dt
        n = int(np.ceil(t[-1] / dt)) + 2
        ts = np.arange(n) * dt
        tq = np.stack([np.interp(ts - self.D, t, cmd[:, i], left=cmd[0, i]) for i in range(10)], 1)
        enc, pit = [self.enc()[self.li]], [self.pitch()[0]]
        for k in range(n):
            self.tgt[self.li] = tq[k]
            self.step()
            enc.append(self.enc()[self.li])
            pit.append(self.pitch()[0])
        te = np.arange(n + 1) * dt
        enc = np.array(enc)
        return np.stack([np.interp(t + 0.001, te, enc[:, i]) for i in range(10)], 1), np.interp(t, te, pit)


def sine_table(L, S):
    k = L["test"] == "sine"
    out = []
    for fs, f in (("0.5Hz", 0.5), ("1.0Hz", 1.0), ("2.0Hz", 2.0)):
        s = np.flatnonzero(k & (L["step"] == fs))
        t = L["t"][s] - L["t"][s[0]]
        # start from the logged state 0.3 s before the segment (robot at HOME, settled)
        S.reset(L["cmd"][s[0]])
        qs, _ = S.play(t, L["cmd"][s])
        row = {}
        for j in ("left_hip_pitch", "left_knee", "left_ankle", "right_hip_pitch", "right_knee", "right_ankle"):
            i = LEGS.index(j)
            gr, lr = srf.sine_gain_lag(t, L["cmd"][s, i], L["q"][s, i], f)
            gs, ls = srf.sine_gain_lag(t, L["cmd"][s, i], qs[:, i], f)
            row[j] = (gr, lr, gs, ls)
        out.append((fs, row))
    return out


def go_profile(home, q, secs=1.0, hold=1.0, dt=0.02):
    n = max(1, int(secs * 50))
    rows = []
    for k in range(n + int(hold * 50)):
        s = min(1.0, (k + 1) / n)
        s = 0.5 - 0.5 * math.cos(math.pi * s)
        rows.append(home + (q - home) * s)
    return np.arange(len(rows)) * dt, np.array(rows)


def lean_sweep(S, home, sign):
    """Ankle lean a = 1, 2, ... deg (left +a, right -a; probe convention), each from HOME."""
    S.reset(home)
    p0 = S.pitch()[0]
    res = []
    for a in range(1, 16):
        q = home.copy()
        q[LEGS.index("left_ankle")] += math.radians(sign * a)
        q[LEGS.index("right_ankle")] -= math.radians(sign * a)
        S.reset(home)
        t, c = go_profile(home, q)
        _, pit = S.play(t, c)
        dp = pit - p0
        res.append((sign * a, float(dp[-1]), float(np.max(np.abs(dp)))))
        if np.max(np.abs(dp)) > 12:
            return p0, res, sign * a
    return p0, res, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", help="fit json (its 'replay' dict); default = current model, D = 20 ms")
    ap.add_argument("--no-lean", action="store_true")
    args = ap.parse_args()
    p = {"delay_ms": 20.0}
    if args.params:
        P = json.load(open(args.params))
        p = P.get("replay", P)
    S = Standing(p)
    L = load(LOGS[0])
    print(f"model: {args.params or 'current st3215hs.json, D=20 ms'}")
    print("| freq | joint | real gain / lag ms | sim gain / lag ms |")
    print("|---|---|---|---|")
    for fs, row in sine_table(L, S):
        for j in ("left_knee", "right_knee", "left_hip_pitch", "right_hip_pitch", "left_ankle", "right_ankle"):
            gr, lr, gs, ls = row[j]
            print(f"| {fs} | {j} | {gr:.2f} / {lr:.0f} | {gs:.2f} / {ls:.0f} |")
    if args.no_lean:
        return
    home = L["cmd"][np.flatnonzero(L["test"] == "home")[-1]]
    real_p0 = float(np.mean(L["pitch"][np.flatnonzero(L["test"] == "home")[-50:]]))
    print(f"\nHOME used (log): " + " ".join(f"{x:+.3f}" for x in home))
    for sign, name in ((+1, "ankles +a (probe 'lean')"), (-1, "ankles -a (probe 'fwd')")):
        p0, res, tip = lean_sweep(S, home, sign)
        print(f"{name}: sim pitch at HOME {p0:+.1f} deg (real {real_p0:+.1f}); "
              + " ".join(f"{a:+d}:{e:+.1f}/{mx:.1f}" for a, e, mx in res)
              + f"  -> sim tips (>12 deg) at {tip} deg")


if __name__ == "__main__":
    main()

"""Fit the ST3215-HS servo model to the Dec 20 characterisation run (harness.py char, deploy/charrun.py).

Data: robot_logs/char_20261220_144029_full.csv (+ _meta.json, _events.csv; row semantics in
deploy/runlog.py). Robot hung in the air, held by hand at the trunk, 50 Hz writes, every ST3215 at
P32 except the two 'p16' blocks (left_knee, left_hip_pitch at P16, see the gain events). Per joint:
steps +-5/15/30 deg (read-only ~85-130 Hz 'burst' rows right after each step), chirps 0.5->5 Hz at 2
and 6 deg, full-speed 30 deg moves at goal speed 0 / 3400 / 1500, a +-3 deg triangle at 2 deg/s.

Time alignment: a row's q_<j> was read at t_read; its cmd_<j> is the goal WRITTEN at t_write, which is
after t_read in the same row (burst rows write nothing: t_write empty). The replay holds each goal
from t_write + D (zero-order hold, D = fitted command dead time) and samples the sim encoder at t_read.

Sim: scripts/servo_replay_fit.Replay (trunk welded, deployment Feetech/BAM actuator: PWM slew, 1.5 A
current limit, encoder through the backlash joint), unchanged; only the loader and a ZOH replay are
new. Each test block is replayed from a settled start at the goal that held before it. The other
joints hold their logged goals. Model kp = P register x kp_scale (as servo_kpcmp_fit.py).

Split (by joint AND test; VALID rows never enter the loss):
  TRAIN: left leg joints + neck_pitch, steps + 2 deg and 6 deg chirps, P32
  VALID: right leg joints (all tests), every full-speed block, every backlash triangle, the P16 blocks
Loss: per block RMS of (sim - real) after removing the block's mean difference (static offsets:
calibration zero + gravity droop, reported separately), deg; blocks weighted equally.

    uv run scripts/servo_char_fit.py real                       # data facts (IMU, volts, top speeds, dead band)
    uv run scripts/servo_char_fit.py eval --params bench_params/st3215hs/m6_robot_fit_20261219.json
    uv run scripts/servo_char_fit.py fit --out bench_params/st3215hs/m6_robot_fit_20261220_char.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import OrderedDict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mujoco  # noqa: E402

import servo_replay_fit as srf  # noqa: E402

ROOT = srf.ROOT
CHAR = os.path.join(ROOT, "robot_logs", "char_20261220_144029_full.csv")
OLD = os.path.join(ROOT, "bench_params", "st3215hs", "m6_robot_fit_20261219.json")
ST = ("left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle", "neck_pitch",
      "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle")
TRAIN_JOINTS = ("left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle", "neck_pitch")
TRAIN_TESTS = ("step", "chirp2", "chirp6")
STEPS_PER_RAD = 4096 / (2 * np.pi)
PRE_S = 0.3   # sim time before a block's first row (holding the previous goal)
SETTLE_S = 0.5


# ----------------------------------------------------------------------------- data
def load_char(path=CHAR):
    with open(path) as fh:
        r = csv.reader(fh)
        hdr = next(r)
        rows = list(r)
    col = {h: i for i, h in enumerate(hdr)}
    names = [h[4:] for h in hdr if h.startswith("cmd_")]

    def num(c):
        i = col[c]
        return np.array([float(x[i]) if x[i] != "" else np.nan for x in rows])

    L = dict(names=names, label=np.array([x[col["label"]] for x in rows], dtype=object),
             t_read=num("t_read"), t_write=num("t_write"), read_ms=num("read_ms"))
    for k in ("cmd", "q", "speed", "load", "current", "volt", "temp"):
        L[k] = np.stack([num(f"{k}_{n}") for n in names], 1)
    L["cmd"] = np.radians(L["cmd"])
    L["q"] = np.radians(L["q"])
    L["acc"] = np.stack([num(f"acc_{a}") for a in "xyz"], 1)
    L["gyr"] = np.stack([num(f"gyr_{a}") for a in "xyz"], 1)
    L["g_body"] = np.stack([num(f"g_body_{a}") for a in "xyz"], 1)
    return L


FIXTURE_KEYS = ("t_read", "t_write", "cmd", "q", "volt")


def make_fixture(csv_path=CHAR, out=None, delay_ms=None):
    """Cut what the held-out replay needs from the full robot log into a small .npz (label, t_read,
    t_write, goal, position and voltage of every row; the other columns are dropped)."""
    L = load_char(csv_path)
    fit = json.load(open(os.path.join(ROOT, "bench_params", "st3215hs", "m6_robot_fit_20261220_char.json")))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, names=np.array(L["names"]), label=np.array([str(x) for x in L["label"]]),
                        t_read=L["t_read"], t_write=L["t_write"], cmd=L["cmd"].astype(np.float32),
                        q=L["q"].astype(np.float32), volt=L["volt"].astype(np.float32),
                        delay_ms=delay_ms if delay_ms is not None else fit["delay_ms"],
                        source=os.path.basename(csv_path))
    return f"{out}: {len(L['label'])} rows, {os.path.getsize(out) / 1e6:.2f} MB"


def load_fixture(path):
    z = np.load(path, allow_pickle=False)
    L = dict(names=[str(n) for n in z["names"]], label=np.array([str(x) for x in z["label"]], dtype=object),
             delay_ms=float(z["delay_ms"]))
    for k in FIXTURE_KEYS:
        L[k] = z[k].astype(float)
    return L


def test_key(label):
    """label -> (joint, test, P) or None. 'chirp end' / 'done' rows belong to the test before them."""
    w = label.split()
    if len(w) < 3:
        return None
    if w[0] == "joints" and w[1] in ST:
        if w[2] == "step":
            return (w[1], "step", 32)
        if w[2] == "chirp":
            if w[3].startswith(("2deg", "6deg")):
                return (w[1], "chirp" + w[3][0], 32)
            return "cont"
        if w[2] == "fullspeed":
            return (w[1], f"fs_{w[3]}", 32)
        if w[2] == "backlash":
            return (w[1], "backlash", 32)
        if w[2] == "done":
            return "cont"
    if w[0] == "p16" and w[1] in ST:
        if w[3] == "step":
            return (w[1], "p16_step", 16)
        if w[3] == "chirp":
            return (w[1], "p16_chirp", 16) if len(w) > 4 and w[4] != "end" else "cont"
        return "cont"
    return None


def role(joint, test, P):
    return "train" if (joint in TRAIN_JOINTS and test in TRAIN_TESTS and P == 32) else "valid"


def blocks(L):
    """[dict(joint, test, P, role, rows)] in log order; contiguous rows of one test ('cont' rows join it)."""
    out, cur = [], None
    for i, lab in enumerate(L["label"]):
        k = test_key(lab)
        if k == "cont":
            if cur is not None:
                cur["rows"].append(i)
        elif k is None:
            cur = None
        elif cur is not None and k == cur["key"]:
            cur["rows"].append(i)
        else:
            cur = dict(key=k, joint=k[0], test=k[1], P=k[2], role=role(*k), rows=[i])
            out.append(cur)
    for b in out:
        # the goal that starts a test is written in the row BEFORE its first labelled row (the label is set,
        # then send() writes into the still-open row of the previous read): that row (q read before the
        # write) belongs to the test
        r0 = b["rows"][0]
        if r0 > 0 and np.isfinite(L["t_write"][r0 - 1]):
            b["rows"].insert(0, r0 - 1)
        b["rows"] = np.array(b["rows"])
    return out


# ----------------------------------------------------------------------------- sim
class CharReplay(srf.Replay):
    """srf.Replay + a zero-order-hold replay of the 50 Hz goal stream of one test block."""

    def replay_block(self, L, b, delay_ms, read_off_ms=0.0):
        m, d = self.model, self.data
        names = L["names"]
        col = [names.index(n) for n in self.joints]  # sim joint order -> log column
        j = self.joints.index(b["joint"])
        rows = b["rows"]
        tw = L["t_write"]
        w = rows[np.isfinite(tw[rows])]
        prev = np.flatnonzero(np.isfinite(tw[:rows[0]]))
        c0 = L["cmd"][prev[-1]][col] if len(prev) else self.home.copy()
        c0 = np.where(np.isnan(c0), self.home, c0)
        wt = tw[w] + delay_ms / 1000.0
        wc = L["cmd"][w][:, col]
        wc = np.where(np.isnan(wc), c0, wc)
        # start shortly before the first write or the second read (a test can follow a long rest prompt)
        t0 = min(L["t_read"][rows[min(1, len(rows) - 1)]], tw[w[0]] if len(w) else np.inf) - PRE_S
        t1 = L["t_read"][rows[-1]] + 0.01

        mujoco.mj_resetData(m, d)
        self.prev_duty = None
        d.qpos[self.qadr] = c0
        for ctrl, idx in self.parts:
            ctrl.reset(d.qpos)
            ctrl.last_ts = 0.0
        if hasattr(self.models[0].actuator, "reset_slew"):
            self.models[0].actuator.reset_slew()
        mujoco.mj_forward(m, d)
        tgt = c0.copy()

        def step():
            for ctrl, idx in self.parts:
                ctrl.q_target = tgt[idx].copy()
                ctrl.update()
            mujoco.mj_step(m, d)

        for _ in range(int(SETTLE_S / self.dt)):
            step()
        n = int(np.ceil((t1 - t0) / self.dt)) + 1
        ts = t0 + np.arange(n + 1) * self.dt
        enc = np.empty(n + 1)
        enc[0] = d.qpos[self.qadr[j]] + d.qpos[self.bl[j]] * self.blmask[j]
        for i in range(n):
            # the goal active over this physics step: the last one written D before its start
            ki = np.searchsorted(wt, ts[i], side="right") - 1
            tgt[:] = c0 if ki < 0 else wc[ki]
            step()
            enc[i + 1] = d.qpos[self.qadr[j]] + d.qpos[self.bl[j]] * self.blmask[j]
        return np.interp(L["t_read"][rows] + read_off_ms / 1000.0, ts, enc)


def params_for(p, P, vin=None):
    q = dict(p)
    q["kp"] = P * p.get("kp_scale", 1.0)
    if vin is not None:
        q["vin"] = vin
    return q


def block_vin(L, b):
    v = L["volt"][b["rows"], L["names"].index(b["joint"])]
    return float(np.nanmedian(v))


def simulate(rp, L, bl, p, use_vin=False, read_off_ms=0.0):
    out = []
    for b in bl:
        q = params_for(p, b["P"], block_vin(L, b) if use_vin else p.get("vin"))
        if b["test"].startswith("fs_v") and b["test"] != "fs_v0":
            # goal speed register (steps/s) = the firmware setpoint rate limit FeetechActuator.target_speed
            q["target_speed"] = float(b["test"][4:]) / STEPS_PER_RAD
        rp.apply(q)
        out.append(rp.replay_block(L, b, p.get("delay_ms", 20.0), read_off_ms))
    return out


# ----------------------------------------------------------------------------- metrics
def real_q(L, b):
    return L["q"][b["rows"], L["names"].index(b["joint"])]


def block_err(L, b, sim):
    e = sim - real_q(L, b)
    return float(np.degrees(np.sqrt(np.mean((e - e.mean()) ** 2)))), float(np.degrees(e.mean()))


def step_events(L, b, min_deg=2.0):
    """[(k0, k1, sign)]: block-row positions of each goal change > min_deg of the joint, to the next one."""
    jc = L["names"].index(b["joint"])
    rows = b["rows"]
    tw = L["t_write"][rows]
    c = L["cmd"][rows, jc]
    w = np.flatnonzero(np.isfinite(tw))
    prevc = None
    ev = []
    for i in w:
        if prevc is not None and abs(c[i] - prevc) > np.radians(min_deg):
            ev.append([i, np.sign(c[i] - prevc)])
        prevc = c[i]
    out = []
    for n, (i, s) in enumerate(ev):
        k1 = ev[n + 1][0] if n + 1 < len(ev) else len(rows)
        out.append((i, k1, s))
    return out


def step_peaks(L, b, q):
    """[(peak excursion deg, top speed deg/s)] per step, relative to the level read just before the write."""
    t = L["t_read"][b["rows"]]
    out = []
    for k0, k1, s in step_events(L, b):
        base = q[k0]
        y = s * (q[k0 + 1:k1] - base)
        tt = t[k0 + 1:k1]
        if len(y) < 3:
            continue
        v = np.diff(s * q[k0:k1]) / np.diff(t[k0:k1])
        # speed over >= 20 ms windows (bursts are ~11 ms apart, 1 step = 0.088 deg)
        vv = []
        for a in range(len(tt)):
            bidx = np.searchsorted(t[k0:k1], t[k0 + a] + 0.02)
            if bidx < k1 - k0:
                vv.append((s * (q[k0 + bidx] - q[k0 + a])) / (t[k0 + bidx] - t[k0 + a]))
        del v
        out.append((float(np.degrees(np.max(y))), float(np.degrees(max(vv) if vv else np.nan))))
    return out


def dead_band(L, b, q):
    """backlash triangle: mean (q - cmd) on the falling ramp minus on the rising ramp, cmd within
    +-2 deg of centre (deg; >0 = the output lags the goal both ways = total dead band + P error)."""
    jc = L["names"].index(b["joint"])
    rows = b["rows"]
    lab = L["label"][rows]
    c = L["cmd"][rows, jc]
    ctr = np.median(c[[i for i, x in enumerate(lab) if x.endswith("to 0 hold")]]) if any(
        x.endswith("to 0 hold") for x in lab) else np.median(c)
    near = np.abs(c - ctr) < np.radians(2.0)
    fall = np.array([x.endswith("reverse to -") for x in lab]) & near
    rise = np.array([x.endswith("reverse to +") for x in lab]) & near
    if fall.sum() < 5 or rise.sum() < 5:
        return np.nan
    e = q - c
    return float(np.degrees(np.mean(e[fall]) - np.mean(e[rise])))


def report(L, bl, sims_by_name, title):
    """per joint: valid (or train) RMS, step-peak error, offsets; by role."""
    lines = [f"### {title}", ""]
    hdr = "| joint | role | " + " | ".join(f"{n} RMS / peak err deg" for n in sims_by_name) + " |"
    lines += [hdr, "|---|---|" + "---|" * len(sims_by_name)]
    agg = {}
    for jn in ST:
        for r in ("train", "valid"):
            idx = [i for i, b in enumerate(bl) if b["joint"] == jn and b["role"] == r]
            if not idx:
                continue
            cells = []
            for name, sims in sims_by_name.items():
                rms = [block_err(L, bl[i], sims[i])[0] for i in idx]
                pk = []
                for i in idx:
                    if bl[i]["test"] in ("step", "p16_step") or bl[i]["test"].startswith("fs_v0"):
                        rp_ = step_peaks(L, bl[i], real_q(L, bl[i]))
                        sp_ = step_peaks(L, bl[i], sims[i])
                        pk += [abs(a[0] - s_[0]) for a, s_ in zip(rp_, sp_)]
                R = float(np.sqrt(np.mean(np.square(rms))))
                P_ = float(np.mean(pk)) if pk else np.nan
                agg.setdefault((name, r), []).append((R, P_))
                cells.append(f"{R:.2f} / {P_:.2f}")
            lines.append(f"| {jn} | {r} | " + " | ".join(cells) + " |")
    for r in ("train", "valid"):
        cells = []
        for name in sims_by_name:
            a = np.array(agg.get((name, r), [(np.nan, np.nan)]))
            cells.append(f"**{np.sqrt(np.nanmean(a[:, 0] ** 2)):.2f} / {np.nanmean(a[:, 1]):.2f}**")
        lines.append(f"| **all** | {r} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def test_table(L, bl, sims_by_name):
    tests = list(OrderedDict.fromkeys(b["test"] for b in bl))
    lines = ["| model | " + " | ".join(tests) + " |", "|---|" + "---|" * len(tests)]
    for name, sims in sims_by_name.items():
        cells = []
        for t in tests:
            v = [block_err(L, b, sims[i])[0] for i, b in enumerate(bl) if b["test"] == t and b["role"] == "valid"]
            v2 = [block_err(L, b, sims[i])[0] for i, b in enumerate(bl) if b["test"] == t and b["role"] == "train"]
            cells.append(("v " + f"{np.sqrt(np.mean(np.square(v))):.2f}" if v else "")
                         + (" t " + f"{np.sqrt(np.mean(np.square(v2))):.2f}" if v2 else ""))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def speed_table(L, bl, sims_by_name):
    """top speed (deg/s) of the 30 deg moves (fs_v* 'to +' and 'to 0' are 30 deg, 'to -' 60), real vs sim."""
    lines = ["| goal speed | joints | real top deg/s (30 / 60 deg moves) | " + " | ".join(sims_by_name) + " |",
             "|---|---|---|" + "---|" * len(sims_by_name)]
    for v in ("v0", "v3400", "v1500"):
        for grp, js in (("pitch", [j for j in ST if j.endswith(("hip_pitch", "knee", "ankle"))]), ("other", [j for j in ST if not j.endswith(("hip_pitch", "knee", "ankle"))])):
            idx = [i for i, b in enumerate(bl) if b["test"] == f"fs_{v}" and b["joint"] in js]
            if not idx:
                continue

            def tops(q_of):
                s30, s60 = [], []
                for i in idx:
                    pk = step_peaks(L, bl[i], q_of(i))
                    for n, (_, sp) in enumerate(pk):
                        (s60 if n == 1 else s30).append(sp)
                return np.nanmedian(s30), np.nanmedian(s60)
            r = tops(lambda i: real_q(L, bl[i]))
            cells = []
            for name, sims in sims_by_name.items():
                s = tops(lambda i: sims[i])
                cells.append(f"{s[0]:.0f} / {s[1]:.0f}")
            lines.append(f"| {v} | {grp} | {r[0]:.0f} / {r[1]:.0f} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def deadband_table(L, bl, sims_by_name):
    lines = ["| joint | real | " + " | ".join(sims_by_name) + " |", "|---|---|" + "---|" * len(sims_by_name)]
    for i, b in enumerate(bl):
        if b["test"] != "backlash":
            continue
        cells = [f"{dead_band(L, b, sims[i]):.2f}" for sims in sims_by_name.values()]
        lines.append(f"| {b['joint']} | {dead_band(L, b, real_q(L, b)):.2f} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def data_facts(L, bl):
    lines = ["### data facts", ""]
    air = np.array([test_key(x) not in (None,) for x in L["label"]])
    g = L["gyr"][air]
    a = L["acc"][air]
    an = np.linalg.norm(a, axis=1)
    gb = L["g_body"][air]
    tilt = np.degrees(np.arccos(np.clip(-gb[:, 2] / np.linalg.norm(gb, axis=1), -1, 1)))
    lines.append(f"- trunk (air tests): gyro rms {np.degrees(np.sqrt(np.mean(g ** 2, 0))).round(1)} deg/s (x,y,z), "
                 f"p99 |gyro| {np.degrees(np.percentile(np.linalg.norm(g, axis=1), 99)):.0f} deg/s; |acc| - 1 g rms "
                 f"{np.sqrt(np.mean((an - 1) ** 2)):.3f} g; trunk tilt median {np.median(tilt):.1f} deg "
                 f"(p5 {np.percentile(tilt, 5):.1f}, p95 {np.percentile(tilt, 95):.1f})")
    st = [L["names"].index(n) for n in ST]
    v = L["volt"][:, st]
    lines.append(f"- supply (ST3215 'volt'): median {np.nanmedian(v):.2f} V, p1 {np.nanpercentile(v, 1):.2f}, "
                 f"min {np.nanmin(v):.2f} V; air-test rows min {np.nanmin(v[air]):.2f}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- fit
SPACE = tuple(srf.SPACE[:6]) + (("kp_scale", 0.5, 2.0, True), ("delay_ms", 0.0, 60.0, False)) + srf.SLEW


def train_loss(L, bl, sims):
    e = [block_err(L, b, s)[0] for b, s in zip(bl, sims)]
    return float(np.sqrt(np.mean(np.square(e))))


def load_params(path):
    P = json.load(open(path))
    p = dict(P.get("replay", P))
    p.pop("kp", None)  # kp comes from the block's P register x kp_scale
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("real", "eval", "fit"))
    ap.add_argument("--params", nargs="*", default=[OLD])
    ap.add_argument("--out")
    ap.add_argument("--maxfev", type=int, default=250)
    ap.add_argument("--sub", type=int, default=1, help="fit on every n-th train block (CPU)")
    ap.add_argument("--use-vin", action="store_true", help="vin = the block's measured servo voltage (default: the params' vin / 12.1)")
    ap.add_argument("--read-off-ms", type=float, default=0.0, help="q sample time = t_read + this (alignment check)")
    ap.add_argument("--fix", nargs="*", default=[])
    ap.add_argument("--init", default=OLD)
    args = ap.parse_args()

    t0 = time.time()
    L = load_char()
    bl = blocks(L)
    print(f"loaded {len(L['t_read'])} rows, {len(bl)} blocks in {time.time() - t0:.0f} s; "
          f"train {sum(b['role'] == 'train' for b in bl)}, valid {sum(b['role'] == 'valid' for b in bl)}", flush=True)
    train = [b for b in bl if b["role"] == "train"]
    assert not any(b["joint"].startswith("right") for b in train)
    assert all(b["P"] == 32 and b["test"] in TRAIN_TESTS for b in train)
    if args.mode == "real":
        print(data_facts(L, bl))
        for b in bl:
            print(b["joint"], b["test"], b["P"], b["role"], len(b["rows"]),
                  f"{L['t_read'][b['rows'][0]]:.1f}-{L['t_read'][b['rows'][-1]]:.1f}")
        real = [real_q(L, b) for b in bl]
        print(speed_table(L, bl, {}))
        print(deadband_table(L, bl, {}))
        return

    rp = CharReplay()
    if args.mode == "eval":
        sims = OrderedDict()
        for path in args.params:
            p = load_params(path)
            t1 = time.time()
            sims[os.path.basename(path)] = simulate(rp, L, bl, p, args.use_vin, args.read_off_ms)
            print(f"{os.path.basename(path)}: sim {time.time() - t1:.0f} s, params {p}", flush=True)
        print(report(L, bl, sims, "per joint"))
        print()
        print(test_table(L, bl, sims))
        print()
        print(speed_table(L, bl, sims))
        print()
        print(deadband_table(L, bl, sims))
        return

    from scipy.optimize import minimize

    p0 = load_params(args.init)
    p0.setdefault("kp_scale", 1.0)
    space = tuple(s for s in SPACE if s[0] not in args.fix)
    names = {s[0] for s in space}
    fixed = {k: v for k, v in p0.items() if k not in names}
    fit_bl = train[::args.sub]
    print(f"fitting {sorted(names)} on {len(fit_bl)} train blocks; fixed {fixed}", flush=True)
    hist = []

    def f(z):
        p = srf.to_params(z, space) | fixed
        Lf = train_loss(L, fit_bl, simulate(rp, L, fit_bl, p, args.use_vin))
        hist.append((Lf, p))
        if len(hist) % 10 == 1 or Lf <= min(h[0] for h in hist):
            print(f"[{len(hist):4d} {time.time() - t0:5.0f}s] train {Lf:.3f} deg | "
                  + " ".join(f"{k}={v:.4g}" for k, v in p.items() if k in names), flush=True)
        return Lf

    z0 = srf.to_z(p0, space)
    simplex = np.vstack([z0] + [z0 + 0.8 * np.eye(len(z0))[i] for i in range(len(z0))])
    minimize(f, z0, method="Nelder-Mead",
             options=dict(maxfev=args.maxfev, xatol=1e-3, fatol=1e-5, adaptive=True, initial_simplex=simplex))
    Lb, best = min(hist, key=lambda h: h[0])
    print(f"fit done in {(time.time() - t0) / 60:.1f} min, {len(hist)} evals; best train {Lb:.3f} deg {best}", flush=True)
    sims = OrderedDict(old=simulate(rp, L, bl, load_params(OLD), args.use_vin),
                       new=simulate(rp, L, bl, best, args.use_vin))
    rep = report(L, bl, sims, "per joint (old = 12-19 params, new = this fit)")
    print(rep)
    print(test_table(L, bl, sims))
    print(speed_table(L, bl, sims))
    print(deadband_table(L, bl, sims))
    if args.out:
        rp.apply(params_for(best, 32))
        bam_json = {k: float(v.value) for k, v in rp.models[0].get_parameters().items()}
        bam_json.update(model="m6", actuator="st3215hs_sim")
        res = dict(
            _doc="ST3215-HS BAM m6 refitted by scripts/servo_char_fit.py to robot_logs/char_20261220_144029_full.csv "
                 "(robot hung in the air, held at the trunk, 50 Hz). ONE parameter set for all 11 ST3215. TRAIN: left "
                 "leg + neck_pitch steps and 2/6 deg chirps at P32. VALID (never in the loss): right leg (all tests), "
                 "all full-speed, all backlash triangles, the P16 blocks. Goals held from t_write + delay_ms (ZOH), "
                 "q compared at t_read. Model kp = P register x kp_scale. 'bam' = the BAM json at this fit "
                 "(load_friction_* already scaled); 'replay' is applied on top of motors/st3215hs.json by "
                 "servo_replay_fit.Replay.apply. NOT the shipped default (src/ unchanged).",
            bam=bam_json, kp_scale=best["kp_scale"], delay_ms=best["delay_ms"],
            vin=best.get("vin", 12.1), duty_slew_per_s=best.get("duty_slew"), max_current_a=best.get("max_current"),
            replay=best | {"kp": 32.0 * best["kp_scale"]},
            fit=dict(evals=len(hist), train_loss_deg=Lb, sub=args.sub, use_vin=args.use_vin),
            report_md=rep,
        )
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump(res, open(args.out, "w"), indent=2)
        print("wrote", args.out)


if __name__ == "__main__":
    main()

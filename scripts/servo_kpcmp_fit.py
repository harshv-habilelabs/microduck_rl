"""Fit the ST3215-HS BAM model to the robot at firmware P 16 AND P 32 with ONE set of
physical parameters (only the P register differs).

Data (deploy/):
  balance_probe_134222.csv  test 'kpcmp': robot STANDING on the table, identical squat sines
                            (0.5 / 1 Hz, 2-6 mm trunk drop) at P16, then P32, then P16 again.
                            20 ms loop; q read right after each command.
  balance_probe_131135.csv  test 'sine': standing squat sines at P16 (0.5 / 1 / 2 Hz).
  calibrate_20261219_110540.csv  robot hung in the air at P16, per leg joint sines 0.5-4 Hz
                            of 8 deg + 8 deg steps (scripts/servo_replay_fit.py).

Split
  train : kpcmp first P16 block + P32 block (standing), calibrate left-leg joints minus 2 Hz
  valid : kpcmp second P16 block, 131135 sines (standing), calibrate right-leg joints (all
          segments) and the left leg's 2 Hz sine

Sim: scripts/servo_standing_check.Standing (free-base no-battery backlash robot on the floor,
deployment BAM actuators, constant command dead time D) and scripts/servo_replay_fit.Replay
(trunk welded) for the in-air log. Model kp = register value x kp_scale (kp_scale is a
shared firmware error-gain correction, the same at both gains).

    uv run scripts/servo_kpcmp_fit.py table                 # current model at P16 / P32 vs real
    uv run scripts/servo_kpcmp_fit.py table --params bench_params/st3215hs/m6_robot_fit_20261219.json
    uv run scripts/servo_kpcmp_fit.py fit --out bench_params/st3215hs/m6_robot_fit_20261219.json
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
import servo_standing_check as ssc  # noqa: E402

ROOT = srf.ROOT
KPCMP = os.path.join(ROOT, "deploy", "balance_probe_134222.csv")
SINE = os.path.join(ROOT, "deploy", "balance_probe_131135.csv")
LEGS = ssc.LEGS
PITCH = ["left_hip_pitch", "left_knee", "left_ankle", "right_hip_pitch", "right_knee", "right_ankle"]
PI = [LEGS.index(j) for j in PITCH]
HOME_LEGS = np.array([0.0, 0.0, 0.766, 1.072, 0.306, 0.0, 0.0, -0.766, -1.072, -0.306])  # policy HOME (no-battery)
READ_MS = 3.0  # probe: sync_write then sync_read of 10 servos before the q sample
CAL_TRAIN_JOINTS = ("left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle")
CAL_VALID_JOINTS = ("right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle")


# ----------------------------------------------------------------------------- data
# name: (csv, test, role). Roles: train / valid. Battery labels: squat_<f>Hz_P<g>, sway_fb_/sway_lr_<f>Hz_P<g>,
# step_<mm>mm_P<g>; kpcmp: <f>Hz_P<g>; sine: <f>Hz (P16).
DATASETS = OrderedDict(
    bat32=("balance_probe_135812.csv", "sysid", "train"),
    bat16=("balance_probe_140205.csv", "sysid", "train"),
    kpcmp=("balance_probe_134222.csv", "kpcmp", "valid"),
    sine16=("balance_probe_131135.csv", "sine", "valid"),
    rock32=("balance_probe_135621.csv", "sysid", "valid"),
)
ERR_JOINTS = PITCH + ["left_hip_roll", "right_hip_roll"]
EI = [LEGS.index(j) for j in ERR_JOINTS]
# weight of the body-angle error (deg, gyro) next to joint errors (deg). Low on purpose: the sim's
# foot hull rocks on a crown (scripts/servo_flat_foot.py), so body rocking is mostly a geometry
# error the servo parameters must not absorb.
PITCH_W = 0.25
# held out of the TRAINING loss in every dataset (still reported): front/back ankle sway tips the
# sim backward (foot hull, not servo), see servo_flat_foot.py
HOLDOUT_LABELS = ("sway_fb",)
SETTLE_S = 0.8  # each scored segment is replayed from a fresh settled start (a sim fall cannot leak on)


def _gain_of(label, default=16):
    return int(label.split("_P")[1]) if "_P" in label else default


def scored(label):
    return ("Hz" in label or label.startswith("step_")) and not label.startswith("to_")


def trained(label):
    return scored(label) and not any(h in label for h in HOLDOUT_LABELS)


def chunks(step):
    """[(a, b, c)]: replay rows a..c-1 (a = start of the run before a scored run when that one is a
    glide/hold, else the scored run itself), score rows b..c-1. Contiguous runs of one label."""
    runs, i = [], 0
    while i < len(step):
        j = i
        while j < len(step) and step[j] == step[i]:
            j += 1
        runs.append((i, j, step[i]))
        i = j
    out = []
    for r, (a, b, lab) in enumerate(runs):
        if not scored(lab):
            continue
        start = runs[r - 1][0] if r > 0 and not scored(runs[r - 1][2]) else a
        out.append((start, a, b))
    return out


def load_blocks(path, test):
    """Blocks of `test` rows at one firmware gain (split where the P label changes, settle_*
    rows start a block). Each: dict(P, t, cmd, q, step, pitch)."""
    L = ssc.load(os.path.join(ROOT, "deploy", path))
    rows = list(csv.DictReader(open(os.path.join(ROOT, "deploy", path))))
    L["gyro"] = np.array([[float(r["gx"]), float(r["gy"]), float(r["gz"])] for r in rows])
    k = np.flatnonzero(L["test"] == test)
    steps = L["step"][k]
    gains = []
    g = None
    for x in steps:
        if "_P" in x:
            g = _gain_of(x)
        gains.append(g)
    first = next((x for x in gains if x is not None), 16)
    gains = [first if x is None else x for x in gains]
    cuts = [0] + [i for i in range(1, len(k)) if gains[i] != gains[i - 1]
                  or (steps[i].startswith("settle") and not steps[i - 1].startswith("settle"))] + [len(k)]
    out = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a < 150:  # a gain switch fragment (135812 ends with 35 rows of the next P16 block)
            continue
        s = k[a:b]
        out.append(dict(P=gains[a], t=L["t"][s] - L["t"][s[0]], cmd=L["cmd"][s], q=L["q"][s],
                        step=L["step"][s], pitch=L["pitch"][s], gyro=L["gyro"][s]))
    return out


def sine_segments(block):
    out = []
    st = block["step"]
    for lab in OrderedDict.fromkeys(st):
        if "Hz" not in lab or lab.startswith("to_"):
            continue
        f = float(lab.split("Hz")[0].split("_")[-1])
        out.append((lab, f, np.flatnonzero(st == lab)))
    return out


def seg_metrics(t, cmd, q, f, joints=PITCH):
    r = {}
    for j in joints:
        i = LEGS.index(j)
        g, lag = srf.sine_gain_lag(t, cmd[:, i], q[:, i], f)
        e = cmd[:, i] - q[:, i]
        r[j] = (g, lag, np.degrees(np.sqrt(np.mean(e ** 2))), np.degrees(np.std(e)))
    return r


# ----------------------------------------------------------------------------- sim
class Standing(ssc.Standing):
    def play(self, t, cmd):
        dt = self.rp.dt
        n = int(np.ceil(t[-1] / dt)) + 2
        ts = np.arange(n) * dt
        tq = np.stack([np.interp(ts - self.D, t, cmd[:, i], left=cmd[0, i]) for i in range(10)], 1)
        d = self.rp.data
        enc = [self.enc()[self.li]]
        pit = [self.pitch()[0]]
        gyr = [d.qvel[3:6].copy()]
        for k in range(n):
            self.tgt[self.li] = tq[k]
            self.step()
            enc.append(self.enc()[self.li])
            pit.append(self.pitch()[0])
            gyr.append(d.qvel[3:6].copy())
        te = np.arange(n + 1) * dt
        enc = np.array(enc)
        gyr = np.array(gyr)
        self.last_gyro = np.stack([np.interp(t, te, gyr[:, i]) for i in range(3)], 1)
        return (np.stack([np.interp(t + READ_MS / 1000.0, te, enc[:, i]) for i in range(10)], 1),
                np.interp(t, te, pit))


def play_chunks(S, block):
    """Replay every scored run of a block from its own settled start; NaN elsewhere."""
    n = len(block["t"])
    qs = np.full((n, 10), np.nan)
    ps = np.full(n, np.nan)
    gs = np.full((n, 3), np.nan)
    for a, b, c in chunks(block["step"]):
        a0 = max(a - 1, 0)  # the command already holding before the replayed rows
        S.reset(block["cmd"][a0], settle=SETTLE_S)
        t = block["t"][a0:c] - block["t"][a0]
        q, p = S.play(t, block["cmd"][a0:c])
        qs[a0:c], ps[a0:c], gs[a0:c] = q, p, S.last_gyro
    S.last_gyro = gs
    return qs, ps


class Fitter:
    def __init__(self, flat_foot=False):
        self.S = None
        self.flat_foot = flat_foot
        self.cal = None
        self.blocks = OrderedDict((n, load_blocks(f, test)) for n, (f, test, _) in DATASETS.items())
        self.cal_runs = srf.load_log()
        self.gyro = {}

    def params(self, p, P):
        q = dict(p)
        q["kp"] = P * p.get("kp_scale", 1.0)
        return q

    def standing(self, p, block):
        pp = self.params(p, block["P"])
        if self.S is None:
            hook = None
            if self.flat_foot:
                import servo_flat_foot as sff
                home = HOME_LEGS
                hook = sff.flat_foot_hook(sff.sole_boxes(ssc.Standing, home))
            self.S = Standing(pp, spec_hook=hook)
        self.S.rp.apply(pp)
        self.S.D = pp.get("delay_ms", 20.0) / 1000.0
        return play_chunks(self.S, block)

    def in_air(self, p, joints):
        if self.cal is None:
            self.cal = srf.Replay()
        pp = self.params(p, 16)
        self.cal.apply(pp)
        return {j: self.cal.replay(self.cal_runs[j], j, pp.get("delay_ms", 20.0)) for j in joints}


def gyro_angle(g, dt=0.02):
    """body angle (deg) about x, y from the gyro of one segment: integrated, linear trend removed
    (the accelerometer pitch is buried in vibration while the legs move; the gyro is not)."""
    a = np.degrees(np.cumsum(g[:, :2] - g[:, :2].mean(0), 0) * dt)
    x = np.arange(len(a))
    return a - np.stack([np.polyval(np.polyfit(x, a[:, i], 1), x) for i in range(2)], 1)


def standing_err(block, qs, ps, gs=None, use=scored):
    """squared (sim - real) per scored segment, each segment's mean removed: joints (deg^2) and body
    angle from the gyro (x, y; deg^2)."""
    sj, sp = [], []
    st = block["step"]
    for lab in OrderedDict.fromkeys(st):
        if not use(lab):
            continue
        k = st == lab
        e = np.degrees(qs[k][:, EI] - block["q"][k][:, EI])
        e = e - e.mean(0)
        sj.append(np.mean(e ** 2, 0))
        if gs is None:
            ep = ps[k] - block["pitch"][k]
            sp.append(np.mean((ep - ep.mean()) ** 2))
        else:
            sp.append(np.mean((gyro_angle(gs[k]) - gyro_angle(block["gyro"][k])) ** 2))
    return np.array(sj), np.array(sp)


def cal_err(runs, sims, segs):
    se = []
    for j, s in sims.items():
        rms, _ = srf.seg_errors(runs[j], s)
        se += [np.degrees(rms[x]) ** 2 for x in segs if x in rms]
    return np.array(se)


def evaluate(F: Fitter, p, roles=("train", "valid"), keep=False, cal=True):
    """{name: rms deg}: <dataset>_q, <dataset>_pitch, std_<role> (joints + PITCH_W * pitch), cal_*."""
    out, sims = {}, {}
    acc = {r: [] for r in roles}
    for name, (_, _, role) in DATASETS.items():
        if role not in roles:
            continue
        for bi, b in enumerate(F.blocks[name]):
            qs, ps = F.standing(p, b)
            gs = F.S.last_gyro
            F.gyro[(name, bi)] = gs
            sims[(name, bi)] = (qs, ps)
            sj, sp = standing_err(b, qs, ps, gs, use=trained if role == "train" else scored)
            tr = np.array([trained(x) for x in b["step"]])
            fell = float(np.nanmax(np.abs(ps[tr] - np.nanmedian(ps[tr]))))
            out[f"{name}{bi}_P{b['P']}_max_dpitch"] = fell
            if role == "train" and fell > 25:
                sp = sp + 400.0  # the robot never fell in the training logs
            out[f"{name}{bi}_P{b['P']}_q"] = float(np.sqrt(np.mean(sj)))
            out[f"{name}{bi}_P{b['P']}_body"] = float(np.sqrt(np.mean(sp)))
            acc[role] += [np.mean(sj), PITCH_W * np.mean(sp)]
    for r in roles:
        out[f"std_{r}"] = float(np.sqrt(np.mean(acc[r])))
    if cal:
        joints = (CAL_TRAIN_JOINTS if "train" in roles else ()) + (CAL_VALID_JOINTS if "valid" in roles else ())
        cs = F.in_air(p, joints)
        sims["cal"] = cs
        if "train" in roles:
            out["cal_train"] = float(np.sqrt(np.mean(cal_err(F.cal_runs, {j: cs[j] for j in CAL_TRAIN_JOINTS}, srf.TRAIN_SEGS))))
            out["cal_valid_2Hz"] = float(np.sqrt(np.mean(cal_err(F.cal_runs, {j: cs[j] for j in CAL_TRAIN_JOINTS}, srf.VALID_SEGS))))
        if "valid" in roles:
            out["cal_valid_right"] = float(np.sqrt(np.mean(cal_err(F.cal_runs, {j: cs[j] for j in CAL_VALID_JOINTS}, srf.TRAIN_SEGS + srf.VALID_SEGS))))
    return (out, sims) if keep else out


# ----------------------------------------------------------------------------- report
def std_table(F, sims, title):
    lines = [f"### {title}", "",
             "| data | seg | joint | real gain / lag ms / rms deg | sim gain / lag ms / rms deg |", "|---|---|---|---|---|"]
    for key, val in sims.items():
        if key == "cal":
            continue
        (name, bi), (qs, ps) = key, val
        b = F.blocks[name][bi]
        for lab in OrderedDict.fromkeys(b["step"]):
            k = b["step"] == lab
            lines.append(f"| {name}{bi} | {lab} | body pitch mean [min, max] | {b['pitch'][k].mean():+.1f} "
                         f"[{b['pitch'][k].min():+.1f}, {b['pitch'][k].max():+.1f}] | {ps[k].mean():+.1f} "
                         f"[{ps[k].min():+.1f}, {ps[k].max():+.1f}] |")
        for lab, f, k in sine_segments(b):
            t = b["t"][k]
            if t[-1] - t[0] < 1.5 / f:
                continue
            grps = ("hip_roll",) if "sway_lr" in lab else ("knee", "hip_pitch", "ankle")
            for grp in grps:
                js = [j for j in LEGS if j.endswith(grp)]
                R = np.mean(list(seg_metrics(t, b["cmd"][k], b["q"][k], f, js).values()), 0)
                S = np.mean(list(seg_metrics(t, b["cmd"][k], qs[k], f, js).values()), 0)
                lines.append(f"| {name}{bi} | {lab} | {grp} | {R[0]:.2f} / {R[1]:.0f} / {R[2]:.1f} | {S[0]:.2f} / {S[1]:.0f} / {S[2]:.1f} |")
            ar, asim = gyro_angle(b["gyro"][k]), gyro_angle(F.gyro[(name, bi)][k])
            lines.append(f"| {name}{bi} | {lab} | body pitch / roll p2p deg (gyro) | {np.ptp(ar[:, 1]):.1f} / {np.ptp(ar[:, 0]):.1f} "
                         f"| {np.ptp(asim[:, 1]):.1f} / {np.ptp(asim[:, 0]):.1f} |")
    return "\n".join(lines)


def cal_table(F, cs, title):
    runs = OrderedDict((j, F.cal_runs[j]) for j in cs)
    return srf.table(runs, cs, title)


SPACE = (
    ("kt", 0.5, 4.0, True),
    ("R", 2.0, 30.0, True),
    ("armature", 5e-4, 0.03, True),
    ("friction_base", 0.0, 0.2, False),
    ("friction_viscous", 0.0, 0.2, False),
    ("load_friction_scale", 0.05, 4.0, True),
    ("kp_scale", 0.5, 2.0, True),
    ("delay_ms", 0.0, 60.0, False),
)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("table", "fit"))
    ap.add_argument("--params")
    ap.add_argument("--delay-ms", type=float, default=20.0)
    ap.add_argument("--maxfev", type=int, default=300)
    ap.add_argument("--out")
    ap.add_argument("--cal-weight", type=float, default=1.0)
    ap.add_argument("--fix", nargs="*", default=[], help="SPACE names held at their start value")
    ap.add_argument("--init")
    ap.add_argument("--slew", action="store_true", help="+ firmware PWM slew limit (needs an actuator change)")
    ap.add_argument("--tau", action="store_true", help="+ first-order lag on the PWM duty (FeetechActuator.duty_tau)")
    ap.add_argument("--tspeed", action="store_true", help="+ firmware setpoint rate limit (FeetechActuator.target_speed)")
    ap.add_argument("--flat-foot", action="store_true", help="standing sim with flat box soles (diagnostic, servo_flat_foot.py)")
    ap.add_argument("--pitch-w", type=float, default=PITCH_W)
    args = ap.parse_args()
    globals()["PITCH_W"] = args.pitch_w
    F = Fitter(flat_foot=args.flat_foot)
    if args.mode == "table":
        p = {"delay_ms": args.delay_ms}
        if args.params:
            P = json.load(open(args.params))
            p = P.get("replay", P)
            p = {k: v for k, v in p.items() if k != "kp"}  # kp comes from the block's register value
        t0 = time.time()
        out, sims = evaluate(F, p, keep=True)
        print(f"(eval {time.time() - t0:.0f} s) params {p}")
        print(json.dumps(out, indent=1))
        print(std_table(F, sims, "standing"))
        print()
        print(cal_table(F, sims["cal"], "in air (calibrate, P16)"))
        return

    from scipy.optimize import minimize

    # base = the current model
    S0 = srf.Replay()
    base = S0.base
    p0 = dict(kt=base["kt"], R=base["R"], armature=base["armature"], friction_base=base["friction_base"],
              friction_viscous=base["friction_viscous"], load_friction_scale=1.0, kp_scale=1.0, delay_ms=20.0)
    if args.init:
        P = json.load(open(args.init))
        p0.update(P.get("replay", P))
    if args.slew:
        p0.setdefault("duty_slew", 5.0)
    if args.tspeed:
        p0.setdefault("target_speed", 2.65)
    if args.tau:
        p0.setdefault("duty_tau", 0.04)
    space = tuple(s for s in SPACE + (srf.SLEW if args.slew else ()) + (srf.TSPEED if args.tspeed else ()) + (srf.TAU if args.tau else ())
                  if s[0] not in args.fix)
    names = {x[0] for x in space}
    fixed = {k: v for k, v in p0.items() if k not in names}  # --fix'ed + extras from --init (e.g. max_current)
    hist = []

    def f(z):
        p = srf.to_params(z, space) | fixed
        o = evaluate(F, p, roles=("train",))
        L = (o["std_train"] ** 2 + args.cal_weight * o["cal_train"] ** 2) / (1 + args.cal_weight)
        hist.append((L, p, o))
        if len(hist) % 10 == 1 or L <= min(h[0] for h in hist):
            print(f"[{len(hist):4d}] L {np.sqrt(L):.3f} std {o['std_train']:.3f} cal {o['cal_train']:.3f} | "
                  + " ".join(f"{k}={v:.4g}" for k, v in p.items()), flush=True)
        return L

    t0 = time.time()
    z0 = srf.to_z(p0, space)
    simplex = np.vstack([z0] + [z0 + 0.8 * np.eye(len(z0))[i] for i in range(len(z0))])
    minimize(f, z0, method="Nelder-Mead",
             options=dict(maxfev=args.maxfev, xatol=1e-3, fatol=1e-6, adaptive=True, initial_simplex=simplex))
    Lb, best, ob = min(hist, key=lambda h: h[0])
    print(f"fit done in {(time.time() - t0) / 60:.1f} min, {len(hist)} evals; best {best}")
    out_all, sims = evaluate(F, best, keep=True)
    out_base = evaluate(F, {"delay_ms": 20.0})
    rp = srf.Replay()
    rp.apply(F.params(best, 32))
    bam_json = {k: float(v.value) for k, v in rp.models[0].get_parameters().items()}
    bam_json.update(model="m6", actuator="st3215hs_sim")
    res = dict(
        _doc="ST3215-HS BAM m6 fitted by scripts/servo_kpcmp_fit.py to the robot standing at firmware P16 and "
             "P32 (train: deploy/balance_probe_135812.csv P32 + 140205.csv P16 batteries, calibrate left leg in the "
             "air at P16; valid: 134222 kpcmp, 131135 sines, 135621 rocking, calibrate right leg), ONE parameter set for both gains. 'bam' loads with "
             "bam.model.load_model (actuator st3215hs_sim). Model kp = register value x kp_scale.",
        bam=bam_json, kp_scale=best["kp_scale"], delay_ms=best["delay_ms"], vin=12.1,
        replay=best | {"kp": 32.0 * best["kp_scale"]},  # P32 deployment (servo_walk_check / servo_standing_check)
        loss_deg=dict(fitted=out_all, current=out_base),
    )
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump(res, open(args.out, "w"), indent=2)
        print("wrote", args.out)
    print(json.dumps(res["loss_deg"], indent=1))
    print(std_table(F, sims, "fitted"))
    print(cal_table(F, sims["cal"], "fitted, in air"))


if __name__ == "__main__":
    main()

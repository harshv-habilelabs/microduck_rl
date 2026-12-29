"""ONE replay harness: a robot log's joint goals, fed through the servo model into the CPU
deployment sim, compared with what the robot logged (joint positions, load register, gyro).

    python scripts/replay_log.py LOG_full.csv --label "play stomp 2 " [--pre 80 --post 70]
    python scripts/replay_log.py gates            # the gate table (scripts/replay_gates.json)

Timing (meta.json row_semantics, t_read / t_write columns): row k = joint read k, IMU read k and the
goal written about 12.8 ms after read k. The sim tick k starts at read k, applies goal k with the
25 ms command delay (StandSim.DELAY_STEPS) and ends at read k+1, so sim state after tick k is compared
with row k+1.

The gait's ankle balance loop ran on the robot's own IMU; here its OUTPUT (the logged goals) is replayed,
so the sim gets no feedback of its own. A sim that drifts from the robot is not corrected.

Every number is computed by the same function (`measures`) from the robot's rows and from the sim's.
Body frame: x forward, y left, z up. Robot gyro -> body by robot_map imu (up +z chip, fwd -x chip):
body = (-gx, -gy, +gz). Roll > 0 = leaning LEFT = -(rotation about x); pitch > 0 = nose DOWN.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import math
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robot_regression as rr  # noqa: E402

LOAD_DUTY_PER_COUNT = 0.001
LEGS = [f"{s}_{j}" for s in ("left", "right") for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]


# ------------------------------------------------------------------------------------------ the log
def load_rows(path, label_prefix=None, pre=0, post=0, ticks=None):
    """-> dict of arrays for the rows whose label starts with label_prefix (+pre rows before, +post after),
    or for ticks=(a, b)."""
    with open(path, newline="") as fh:
        rd = csv.reader(fh)
        head = next(rd)
        rows = [r for r in rd if len(r) == len(head)]
    col = {n: i for i, n in enumerate(head)}
    labels = [r[col["label"]] for r in rows]
    if ticks is None:
        hit = [i for i, s in enumerate(labels) if s.startswith(label_prefix)]
        if not hit:
            raise SystemExit(f"no rows labelled {label_prefix!r} in {path}")
        a, b = max(0, hit[0] - pre), min(len(rows), hit[-1] + 1 + post)
        g0, g1 = hit[0] - a, hit[-1] + 1 - a
    else:
        a, b = ticks
        g0, g1 = 0, b - a
    rows = rows[a:b]

    def f(name):
        return np.array([float(r[col[name]]) if r[col[name]] not in ("", "nan") else np.nan for r in rows])

    names = [n[4:] for n in head if n.startswith("cmd_")]
    L = dict(names=names, t=f("t_read"), labels=labels[a:b], gait=(g0, g1), tick0=a,
             cmd=np.radians(np.stack([f(f"cmd_{n}") for n in names], 1)),
             q=np.radians(np.stack([f(f"q_{n}") for n in names], 1)),
             load=np.stack([f(f"load_{n}") for n in names], 1) * LOAD_DUTY_PER_COUNT,
             speed=np.stack([f(f"speed_{n}") for n in names], 1),
             volt=np.stack([f(f"volt_{n}") for n in names], 1))
    L["gyro"] = np.stack([-f("gyr_x"), -f("gyr_y"), f("gyr_z")], 1)          # body frame, rad/s
    L["acc"] = np.stack([-f("acc_x"), -f("acc_y"), f("acc_z")], 1)           # body frame, g (specific force)
    L["g_body"] = np.stack([f("g_body_x"), f("g_body_y"), f("g_body_z")], 1)
    return L


def load_sign(L):
    """Per joint, the sign s with s * load = joint-frame duty. Read off the data: the duty has the sign of
    goal - position (the servo is a P loop). Known-answer check: |correlation| must be clear (printed)."""
    s, c = [], []
    for j in range(len(L["names"])):
        e, l = L["cmd"][:, j] - L["q"][:, j], L["load"][:, j]
        k = np.isfinite(e) & np.isfinite(l)
        r = np.corrcoef(e[k], l[k])[0, 1] if k.sum() > 10 and np.std(l[k]) > 0 and np.std(e[k]) > 0 else 0.0
        s.append(1.0 if r >= 0 else -1.0); c.append(r)
    return np.array(s), np.array(c)


# ------------------------------------------------------------------------------------------ the sim
class ReplaySim(rr.StandSim):
    """StandSim started in the robot's logged joint pose; `mods` changes the model (sensitivity runs only)."""

    def __init__(self, q0, names, mods=None, pose="G"):
        self._q0, self._lognames, self.mods = q0, names, dict(mods or {})
        super().__init__(pose=pose)

    def reset(self):
        m = self.m
        if not getattr(self, "_modded", False):
            self._modded = True
            self.pose = np.array([self._q0[self._lognames.index(n)] for n in self.names])
            md = self.mods
            if "com_dz" in md:            # move the whole-robot CoM up by dz [m] with the trunk's CoM
                tb = m.body("trunk_base").id
                m.body_ipos[tb, 2] += md["com_dz"] * m.body_subtreemass[1] / m.body_mass[tb]
            if "friction" in md:
                for g in self.soles:
                    m.geom_friction[g, 0] = md["friction"]
                m.geom_friction[m.geom("floor").id, 0] = md["friction"] if "floor" in [m.geom(i).name for i in range(m.ngeom)] else m.geom_friction[0, 0]
            if "solref" in md:            # sole softness: (time constant s, damping ratio)
                for g in self.soles:
                    m.geom_solref[g] = md["solref"]
            if "solimp" in md:
                for g in self.soles:
                    m.geom_solimp[g, :len(md["solimp"])] = md["solimp"]
            if "backlash_scale" in md:
                for i in range(m.njnt):
                    if m.joint(i).name.endswith("_backlash"):
                        m.jnt_range[i] *= md["backlash_scale"]
            for k in ("torsional", "rolling"):
                if k in md:
                    for g in self.soles:
                        m.geom_friction[g, 1 if k == "torsional" else 2] = md[k]
            if "condim" in md:
                for g in self.soles:
                    m.geom_condim[g] = md["condim"]
        super().reset()
        self.leg_ctrl = self.bam.parts[0][0]

    def duty(self):
        a = self.leg_ctrl.model.actuator
        out = np.full(len(self.names), np.nan)
        if a.prev_duty is not None:
            out[self.bam.parts[0][1]] = np.asarray(a.prev_duty, float)
        return out

    def encoder(self):
        """what the servo's encoder reads: servo joint + its backlash joint."""
        m, d = self.m, self.d
        q = d.qpos[self.qadr].copy()
        for i, n in enumerate(self.names):
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"passive_{n}_backlash")
            if b >= 0:
                q[i] += d.qpos[m.jnt_qposadr[b]]
        return q

    def body_gyro(self):
        a = self.gyro.adr[0]
        return self.d.sensordata[a:a + 3].copy()

    def yaw(self):
        R = self.d.site_xmat[self.imu].reshape(3, 3)
        return math.atan2(R[1, 0], R[0, 0])


def replay(L, mods=None, settle_s=2.0):
    """-> dict like the log's: q (encoder), duty, gyro, pitch/roll, yaw, base xy, per row of L."""
    with contextlib.redirect_stdout(io.StringIO()):
        sim = ReplaySim(L["q"][0], L["names"], mods)
    order = [L["names"].index(n) for n in sim.names]
    cmd = L["cmd"][:, order]
    sim.hold(0.0)
    for _ in range(round(settle_s * 50)):
        sim.tick(cmd[0])
    n = len(cmd)
    out = dict(q=np.full((n, len(order)), np.nan), duty=np.full((n, len(order)), np.nan), gyro=np.full((n, 3), np.nan),
               pr=np.full((n, 2), np.nan), yaw=np.full(n, np.nan), xy=np.full((n, 2), np.nan), z=np.full(n, np.nan))
    fell = None

    def rec(k):
        out["q"][k], out["duty"][k], out["gyro"][k] = sim.encoder(), sim.duty(), sim.body_gyro()
        out["pr"][k], out["yaw"][k], out["xy"][k], out["z"][k] = sim.pitch_roll(), sim.yaw(), sim.d.qpos[:2], sim.d.qpos[2]

    rec(0)
    for k in range(n - 1):
        sim.tick(cmd[k])
        rec(k + 1)
        if abs(out["pr"][k + 1]).max() > 35 and fell is None:
            fell = k + 1
            break
    inv = [sim.names.index(nm) for nm in L["names"]]
    out["q"], out["duty"] = out["q"][:, inv], out["duty"][:, inv]
    out["fell"], out["sim"] = fell, sim
    return out


# ------------------------------------------------------------------------------------------ the numbers
def _fold(x, period_ticks):
    """mean cycle of x (trend over each cycle removed): -> array of period_ticks values"""
    P = int(round(period_ticks))
    n = len(x) // P
    if n < 2:
        return np.zeros(P)
    c = x[:n * P].reshape(n, P).copy()
    for row in c:
        row -= np.linspace(row[0], row[0] + (row[-1] - row[0]) * P / (P - 1), P, endpoint=False) if P > 1 else 0
    return (c - c.mean(1, keepdims=True)).mean(0)


def measures(gyro, period_s, gait, full=None, bias=None):
    """Gyro (body, rad/s, 50 Hz rows) -> the numbers of one gait. gait = (first row, last row + 1) of the gait;
    full = the rows of full amplitude inside it (default: the middle half).
    roll_pp / pitch_pp: peak to peak of the mean cycle of the integrated rate, deg.
    roll_phase: where in the cycle the mean roll cycle peaks to the LEFT, as a fraction (clock = gait start).
    yaw_deg: integrated yaw rate over the whole gait (+ = turns left, counter-clockwise from above).
    decay_rms: RMS roll rate, deg/s, from 0.2 to 1.2 s after the gait's last row."""
    g0, g1 = gait
    P = period_s * 50.0
    w = gyro - (bias if bias is not None else 0.0)
    if full is None:
        q = (g1 - g0) // 4
        full = (g0 + q, g1 - q)
    f0 = g0 + int(round(math.ceil((full[0] - g0) / P) * P))       # whole cycles, on the gait's clock
    seg = w[f0:full[1]]
    ok = np.isfinite(seg).all(1)
    seg = np.where(ok[:, None], seg, 0.0)
    ang = np.degrees(np.cumsum(seg, 0) * 0.02)
    roll, pitch = _fold(-ang[:, 0], P), _fold(ang[:, 1], P)
    k = np.arange(len(roll))
    ph = np.angle(np.sum(roll * np.exp(-2j * np.pi * k / len(roll))))       # fundamental: roll ~ cos(2 pi k/P + ph)
    post = w[g1 + 10:g1 + 60, 0]
    return dict(roll_pp=float(np.ptp(roll)), pitch_pp=float(np.ptp(pitch)),
                roll_phase=float((-ph / (2 * np.pi)) % 1.0),
                yaw_deg=float(np.degrees(np.nansum(w[g0:g1, 2]) * 0.02)),
                decay_rms=float(np.degrees(np.sqrt(np.nanmean(post ** 2)))) if len(post) > 5 else float("nan"),
                rollrate_rms=float(np.degrees(np.sqrt(np.mean(seg[:, 0] ** 2)))),
                pitchrate_rms=float(np.degrees(np.sqrt(np.mean(seg[:, 1] ** 2)))))


def period_of(label):
    import re
    m = re.search(r"\bT([\d.]+)", label)
    return float(m.group(1)) if m else None


def compare(L, S, period=None):
    g0, g1 = L["gait"]
    period = period or period_of(L["labels"][g0]) or 0.6
    still = slice(0, max(5, min(g0, 25)))
    bias = np.nanmean(L["gyro"][still], 0) if g0 >= 5 else np.zeros(3)
    end = S["fell"] or len(L["t"])
    R = measures(L["gyro"], period, (g0, g1), bias=bias)
    M = measures(S["gyro"], period, (g0, min(g1, end))) if end > g0 + 4 * period * 50 else None
    sgn, corr = load_sign(L)
    legs = [L["names"].index(n) for n in LEGS]
    k = slice(g0, min(g1, end))
    pos = np.degrees(np.sqrt(np.nanmean((S["q"][k] - L["q"][k]) ** 2, 0)))
    rd = (L["load"] * sgn)[k][:, legs]
    sd = S["duty"][k][:, legs]
    duty_frac = float(np.sqrt(np.nanmean((sd - rd) ** 2) / np.nanmean(rd ** 2)))
    duty_corr = [float(np.corrcoef(rd[:, i][np.isfinite(sd[:, i])], sd[:, i][np.isfinite(sd[:, i])])[0, 1]) for i in range(len(legs))]
    # standing still before the gait: tilt from the accelerometer (robot) and from gravity (sim)
    # the robot's OWN body gravity (g_body: chip axes + the map's mount trim, level_accel). The raw
    # accelerometer is not used: the chip sits 2.6 deg rolled on the trunk, and without the trim the
    # robot's resting roll reads +1.6 (left) where it is -1.0 (right). Found 2026-12-29.
    gb = np.nanmean(L["g_body"][still], 0)
    rob_pr = (math.degrees(math.atan2(gb[0], -gb[2])), math.degrees(math.atan2(gb[1], -gb[2])))
    return dict(period=period, robot=R, sim=M, fell_at_row=S["fell"], rows=len(L["t"]), gait=(g0, g1),
                pos_rms_deg={L["names"][j]: round(float(pos[j]), 2) for j in legs},
                pos_rms_legs=float(np.sqrt(np.mean(pos[legs] ** 2))),
                duty_err_frac=duty_frac, duty_corr=dict(zip(LEGS, np.round(duty_corr, 2))),
                load_sign=dict(zip(L["names"], sgn)), load_sign_corr=dict(zip(L["names"], np.round(corr, 2))),
                still_robot_pitch_roll=rob_pr, still_sim_pitch_roll=tuple(np.nanmean(S["pr"][still], 0)),
                still_duty_robot=dict(zip(LEGS, np.round(np.nanmean((L["load"] * sgn)[still][:, legs], 0), 3))),
                still_duty_sim=dict(zip(LEGS, np.round(np.nanmean(S["duty"][still][:, legs], 0), 3))),
                sim_travel_mm=[float(1000 * (S["xy"][min(g1, end) - 1, i] - S["xy"][g0, i])) for i in (0, 1)],
                sim_yaw_true_deg=float(np.degrees(np.unwrap(S["yaw"][g0:min(g1, end)])[-1] - S["yaw"][g0])) if end > g0 + 2 else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--label", required=True)
    ap.add_argument("--pre", type=int, default=80)
    ap.add_argument("--post", type=int, default=70)
    ap.add_argument("--mods", default="{}", help='json, e.g. {"com_dz": 0.01, "friction": 0.8}')
    ap.add_argument("--save")
    a = ap.parse_args()
    L = load_rows(a.log, a.label, a.pre, a.post)
    S = replay(L, json.loads(a.mods))
    C = compare(L, S)
    print(json.dumps(C, indent=1, default=float))
    if a.save:
        np.savez(a.save, **{f"L_{k}": v for k, v in L.items() if isinstance(v, np.ndarray)},
                 **{f"S_{k}": v for k, v in S.items() if isinstance(v, np.ndarray)})


if __name__ == "__main__":
    main()

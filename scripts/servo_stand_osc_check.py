"""Does a servo model reproduce what the deployed stand did on the robot at firmware P16 and P32?

Robot (2026-12-19), harness `stand` (phase policy ../phase_probe/nobatt_bkknee_1499.onnx, command 0):
  P16: calm, every target < 1.6 deg p2p.
  P32: deploy/stand_kp32_20261219_134920.csv, bursts of oscillation (5 s windows with leg
       targets 6-12 deg p2p, neck 10-13 deg, up to 49 / 109 deg in the worst one, target jumps
       up to 14 deg per tick) between quiet stretches.

Sim: deploy/sim_verify._closed_loop (harness + SimRobotIO, quantised encoders, MuJoCo IMU + noise,
no-battery backlash robot), the leg/neck ST3215-HS model patched with a fit's parameters at the
given register gain (model kp = P x kp_scale), command dead time fixed at the fit's value.
Optional trunk pushes every few seconds (a hand-sized velocity kick) to give a marginal loop
something to grow from.

    uv run scripts/servo_stand_osc_check.py --params bench_params/st3215hs/m6_robot_fit_20261219.json
    uv run scripts/servo_stand_osc_check.py                 # current model (kp 16 / 32, 10-30 ms)
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "deploy"))
sys.path.insert(0, HERE)

REAL = os.path.join(ROOT, "deploy", "stand_kp32_20261219_134920.csv")
LEGS = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
        "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"]


def window_stats(t, tgt, names, win=5.0):
    """per 5 s window: max leg target p2p, neck target p2p, max |d target| per tick (deg)."""
    li = [names.index(n) for n in LEGS]
    ni = names.index("neck_pitch")
    T = np.degrees(tgt)
    out = []
    a = t[0]
    while a + win <= t[-1] + 1e-9:
        k = (t >= a) & (t < a + win)
        if k.sum() > 10:
            out.append((float(np.ptp(T[k][:, li], 0).max()), float(np.ptp(T[k][:, ni])),
                        float(np.abs(np.diff(T[k], axis=0)).max())))
        a += win
    return np.array(out)


def summarize(ws):
    legs, neck, jump = ws[:, 0], ws[:, 1], ws[:, 2]
    return (f"legs p2p median {np.median(legs):.1f} max {legs.max():.1f} | neck p2p median {np.median(neck):.1f} "
            f"max {neck.max():.1f} | jump/tick max {jump.max():.1f} | windows legs>4 deg: {int((legs > 4).sum())}/{len(legs)}")


def real_summary():
    rows = list(csv.DictReader(open(REAL)))
    names = [k[4:] for k in rows[0] if k.startswith("tgt_")]
    t = np.array([float(r["t"]) for r in rows])
    tgt = np.array([[float(r[f"tgt_{n}"]) for n in names] for r in rows])
    return summarize(window_stats(t, tgt, names))


def run(params, P, seed, T, push, onnx):
    import sim_robot_io as sio
    import sim_verify as sv
    import servo_walk_check as swc
    from mjlab_microduck import motors

    with contextlib.redirect_stdout(io.StringIO()):
        sim = sio.make_sim(None)
    if params is not None:
        p = dict(params)
        p["kp"] = P * p.get("kp_scale", 1.0)
        swc.patch_servo(sim, p)
        lag = max(0, int(round(p["delay_ms"] / 5.0)))
        motors.DELAY_MIN_LAG = motors.DELAY_MAX_LAG = lag
    else:
        sim.bam.parts[0][0].model.actuator.kp = float(P)
    rng = np.random.default_rng(1000 + seed)
    log = {"t": [], "tgt": []}
    state = {"next": 3.0}
    names = None

    def cmd(t):
        return 0.0

    orig = sv._closed_loop

    # record targets and give pushes from inside the harness tick
    import harness

    real_step = harness.Harness.policy_step

    def policy_step(self, *a, **k):
        r = real_step(self, *a, **k)
        tt = self.io.now()
        log["t"].append(tt)
        log["tgt"].append(np.asarray(r["target"], float).copy())
        if push > 0 and tt >= state["next"]:
            d = self.io.d
            ang = rng.uniform(0, 2 * np.pi)
            d.qvel[0:2] += push * np.array([np.cos(ang), np.sin(ang)])
            state["next"] = tt + rng.uniform(3.0, 5.0)
        return r

    harness.Harness.policy_step = policy_step
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            rec = orig(onnx, seed, cmd, T, sim=sim)
    finally:
        harness.Harness.policy_step = real_step
    names = json.load(open(sio.CONSTANTS))["joint_names"]
    t = np.array(log["t"])
    tgt = np.array(log["tgt"])
    return window_stats(t - t[0], tgt, names), rec["fell"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", help="fit json (servo_kpcmp_fit 'replay' dict); default: current model")
    ap.add_argument("--gains", type=float, nargs="+", default=[16, 32])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--push", type=float, default=0.0, help="trunk velocity kick every 3-5 s (m/s)")
    args = ap.parse_args()

    import sim_robot_io as sio

    sio.use_nobatt()
    onnx = sio.NOBATT_ONNX
    params = None
    if args.params:
        P = json.load(open(args.params))
        params = P.get("replay", P)
    print(f"real P32 (robot log): {real_summary()}")
    for P in args.gains:
        for s in range(args.seeds):
            ws, fell = run(params, P, s, args.seconds, args.push, onnx)
            print(f"sim P{P:g} seed {s} push {args.push:g}: {summarize(ws)} | fell {fell}", flush=True)


if __name__ == "__main__":
    main()

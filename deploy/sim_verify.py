"""Verify harness.py against the repo's deployment sim (Mac only).

    uv run python deploy/sim_verify.py equivalence      # harness obs/actions vs infer_policy.PolicyInference
    uv run python deploy/sim_verify.py stand            # closed loop, 10 s, zero command
    uv run python deploy/sim_verify.py walk             # closed loop, 0.2 m/s command
    uv run python deploy/sim_verify.py stop             # ramped vs instant stops from 0.2 and 0.25 m/s
    uv run python deploy/sim_verify.py flat             # feet-flat check: true zeros vs injected zero errors
    uv run python deploy/sim_verify.py all

Policy default: ../phase_probe/lightdr_749.onnx (override with --onnx).
--nobatt: the NO-BATTERY policy (../phase_probe/nobatt_bkknee_1499.onnx, backward knees) on the no-battery
BACKLASH model with the encoder view (sim_robot_io.use_nobatt), policy_constants_nobatt.json.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import harness  # noqa: E402
import sim_robot_io as sio  # noqa: E402

DEFAULT_ONNX = os.path.join(os.path.dirname(os.path.dirname(HERE)), "phase_probe", "lightdr_749.onnx")


def equivalence(onnx, steps=400, seed=1, schedule=((0, 0.0), (120, 0.2), (260, 0.1), (330, 0.0))):
    """Same MuJoCo states through the harness (SimRobotIO, ideal sensors) and through
    infer_policy.PolicyInference; the sim is driven by infer_policy's targets."""
    import contextlib
    import io as _io

    sim = sio.make_sim(onnx)
    io = sio.SimRobotIO(sim, ideal=True)
    io.reset(seed)
    p = sim.policy
    p.bam_delay = io.delay
    p.last_action = np.zeros(14, np.float32)
    p.phase_tick = 0
    h = sio.make_harness(io, onnx, gravity="accel")
    h.startup(ping=False)
    h.tick = 0
    h.last_action = np.zeros(14, np.float32)
    sched = dict(schedule)
    vx = 0.0
    d_obs, d_act, d_phase, d_tgt, fell, n_phase = [], [], [], [], None, 0
    for k in range(steps):
        if k in sched:
            vx = sched[k]
            with contextlib.redirect_stdout(_io.StringIO()):
                p.set_vel_cmd(vx, 0.0, 0.0)
        r = h.policy_step(np.array([vx, 0.0, 0.0]), write=False)
        obs_p = p.get_observations()
        act_p = p.infer()
        d_obs.append(np.abs(r["obs"] - obs_p).max())
        a, b = h.ob.offset.get("gait_phase_sin_cos", (0, 0))
        d_phase.append(np.abs(r["obs"][a:b] - obs_p[a:b]).max() if b else 0.0)
        n_phase += int(b > a and np.any(obs_p[a:b] != 0))
        d_act.append(np.abs(r["action"] - act_p).max())
        tgt = p.default_pose + act_p * p.action_scale
        d_tgt.append(np.abs(np.clip(r["target"], h.lo, h.hi) - tgt).max())
        p.set_position_targets(tgt)
        io.sleep(h.dt)
        if fell is None and io.fallen():
            fell = k
    out = dict(steps=steps, max_obs_diff=float(max(d_obs)), max_phase_diff=float(max(d_phase)),
               max_action_diff=float(max(d_act)), max_target_diff_after_clamp=float(max(d_tgt)),
               phase_nonzero_ticks=n_phase, fell_at_tick=fell,
               x_m=float(io.d.qpos[sim.free]))
    return out


def _closed_loop(onnx, seed, command_fn, T, cap=0.2, ramp_step=0.05, ramp_ticks=10, gravity="filter", tau=1.0,
                 sim=None, log_path=None):
    sim = sim or sio.make_sim(None)
    io = sio.SimRobotIO(sim, ideal=False)
    io.reset(seed)
    h = sio.make_harness(io, onnx, gravity=gravity, tau=tau, cap=cap, ramp_step=ramp_step,
                         ramp_ticks=ramp_ticks, log_path=log_path)
    h.startup(ping=False)
    io.hold_trunk(True)  # like the user: hold it during torque-on and the ramp, then let go
    h.torque_on()
    h.ramp_to(h.home, seconds=2.0)
    io.hold_trunk(False)
    h.settle(0.3)
    rec = dict(t=[], v=[], cmd=[], grav_err=[], fell=None)

    def on_tick(hh, r):
        t = io.now()
        rec["t"].append(t)
        rec["v"].append(io.fwd_vel())
        rec["cmd"].append(hh.ramp.current)
        R = io.trunk_R()
        g_true = R.T @ np.array([0, 0, -1.0])
        rec["grav_err"].append(np.degrees(np.arccos(np.clip(g_true @ hh.g_b, -1, 1))))
        if rec["fell"] is None and io.fallen():
            rec["fell"] = t

    h.open_log(h.policy_header())
    try:
        reason, stats = h.run_policy(duration=T, command_fn=command_fn, on_tick=on_tick)
    except harness.Fault as e:
        reason, stats = f"fault: {e}", {}
        if rec["fell"] is None:
            rec["fell"] = io.now()
    finally:
        h.close_log()
    for k in ("t", "v", "cmd", "grav_err"):
        rec[k] = np.array(rec[k])
    rec.update(reason=reason, clamped=h.clamped, stats=stats, sim=sim)
    return rec


def stand(onnx, seeds=3, T=10.0):
    sim = sio.make_sim(None)
    rows = []
    for s in range(seeds):
        r = _closed_loop(onnx, s, lambda t: 0.0, T, sim=sim)
        rows.append(dict(seed=s, fell=r["fell"], drift_v=round(float(np.mean(r["v"][100:])), 3) if len(r["v"]) > 100 else None,
                         grav_err_rms_deg=round(float(np.sqrt(np.mean(r["grav_err"] ** 2))), 2),
                         clamped=r["clamped"], reason=r["reason"]))
    return rows


def walk(onnx, seeds=3, T=12.0, v=0.2, gravity="filter", tau=1.0):
    sim = sio.make_sim(None)
    rows = []
    for s in range(seeds):
        r = _closed_loop(onnx, s, lambda t: v, T, sim=sim, gravity=gravity, tau=tau)
        sel = (r["t"] - r["t"][0] >= 4.0) if len(r["t"]) else np.zeros(0, bool)
        if not sel.any():
            rows.append(dict(seed=s, fell=r["fell"], speed=None, reason=r["reason"]))
            continue
        rows.append(dict(seed=s, fell=r["fell"], speed=round(float(np.mean(r["v"][sel])), 3),
                         grav_err_rms_deg=round(float(np.sqrt(np.mean(r["grav_err"][sel] ** 2))), 2),
                         grav_err_max_deg=round(float(np.max(r["grav_err"][sel])), 2),
                         clamped=r["clamped"], reason=r["reason"]))
    return rows


def stop(onnx, seeds=6, speeds=(0.2, 0.25), walk_s=6.0, after_s=4.0):
    """Walk at v, then command 0: harness ramp (0.05 m/s per 0.2 s) vs instant stop."""
    sim = sio.make_sim(None)
    res = {}
    for v in speeds:
        for label, step, ticks in (("ramped", 0.05, 10), ("instant", 10.0, 1)):
            falls, fall_after_stop = 0, 0
            for s in range(seeds):
                r = _closed_loop(onnx, 100 + s, lambda t, v=v: v if t < walk_s else 0.0, walk_s + after_s,
                                 cap=v, ramp_step=step, ramp_ticks=ticks, sim=sim)
                if r["fell"] is not None:
                    falls += 1
                    t0 = r["t"][0]
                    fall_after_stop += int(r["fell"] - t0 >= walk_s)
            res[f"{label} stop from {v}"] = f"{falls}/{seeds} fell ({fall_after_stop} after the stop command)"
    return res


def flat_check(cases=None, seed=0, mode="held"):
    """The setup's feet-flat check on the sim robot at HOME, integer encoder steps. Zero errors are
    injected into the harness's map (the sim robot's wiring stays true): reading error e deg per joint.

    mode "held":     trunk held upright 2 mm above the floor, soles exactly level (the check's
                     assumption holds exactly): what the check reads is the zero error alone.
    mode "standing": the robot stands on the floor on its own (servos holding HOME, physics, MuJoCo
                     accelerometer + noise). The CAD sole is not flat (rocker-shaped hull), so the
                     feet rock onto a facet and the check also sees that tilt."""
    import copy
    import json

    c = json.load(open(sio.CONSTANTS))
    names = c["joint_names"]
    cases = cases or {
        "true zeros": {},
        "left_knee +2.5": {"left_knee": 2.5},
        "right_hip_roll -2": {"right_hip_roll": -2.0},
        "left hip_pitch +2 & knee +2 (sole angle unchanged: blind spot)": {"left_hip_pitch": 2.0, "left_knee": 2.0},
        "all legs random 2-3": "random",
    }
    sim = sio.make_sim(None)
    out = {}
    for label, errs in cases.items():
        io = sio.SimRobotIO(sim, ideal=False, seed=seed)
        io.reset(seed)
        h = sio.make_harness(io, None)
        h.startup(ping=False)
        h.torque_on()
        h.send(h.home)
        if mode == "held":
            io.d.qpos[sim.free + 2] += 0.002
            io.hold_trunk(True)  # read_imu: gravity only while held
        io.sleep(1.5)  # settle
        if errs == "random":
            rng = np.random.default_rng(seed + 7)
            legs = harness.LegKinematics(c).joint_idx
            errs = {names[j]: float(rng.choice([-1, 1]) * rng.uniform(2, 3)) for j in legs}
        m = copy.deepcopy(io.rmap)
        for j in m["joints"]:
            e = errs.get(j["name"], 0.0)
            j["zero_steps"] = j["zero_steps"] - j["sign"] * np.radians(e) / io.jm_true.rad_per_step[names.index(j["name"])]
        jm = harness.JointMap(m, c)
        ui = harness.ConsoleUI(yes=True)
        lines = []
        ui.say = lambda msg="", lines=lines: lines.append(msg)
        mt = harness.feet_flat_check(io, jm, c, ui, harness.ImuFrame(m["imu"]["up"], m["imu"]["fwd"]))
        out[label] = dict(errors_deg={k: round(v, 2) for k, v in errs.items()},
                          residual_left_pitch_roll=np.round(mt["residual_left_deg"], 2).tolist(),
                          residual_right_pitch_roll=np.round(mt["residual_right_deg"], 2).tolist(),
                          lr_height_mm=round(1000 * mt["dz"], 2), lr_tilt_mismatch=np.round(mt["mismatch_deg"], 2).tolist(),
                          imu_pitch_roll=np.round(np.degrees(mt["imu"]), 2).tolist(), warn=mt["warn"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("equivalence", "stand", "walk", "stop", "gravity", "flat", "all"))
    ap.add_argument("--onnx", default=None)
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--nobatt", action="store_true", help="no-battery policy + backlash model + encoder view")
    args = ap.parse_args()
    if args.nobatt:
        args.onnx = args.onnx or sio.NOBATT_ONNX
        sio.use_nobatt(args.onnx)
    args.onnx = args.onnx or DEFAULT_ONNX
    todo = ["equivalence", "stand", "walk", "stop"] if args.what == "all" else [args.what]
    for w in todo:
        if w == "equivalence":
            print("equivalence:", equivalence(args.onnx), flush=True)
        elif w == "stand":
            for r in stand(args.onnx, seeds=args.seeds or 3):
                print("stand:", r, flush=True)
        elif w == "walk":
            for r in walk(args.onnx, seeds=args.seeds or 3):
                print("walk 0.2:", r, flush=True)
        elif w == "stop":
            for k, v in stop(args.onnx, seeds=args.seeds or 6).items():
                print(f"{k}: {v}", flush=True)
        elif w == "flat":
            for mode in ("held", "standing"):
                for k, v in flat_check(mode=mode).items():
                    print(f"flat {mode} [{k}]:", v, flush=True)
        elif w == "gravity":
            for mode, tau in (("filter", 0.25), ("filter", 0.5), ("filter", 1.0), ("accel", 0.0)):
                rows = walk(args.onnx, seeds=args.seeds or 2, gravity=mode, tau=tau)
                print(f"gravity {mode} tau {tau}:", rows, flush=True)


if __name__ == "__main__":
    main()

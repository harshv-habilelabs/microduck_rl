"""Run the deployed no-battery phase-walk policy in the CPU deployment sim with a servo model.

Same sim as deploy/sim_robot_io.use_nobatt() + make_sim() (phase_walk_rehearsal.Rehearsal on the
backlash no-battery scene, encoder-through-backlash, Feetech BAM), with the ST3215-HS BAM model
and the command delay replaced by a fit from scripts/servo_replay_fit.py. Reports knee
peak-to-peak (encoder), knee tracking error (target sent - encoder), trunk tilt, falls.

    uv run scripts/servo_walk_check.py                       # current model (10-30 ms random delay)
    uv run scripts/servo_walk_check.py --params bench_params/st3215hs/m6_robot_fit_20261219.json
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "deploy"))
sys.path.insert(0, HERE)

import mujoco  # noqa: E402


def patch_servo(sim, p):
    """Apply fitted params to the leg BAM controller of a Rehearsal (same rules as Replay.apply)."""
    ctrl = sim.bam.parts[0][0]
    bm = ctrl.model
    params = bm.get_parameters()
    base = {k: v.value for k, v in params.items()}
    s = p.get("load_friction_scale", 1.0)
    for k in params:
        if k.startswith("load_friction"):
            params[k].value = base[k] * s
    for k, v in p.items():
        if k in params:
            params[k].value = v
    act = bm.actuator
    act.kp = p.get("kp", act.kp)
    act.vin = p.get("vin", 12.1)
    if "max_current" in p:
        act.max_current = p["max_current"]
    m = sim.model
    m.dof_armature[ctrl.dof_indexes] = bm.armature.value
    lim = act.vin * bm.kt.value / bm.R.value
    for a in ctrl.act_indexes:
        m.actuator_forcerange[a] = (-lim, lim)
    mujoco.mj_setConst(m, sim.data)
    slew = p.get("duty_slew")
    if hasattr(act, "duty_slew"):  # motors.FeetechActuator models the slew itself
        act.duty_slew = slew
        act.target_speed = p.get("target_speed")
        act.duty_tau = p.get("duty_tau")
        act.reset_slew()
        slew = None
    if slew:
        orig = act.compute_control
        st = {"prev": None, "t": -1.0}

        def cc(q_target, q, dq, dt):
            v = orig(q_target, q, dq, dt)
            duty = v / act.vin
            if st["prev"] is None or sim.data.time < st["t"]:
                st["prev"] = duty
            st["t"] = sim.data.time
            duty = np.clip(duty, st["prev"] - slew * 0.005, st["prev"] + slew * 0.005)
            st["prev"] = duty
            return duty * act.vin
        act.compute_control = cc


def run(sim, T, seed, vx, motors, ip):
    import phase_walk_rehearsal as pwr

    m, d, bam = sim.model, sim.data, sim.bam
    rng = np.random.default_rng(seed)
    mujoco.mj_resetData(m, d)
    d.qpos[sim.free:sim.free + 3] = [0, 0, sim.home_z]
    d.qpos[sim.free + 3:sim.free + 7] = [1, 0, 0, 0]
    d.qpos[sim.qadr] = sim.home + (rng.uniform(-0.05, 0.05, 14) if seed else 0)
    bam.reset(d.qpos)
    bam.q_target[:] = sim.home
    for c, _ in bam.parts:
        c.last_ts = 0.0
    delay = ip.BamCommandDelay(motors.DELAY_MIN_LAG, motors.DELAY_MAX_LAG, seed=seed)
    delay.reset(sim.home)
    p = sim.policy
    p.bam_delay = delay
    p.last_action = np.zeros(14, np.float32)
    p.phase_tick = 0
    p.gait_period = sim.gait_period
    with contextlib.redirect_stdout(io.StringIO()):
        p.set_vel_cmd(vx, 0.0, 0.0)
    mujoco.mj_forward(m, d)
    ctl = pwr.policy_controller(sim)
    names = sim.names
    bl = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"passive_{n}_backlash") for n in names]
    bla = np.array([m.jnt_qposadr[j] if j >= 0 else 0 for j in bl])
    blm = np.array([1.0 if j >= 0 else 0.0 for j in bl])
    enc, tgt, tilt, x = [], [], [], []
    fell = None
    for k in range(int(T * 50)):
        t = np.asarray(ctl(k, sim), float)
        delay.command = t.copy()
        for _ in range(4):
            delay.apply(bam)
            bam.update()
            mujoco.mj_step(m, d)
        R = d.xmat[sim.trunk].reshape(3, 3)
        tilt.append(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
        enc.append(d.qpos[sim.qadr] + d.qpos[bla] * blm)
        tgt.append(t)
        x.append(d.qpos[sim.free])
        if fell is None and (R[2, 2] < np.cos(np.radians(60)) or d.xpos[sim.trunk, 2] < 0.09):
            fell = (k + 1) / 50
    return np.array(enc), np.array(tgt), np.array(tilt), np.array(x), fell


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params")
    ap.add_argument("--vx", type=float, default=0.1)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    import sim_robot_io as sio
    import infer_policy as ip
    from mjlab_microduck import motors

    sio.use_nobatt()
    with contextlib.redirect_stdout(io.StringIO()):
        sim = sio.make_sim(sio.NOBATT_ONNX)
    label = "current model, delay 10-30 ms"
    if args.params:
        P = json.load(open(args.params))
        p = P.get("replay", P)
        patch_servo(sim, p)
        lag = max(0, int(round(p["delay_ms"] / 5.0)))
        motors.DELAY_MIN_LAG = motors.DELAY_MAX_LAG = lag
        label = f"{os.path.basename(args.params)}, delay {lag * 5} ms fixed"
    knees = [sim.names.index(n) for n in ("left_knee", "right_knee")]
    print(f"{label}; vx {args.vx} m/s, {args.seconds} s, {args.seeds} seeds")
    print("| seed | knee p2p enc (deg) | knee p2p target | knee |tgt-enc| max / rms (deg) | tilt max / mean (deg) | dist m | fell |")
    print("|---|---|---|---|---|---|---|")
    for s in range(args.seeds):
        enc, tgt, tilt, x, fell = run(sim, args.seconds, s, args.vx, motors, ip)
        n0 = 100  # skip 2 s
        e, g = np.degrees(enc[n0:, knees]), np.degrees(tgt[n0:, knees])
        err = g - e  # target sent at tick k vs encoder at the end of tick k
        p2p = np.mean([np.percentile(e[:, i], 99) - np.percentile(e[:, i], 1) for i in range(2)])
        p2pt = np.mean([np.percentile(g[:, i], 99) - np.percentile(g[:, i], 1) for i in range(2)])
        print(f"| {s} | {p2p:.1f} | {p2pt:.1f} | {np.abs(err).max():.1f} / {np.sqrt(np.mean(err ** 2)):.1f} "
              f"| {tilt[n0:].max():.1f} / {tilt[n0:].mean():.1f} | {x[-1]:.2f} | {fell} |", flush=True)


if __name__ == "__main__":
    main()

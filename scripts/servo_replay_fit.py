"""Replay the robot's servo calibration log in the CPU sim and fit the ST3215-HS BAM model.

Data: deploy/calibrate_*.csv written by `deploy/harness.py calibrate` (robot hung in the
air; per leg joint: sines 0.5/1/2/3/4 Hz of 8 deg, then steps +8/0/-8/0 deg of 1 s, around
HOME; the other legs and the neck hold HOME; 200 Hz loop; servo goal speed/acc 0/0, i.e.
the plain firmware P loop; meas_rad / cmd_rad are policy radians, read with the
calibrated robot_map).

Sim: the deployed no-battery backlash robot (phase_probe/nobatt_sim scene, same as
deploy/sim_robot_io.use_nobatt) with the trunk WELDED in the air (freejoint removed),
Feetech BAM actuators exactly as scripts/infer_policy.load_mujoco_with_feetech builds
them (ST3215-HS legs+neck, SCS0009 head), encoder-through-backlash PD feedback,
200 Hz physics. Each joint's recorded cmd_rad goes to that joint with a constant
dead time D (linear interpolation of the 200 Hz command for fractional D); the sim
encoder angle is compared to meas_rad at the log's timestamps.

Loss: per joint and segment, RMS of (sim - real) after removing the segment's mean
difference (static offsets = calibration zero + gravity droop, reported separately).

    uv run scripts/servo_replay_fit.py baseline                    # current model, D = 20 ms (training mean)
    uv run scripts/servo_replay_fit.py eval --params bench_params/st3215hs/m6_robot_fit_20261219.json
    uv run scripts/servo_replay_fit.py fit --out bench_params/st3215hs/m6_robot_fit_20261219.json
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import mujoco  # noqa: E402

CSV = os.path.join(ROOT, "deploy", "calibrate_20261219_110540.csv")
CONSTANTS = os.path.join(ROOT, "deploy", "policy_constants_nobatt.json")
SCENE = os.path.join(ROOT, "src", "mjlab_microduck", "robot", "microduck", "scene_walk_backlash_nobatt.xml")
DT = 0.005
TRAIN_SEGS = ("sine_0.5Hz", "sine_1Hz", "sine_3Hz", "sine_4Hz", "step_+", "step_0", "step_-")
VALID_SEGS = ("sine_2Hz",)
FREQS = (0.5, 1, 2, 3, 4)
ENC = 2 * np.pi / 4096


# ----------------------------------------------------------------------------- data
def load_log(path=CSV):
    rows = list(csv.DictReader(open(path)))
    runs = OrderedDict()
    for r in rows:
        runs.setdefault(r["joint"], []).append(r)
    out = OrderedDict()
    for j, L in runs.items():
        t = np.array([float(x["t"]) for x in L])
        out[j] = dict(t=t - t[0], cmd=np.array([float(x["cmd_rad"]) for x in L]),
                      meas=np.array([float(x["meas_rad"]) for x in L]),
                      seg=np.array([x["segment"] for x in L]),
                      volt=float(np.nanmedian([float(x["volt"]) for x in L])))
    return out


# ----------------------------------------------------------------------------- metrics
def sine_gain_lag(t, cmd, meas, f):
    keep = t >= t[0] + 1.0 / f  # drop the first cycle
    tt = t[keep]
    A = np.c_[np.sin(2 * np.pi * f * tt), np.cos(2 * np.pi * f * tt), np.ones_like(tt)]
    pc = np.linalg.lstsq(A, cmd[keep], rcond=None)[0]
    pm = np.linalg.lstsq(A, meas[keep], rcond=None)[0]
    H = (pm[0] + 1j * pm[1]) / (pc[0] + 1j * pc[1])
    return abs(H), (-np.angle(H)) % (2 * np.pi) / (2 * np.pi * f) * 1000.0  # lag in [0, T)


def step_events(run):
    """Indices of the three steps that start from rest: step_0 (after +), step_-, step_0 (after -)."""
    seg = run["seg"]
    starts = [i for i in range(1, len(seg)) if seg[i] != seg[i - 1]]
    return [i for i in starts if seg[i] in ("step_0", "step_-")]


def step_metrics(t, cmd, meas, i0, n=200):
    base = np.mean(meas[max(i0 - 10, 0):i0])
    m = meas[i0:i0 + n]
    tt = t[i0:i0 + n] - t[i0]
    fin = np.mean(m[-40:])
    s = np.sign(cmd[i0] - cmd[i0 - 1])
    y = (m - base) * s
    dead = tt[np.argmax(y > 3 * ENC)] if np.any(y > 3 * ENC) else np.nan
    yn = (m - base) / (fin - base)
    t90 = tt[np.argmax(yn > 0.9)]
    v = np.abs(np.diff(m) / np.diff(tt))
    vmax = np.max(np.convolve(v, np.ones(3) / 3, mode="valid"))
    return dict(dead=dead * 1000, t90=t90 * 1000, vmax=vmax, ss_err=abs(cmd[i0 + n - 1] - fin))


def run_metrics(run, meas):
    t, cmd, seg = run["t"], run["cmd"], run["seg"]
    out = {}
    for f in FREQS:
        k = seg == f"sine_{f:g}Hz"
        out[f"{f:g}Hz"] = sine_gain_lag(t[k], cmd[k], meas[k], f)
    st = [step_metrics(t, cmd, meas, i) for i in step_events(run)]
    out["step"] = {key: float(np.mean([s[key] for s in st])) for key in st[0]}
    return out


def seg_errors(run, sim):
    """{segment: rms of (sim - real) minus its mean}, {segment: mean offset}"""
    rms, off = {}, {}
    for s in OrderedDict.fromkeys(run["seg"]):
        k = run["seg"] == s
        e = sim[k] - run["meas"][k]
        off[s] = float(np.mean(e))
        rms[s] = float(np.sqrt(np.mean((e - e.mean()) ** 2)))
    return rms, off


# ----------------------------------------------------------------------------- sim
class Replay:
    """Trunk-welded deployment sim; `params` are applied to the ST3215-HS BAM model."""

    def __init__(self, scene=SCENE, physics_dt=DT, fixed=True, spec_hook=None, st_json=None):
        import infer_policy as ip
        from bam.model import load_model
        from bam.mujoco import MujocoController
        from mjlab_microduck import motors
        import re

        self.motors = motors
        c = json.load(open(CONSTANTS))
        spec = mujoco.MjSpec.from_file(scene)
        if spec_hook is not None:  # e.g. scripts/foot_tilt_check.py: a different foot collision shape
            spec_hook(spec)
        if fixed:
            spec.delete(spec.joint("trunk_base_freejoint"))
            spec.body("trunk_base").pos = [0, 0, 0.5]
        for k in list(spec.keys):
            spec.delete(k)

        # st_json: another ST3215 parameter file (motors.ST3215HS_JSON = exploration v0); None = the default
        groups = ((st_json or motors.ST3215HS_JSON, motors.LEG_JOINTS_EXPR, 12.1),
                  (motors.SCS0009_JSON, motors.HEAD_JOINTS_EXPR, 6.0))
        self.models = [load_model(g[0]) for g in groups]
        for bm, g in zip(self.models, groups):
            bm.actuator.vin = g[2]
        names, joints = [], []
        for act in spec.actuators:
            tgt = act.target
            tn = tgt.name if hasattr(tgt, "name") else str(tgt)
            if tn.startswith("passive_"):
                continue
            hit = [bm for bm, g in zip(self.models, groups) if re.fullmatch(g[1], tn)][0]
            lim = hit.actuator.vin * hit.kt.value / hit.R.value
            act.set_to_motor()
            act.forcelimited = True
            act.forcerange = (-10 * lim, 10 * lim)  # re-set per parameter set in apply()
            act.ctrllimited = False
            act.gear = [1.0, 0, 0, 0, 0, 0]
            names.append(act.name)
            joints.append(tn)
            j = spec.joint(tn)
            j.damping = np.zeros((3, 1))
            j.frictionloss = 0.0
            j.solref_friction = ip.BAM_STIFF_SOLREF_FRICTION
            j.solimp_friction = ip.BAM_STIFF_SOLIMP_FRICTION
        self.model = m = spec.compile()
        m.opt.timestep = physics_dt
        # with the trunk welded to the world MuJoCo's parent-child contact filter no longer
        # applies to trunk/hip-yaw links (they collide in the CAD pose); in the air nothing
        # touches anything, so contacts are off.
        if fixed:
            m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        self.dt = physics_dt
        self.data = d = mujoco.MjData(m)
        self.joints = joints
        self.parts = []
        for bm, (_, expr, _) in zip(self.models, groups):
            idx = np.array([i for i, jn in enumerate(joints) if re.fullmatch(expr, jn)])
            ctrl = MujocoController(bm, [names[i] for i in idx], m, d)
            self.parts.append((ctrl, idx))
        # encoder = servo + backlash joint (BacklashEncoderBamActuator / bk_sim patch)
        self.qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in joints])
        bl = []
        for n in joints:
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"passive_{n}_backlash")
            bl.append(int(m.jnt_qposadr[jid]) if jid >= 0 else -1)
        self.bl = np.array(bl)
        self.blmask = (self.bl >= 0).astype(float)
        self.bl[self.bl < 0] = 0
        for ctrl, idx in self.parts:
            qi, qa, mk = np.asarray(ctrl.qpos_indexes), self.bl[idx], self.blmask[idx]
            orig = ctrl.update

            def update(orig=orig, qi=qi, qa=qa, mk=mk, d=d):
                saved = d.qpos[qi].copy()
                d.qpos[qi] = saved + d.qpos[qa] * mk
                try:
                    orig()
                finally:
                    d.qpos[qi] = saved
            ctrl.update = update
        names_c = c["joint_names"]
        self.home = np.array([c["home_rad"][names_c.index(j)] for j in joints])
        self.base = {k: p.value for k, p in self.models[0].get_parameters().items()}
        self.base_kp = self.models[0].actuator.kp
        self.base_pwm = self.models[0].actuator.max_pwm
        self.leg_ctrl, self.leg_idx = self.parts[0]
        self.act_ids = np.array([m.actuator(n).id for n in names])
        # optional firmware PWM slew limit (duty units per second) on the ST3215 law:
        # the 'load' register of the log (= PWM duty) ramps at ~4/s after a step and
        # lags the P law at 4 Hz, while at <= 3 Hz it follows the error with no lag.
        self.slew, self.prev_duty = None, None
        act = self.models[0].actuator
        orig_cc = act.compute_control

        def compute_control(q_target, q, dq, dt, act=act, orig=orig_cc):
            v = orig(q_target, q, dq, dt)
            if self.slew is None:
                return v
            duty = v / act.vin
            if self.prev_duty is None:
                self.prev_duty = duty
            st = self.slew * self.dt
            duty = np.clip(duty, self.prev_duty - st, self.prev_duty + st)
            self.prev_duty = duty
            return duty * act.vin
        act.compute_control = compute_control

    # parameters: dict with any of the BAM parameter names, plus kp, max_pwm, vin, delay_ms,
    # load_friction_scale (multiplies all load_friction_* terms), max_current [A]
    def apply(self, p):
        bm = self.models[0]
        params = bm.get_parameters()
        for k, v in self.base.items():
            params[k].value = v
        s = p.get("load_friction_scale", 1.0)
        for k in params:
            if k.startswith("load_friction"):
                params[k].value = self.base[k] * s
        for k, v in p.items():
            if k in params:
                params[k].value = v
        bm.actuator.kp = p.get("kp", self.base_kp)
        bm.actuator.max_pwm = p.get("max_pwm", self.base_pwm)
        bm.actuator.vin = p.get("vin", 12.1)
        bm.actuator.max_current = p.get("max_current")  # firmware current limit [A] (None = off)
        m = self.model
        dofs = self.leg_ctrl.dof_indexes
        m.dof_armature[dofs] = bm.armature.value
        lim = bm.actuator.vin * bm.kt.value / bm.R.value
        for i in self.leg_idx:
            m.actuator_forcerange[self.act_ids[i]] = (-lim, lim)
        mujoco.mj_setConst(m, self.data)
        if hasattr(bm.actuator, "duty_slew"):  # motors.FeetechActuator models the slew itself
            bm.actuator.duty_slew = p.get("duty_slew")
            bm.actuator.target_speed = p.get("target_speed")  # firmware setpoint rate limit [rad/s]
            bm.actuator.duty_tau = p.get("duty_tau")  # first-order lag on the PWM duty [s]
            bm.actuator.reset_slew()
            self.slew = None
        else:
            self.slew = p.get("duty_slew")

    def replay(self, run, joint, delay_ms, settle=0.5):
        m, d = self.model, self.data
        j = self.joints.index(joint)
        mujoco.mj_resetData(m, d)
        self.prev_duty = None
        q0 = self.home.copy()
        d.qpos[self.qadr] = q0
        for ctrl, idx in self.parts:
            ctrl.reset(d.qpos)
            ctrl.last_ts = 0.0
        mujoco.mj_forward(m, d)
        tgt = q0.copy()

        def step():
            for ctrl, idx in self.parts:
                ctrl.q_target = tgt[idx].copy()
                ctrl.update()
            mujoco.mj_step(m, d)

        for _ in range(int(settle / self.dt)):
            step()
        t, cmd = run["t"], run["cmd"]
        n = int(np.ceil(t[-1] / self.dt)) + 2
        ts = np.arange(n) * self.dt
        # target at sim time s: command at s - D (linear interp of the 200 Hz stream; before
        # the log starts the joint holds its first command = HOME)
        tq = np.interp(ts - delay_ms / 1000.0, t, cmd, left=cmd[0])
        enc = np.empty(n + 1)
        enc[0] = d.qpos[self.qadr[j]] + d.qpos[self.bl[j]] * self.blmask[j]
        for k in range(n):
            tgt[j] = tq[k]
            step()
            enc[k + 1] = d.qpos[self.qadr[j]] + d.qpos[self.bl[j]] * self.blmask[j]
        te = np.arange(n + 1) * self.dt
        # the harness reads the position ~1 ms after sending (single status read)
        return np.interp(t + 0.001, te, enc)

    def evaluate(self, runs, p):
        self.apply(p)
        out = {}
        for joint, run in runs.items():
            sim = self.replay(run, joint, p.get("delay_ms", 20.0))
            out[joint] = sim
        return out


def loss(runs, sims, segs):
    se, n = 0.0, 0
    for joint, run in runs.items():
        rms, _ = seg_errors(run, sims[joint])
        for s in segs:
            se += rms[s] ** 2
            n += 1
    return float(np.sqrt(se / n))


# ----------------------------------------------------------------------------- report
def table(runs, sims, title):
    lines = [f"### {title}", ""]
    hdr = "| joint | " + " | ".join(f"{f:g}Hz gain / lag ms" for f in FREQS) + " | step dead / t90 ms | step vmax rad/s | RMS train / valid (deg) |"
    lines += [hdr, "|" + "---|" * (len(FREQS) + 5)]
    agg = []
    for joint, run in runs.items():
        sim = run["meas"] if sims is None else sims[joint]
        mt = run_metrics(run, sim)
        cells = [f"{mt[f'{f:g}Hz'][0]:.2f} / {mt[f'{f:g}Hz'][1]:.0f}" for f in FREQS]
        st = mt["step"]
        if sims is None:
            r = "-"
        else:
            rms, _ = seg_errors(run, sim)
            rt = np.degrees(np.sqrt(np.mean([rms[s] ** 2 for s in TRAIN_SEGS])))
            rv = np.degrees(np.sqrt(np.mean([rms[s] ** 2 for s in VALID_SEGS])))
            r = f"{rt:.2f} / {rv:.2f}"
        lines.append(f"| {joint} | " + " | ".join(cells) + f" | {st['dead']:.0f} / {st['t90']:.0f} | {st['vmax']:.2f} | {r} |")
        agg.append(mt)
    mean = lambda f: (np.mean([a[f"{f:g}Hz"][0] for a in agg]), np.mean([a[f"{f:g}Hz"][1] for a in agg]))
    cells = [f"**{mean(f)[0]:.2f} / {mean(f)[1]:.0f}**" for f in FREQS]
    sd = np.mean([a["step"]["dead"] for a in agg]); s9 = np.mean([a["step"]["t90"] for a in agg])
    sv = np.mean([a["step"]["vmax"] for a in agg])
    lines.append("| **mean** | " + " | ".join(cells) + f" | **{sd:.0f} / {s9:.0f}** | **{sv:.2f}** | |")
    return "\n".join(lines)


def per_segment_table(runs, sims_by_name):
    segs = list(OrderedDict.fromkeys(next(iter(runs.values()))["seg"]))
    lines = ["| model | " + " | ".join(segs) + " | train | valid (2 Hz) |", "|" + "---|" * (len(segs) + 3)]
    for name, sims in sims_by_name.items():
        cells = []
        for s in segs:
            v = [seg_errors(r, sims[j])[0][s] for j, r in runs.items()]
            cells.append(f"{np.degrees(np.sqrt(np.mean(np.square(v)))):.2f}")
        lines.append(f"| {name} | " + " | ".join(cells)
                     + f" | {np.degrees(loss(runs, sims, TRAIN_SEGS)):.2f} | {np.degrees(loss(runs, sims, VALID_SEGS)):.2f} |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- fit
# x -> params; bounds are physical ranges, not tuning knobs
SPACE = (
    # name, lo, hi, log
    ("kt", 0.5, 4.0, True),             # back-EMF / torque constant at the output [N.m/A]
    ("R", 2.0, 30.0, True),             # winding resistance [ohm]
    ("armature", 5e-4, 0.03, True),     # reflected rotor inertia [kg.m^2]
    ("friction_base", 0.0, 0.2, False),
    ("friction_viscous", 0.0, 0.2, False),
    ("load_friction_scale", 0.05, 4.0, True),
    ("kp", 6.0, 40.0, True),            # firmware P gain AS SEEN BY THE MODEL (error_gain fixed)
    ("delay_ms", 0.0, 90.0, False),     # command dead time
)
SLEW = (("duty_slew", 0.5, 40.0, True),)  # firmware PWM slew limit [duty/s] (variant B)
TAU = (("duty_tau", 0.003, 0.2, True),)  # PWM duty first-order lag [s] (variant D)
TSPEED = (("target_speed", 0.5, 12.0, True),)  # firmware setpoint rate limit [rad/s] (variant C, BAM STS3215 style)


def to_params(z, space=SPACE):
    p = {}
    for (n, lo, hi, lg), zi in zip(space, z):
        u = 1 / (1 + np.exp(-zi))  # unbounded z -> (lo, hi)
        p[n] = float(np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo))) if lg else lo + u * (hi - lo))
    return p


def to_z(p, space=SPACE):
    z = []
    for n, lo, hi, lg in space:
        v = p[n]
        u = (np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo)) if lg else (v - lo) / (hi - lo)
        u = np.clip(u, 1e-3, 1 - 1e-3)
        z.append(np.log(u / (1 - u)))
    return np.array(z)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("real", "baseline", "eval", "fit"))
    ap.add_argument("--params", help="json with the fitted parameters (eval)")
    ap.add_argument("--delay-ms", type=float, default=20.0, help="baseline dead time (training mean 20 ms)")
    ap.add_argument("--out", default=os.path.join(ROOT, "bench_params/st3215hs/m6_robot_fit_20261219.json"))
    ap.add_argument("--maxfev", type=int, default=400)
    ap.add_argument("--joints", nargs="+", default=None)
    ap.add_argument("--variant", choices=("A", "B"), default="A",
                    help="A: BAM params + dead time only (drop-in). B: + firmware PWM slew limit (needs an actuator change)")
    ap.add_argument("--init", help="json (replay dict) to start the fit from")
    args = ap.parse_args()

    runs = load_log()
    if args.joints:
        runs = OrderedDict((j, runs[j]) for j in args.joints)
    if args.mode == "real":
        print(table(runs, None, "real robot"))
        return
    rp = Replay()
    if args.mode == "baseline":
        t0 = time.time()
        sims = rp.evaluate(runs, {"delay_ms": args.delay_ms})
        print(f"(sim {time.time() - t0:.1f} s)")
        print(table(runs, None, "real robot"))
        print()
        print(table(runs, sims, f"current st3215hs.json, D = {args.delay_ms:g} ms"))
        print()
        print(per_segment_table(runs, {"current": sims}))
        return
    if args.mode == "eval":
        P = json.load(open(args.params))
        p = P["replay"] if "replay" in P else P
        sims = rp.evaluate(runs, p)
        print(table(runs, sims, f"fitted {os.path.basename(args.params)}"))
        return

    from scipy.optimize import minimize

    p0 = dict(kt=rp.base["kt"], R=rp.base["R"], armature=rp.base["armature"],
              friction_base=rp.base["friction_base"], friction_viscous=rp.base["friction_viscous"],
              load_friction_scale=1.0, kp=16.0, delay_ms=40.0)
    space = SPACE + (SLEW if args.variant == "B" else ())
    if args.variant == "B":
        p0.update(duty_slew=4.0, delay_ms=10.0)
    if args.init:
        P = json.load(open(args.init))
        p0.update(P.get("replay", P))
    hist = []

    def f(z):
        p = to_params(z, space)
        sims = rp.evaluate(runs, p)
        L = loss(runs, sims, TRAIN_SEGS)
        hist.append((L, p))
        if len(hist) % 10 == 1 or L <= min(h[0] for h in hist):
            print(f"[{len(hist):4d}] train {np.degrees(L):.3f} deg  " + " ".join(f"{k}={v:.4g}" for k, v in p.items()), flush=True)
        return L

    t0 = time.time()
    z0 = to_z(p0, space)
    simplex = np.vstack([z0] + [z0 + 0.8 * np.eye(len(z0))[i] for i in range(len(z0))])
    res = minimize(f, z0, method="Nelder-Mead",
                   options=dict(maxfev=args.maxfev, xatol=1e-3, fatol=1e-6, adaptive=True,
                                initial_simplex=simplex))
    best = min(hist, key=lambda h: h[0])[1]
    print(f"fit done in {(time.time() - t0) / 60:.1f} min, {len(hist)} evals")
    sims0 = rp.evaluate(runs, {"delay_ms": 20.0})
    sims1 = rp.evaluate(runs, best)
    bm = rp.models[0]
    rp.apply(best)
    bam_json = {k: float(v.value) for k, v in bm.get_parameters().items()}
    bam_json.update(model="m6", actuator="st3215hs_sim")
    out = dict(
        _doc="ST3215-HS BAM m6 fitted to deploy/calibrate_20261219_110540.csv (robot hung, 10 leg joints, "
             "shared params) by scripts/servo_replay_fit.py. 'bam' loads with bam.model.load_model "
             "(actuator st3215hs_sim, error_gain/max_pwm of mjlab_microduck.motors); 'firmware_kp' is the "
             "P gain the model needs with that error_gain (the robot runs register value 16); "
             "'delay_ms' is the command->motion dead time measured end to end.",
        bam=bam_json,
        firmware_kp=best["kp"], delay_ms=best["delay_ms"], vin=12.1, variant=args.variant,
        duty_slew_per_s=best.get("duty_slew"),
        replay=best,
        loss_deg=dict(train=float(np.degrees(loss(runs, sims1, TRAIN_SEGS))),
                      valid_2Hz=float(np.degrees(loss(runs, sims1, VALID_SEGS))),
                      baseline_train=float(np.degrees(loss(runs, sims0, TRAIN_SEGS))),
                      baseline_valid_2Hz=float(np.degrees(loss(runs, sims0, VALID_SEGS)))),
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print("wrote", args.out)
    print(per_segment_table(runs, {"current (D=20)": sims0, "fitted": sims1}))
    print()
    print(table(runs, sims1, "fitted"))


if __name__ == "__main__":
    main()

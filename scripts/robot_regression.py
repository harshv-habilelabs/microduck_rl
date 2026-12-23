"""The robot's own measurements, repeated in the CPU deployment sim.

Every test that was run on the robot on 2026-12-20 (deploy/charrun.py; numbers in
robot_facts_nobatt.json, docs/handoff_v5_model_20261220.md) is run here the same way on
the model training uses: backlash robot on a floor, the Feetech servo model, 50 Hz goals.
tests/test_robot_regression.py compares the two. THAT TEST IS THE GATE FOR ANY TRAINING
RUN: if it fails, the sim is no longer a copy of the robot.

    uv run python scripts/robot_regression.py            # print every number
    uv run python scripts/robot_regression.py --servo    # + the held-out servo replay

1. tip windows: neck at -15 / 0 / +15 deg, both ankles leaned together in 1 deg steps to
   3 deg, then 0.5 deg (0.5 s glide, 2 s hold); the value is the first ankle angle at
   which the robot tips (pitch rate over 0.6 rad/s for 3 ticks, or 20 deg of pitch).
2. still pose: IMU pitch and roll standing in the standing pose.
   G also: the neck-only forward tip (deploy/charrun.py necktip, 2026-12-22): from G the neck
   alone leans forward, 2 deg steps to 30 then 1 deg (0.5 s glide, 2 s hold).
   1 and 2 run in both measured poses (POSES): the friend's standing pose (2026-12-20)
   and pose G, the training pose (2026-12-21); G's rows are prefixed "G ".
3. trunk roll per degree of hip roll (both hip rolls together, 1 deg steps to 10, both ways).
4. servo: per-joint RMS error of the model against the held-out blocks of the servo
   characterisation run (tests/data/char_20261220_heldout.npz, cut from
   robot_logs/char_20261220_144029_full.csv by --make-fixture).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import infer_policy as ip  # noqa: E402

import mjlab_microduck.tasks  # noqa: E402,F401  (import order: constants <-> task registry)
from mjlab_microduck import motors  # noqa: E402
from mjlab_microduck.robot import microduck_constants as mc  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENE = os.path.join(ROOT, "src/mjlab_microduck/robot/microduck/scene_walk_backlash_nobatt.xml")
FACTS = os.path.join(ROOT, "src/mjlab_microduck/robot/robot_facts_nobatt.json")
FIXTURE = os.path.join(ROOT, "tests", "data", "char_20261220_heldout.npz")
PHYSICS_DT, TICK = 0.005, 4                 # 50 Hz goals
DELAY_STEPS = 5                             # 25 ms: servo dead time 12.8 + harness 12.5 (2026-12-20)
RATE_ABORT, RATE_TICKS = 0.6, 3             # deploy/charrun.py Char
NECKS = (-15.0, 0.0, 15.0)
#: The poses measured on the robot: joint pose, spawn trunk pitch (flat left sole) and height.
#: friend = the standing pose of 2026-12-20; G = the training pose, measured 2026-12-21
#: (robot_logs/char_20261221_071355, harness char crouchG).
POSES = {
    "friend": (mc.STAND_POSE_RAD, mc.NOBATT_HOME_BASE_PITCH, mc.NOBATT_HOME_TRUNK_Z),
    "G": (mc.POSE_G_RAD, mc.NOBATT_G_BASE_PITCH, mc.NOBATT_G_TRUNK_Z),
}


class Tipped(Exception):
    pass


class StandSim:
    """The robot standing in the standing pose in the deployment sim; `tick(q)` = one 50 Hz goal."""

    def __init__(self, scene: str = SCENE, pose: str = "friend"):
        with contextlib.redirect_stdout(io.StringIO()):
            self.m, self.d, self.bam, self.names = ip.load_mujoco_with_feetech(
                scene, PHYSICS_DT, vin=motors.ST3215_VIN, vin_drop_gain=None)
        m = self.m
        self.qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in self.names])
        q, self.spawn_pitch, self.spawn_z = POSES[pose]
        self.pose = np.array([q[n] for n in self.names])
        # The servo's encoder is on the output shaft: it reads servo + backlash joint, as
        # training's BacklashEncoderBamActuator does (and scripts/servo_replay_fit.Replay).
        d = self.d
        for ctrl, idx in self.bam.parts:
            qi = np.asarray(ctrl.qpos_indexes)
            bl = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"passive_{self.names[i]}_backlash") for i in idx]
            mk = np.array([b >= 0 for b in bl], float)
            qa = np.array([m.jnt_qposadr[b] if b >= 0 else 0 for b in bl])

            def update(orig=ctrl.update, qi=qi, qa=qa, mk=mk):
                saved = d.qpos[qi].copy()
                d.qpos[qi] = saved + d.qpos[qa] * mk
                try:
                    orig()
                finally:
                    d.qpos[qi] = saved
            ctrl.update = update
        self.imu = m.site("imu").id
        self.gyro = m.sensor("imu_ang_vel")
        self.soles = [m.geom(f"{s}_foot_collision").id for s in ("left", "right")]
        self.watch = None
        self.reset()

    def j(self, name):
        return self.names.index(name)

    def lowest_sole_z(self):
        m, d, z = self.m, self.d, []
        for g in self.soles:
            mid = m.geom_dataid[g]
            V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            z.append(((d.geom_xmat[g].reshape(3, 3) @ V.T).T + d.geom_xpos[g])[:, 2].min())
        return min(z)

    def reset(self):
        """Spawn as training does: the standing pose, trunk pitched NOBATT_HOME_BASE_PITCH, soles on the floor."""
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        th = self.spawn_pitch
        d.qpos[:3] = [0, 0, self.spawn_z]
        d.qpos[3:7] = [math.cos(th / 2), 0, math.sin(th / 2), 0]
        d.qpos[self.qadr] = self.pose
        mujoco.mj_forward(m, d)
        self.spawn_gap_mm = 1000 * self.lowest_sole_z()
        self.bam.reset(d.qpos)
        self.bam.q_target[:] = self.pose
        for c, _ in self.bam.parts:
            if hasattr(c, "last_ts"):
                c.last_ts = 0.0
        self.delay = ip.BamCommandDelay(DELAY_STEPS, DELAY_STEPS, seed=0)
        self.delay.reset(self.pose)
        self.q_cmd = self.pose.copy()
        self.watch, self._fast = None, 0

    def pitch_roll(self):
        """deploy/harness.py pitch_roll_deg on the IMU's gravity: pitch > 0 nose down, roll > 0 to the left."""
        g = self.d.site_xmat[self.imu].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
        return math.degrees(math.atan2(g[0], -g[2])), math.degrees(math.atan2(g[1], -g[2]))

    def tick(self, q):
        self.q_cmd = np.asarray(q, float).copy()
        self.delay.command[:] = self.q_cmd
        for _ in range(TICK):
            self.delay.apply(self.bam)
            self.bam.update()
            mujoco.mj_step(self.m, self.d)
        if self.watch is not None:
            axis, ref, lim = self.watch
            w = self.d.sensordata[self.gyro.adr[0]:self.gyro.adr[0] + 3][0 if axis == "roll" else 1]
            self._fast = self._fast + 1 if abs(w) > RATE_ABORT else 0
            p, r = self.pitch_roll()
            if self._fast >= RATE_TICKS or abs((r if axis == "roll" else p) - ref) > lim:
                raise Tipped(axis)

    def hold(self, secs):
        for _ in range(max(1, round(secs * 50))):
            self.tick(self.q_cmd)

    def glide(self, goal, secs):
        q0, goal, n = self.q_cmd.copy(), np.asarray(goal, float), max(1, round(secs * 50))
        for k in range(1, n + 1):
            self.tick(q0 + (goal - q0) * k / n)

    def mean_pitch_roll(self, secs=1.0):
        out = []
        for _ in range(round(secs * 50)):
            self.tick(self.q_cmd)
            out.append(self.pitch_roll())
        return np.mean(out, 0)


def still_pose(sim: StandSim | None = None) -> dict:
    sim = sim or StandSim()
    sim.reset()
    gap = sim.spawn_gap_mm
    p0, r0 = sim.pitch_roll()
    sim.hold(3.0)
    p, r = sim.mean_pitch_roll(2.0)
    return dict(pitch_deg=float(p), roll_deg=float(r), spawn_pitch_deg=p0, spawn_roll_deg=r0, spawn_sole_gap_mm=gap,
                trunk_z_m=float(sim.d.qpos[2]))


def tip_windows(sim: StandSim | None = None, necks=NECKS) -> dict:
    """{'neck_-15': {'back': deg, 'forward': deg}, ...}: the first ankle angle that tips (None = none to 20)."""
    sim = sim or StandSim()
    iL, iR, iN = sim.j("left_ankle"), sim.j("right_ankle"), sim.j("neck_pitch")
    out = {}
    for off in necks:
        res = {}
        for name, sgn in (("back", 1.0), ("forward", -1.0)):
            sim.reset()
            sim.hold(3.0)
            base = sim.pose.copy()
            base[iN] += math.radians(off)
            a, tip = 0.0, None
            try:
                sim.glide(base, 2.0)
                sim.hold(1.0)
                sim.watch = ("pitch", sim.mean_pitch_roll(1.0)[0], 20.0)
                while a < 20.0 - 1e-9:
                    a += 1.0 if a < 3.0 - 1e-9 else 0.5
                    q = base.copy()
                    q[iL] += sgn * math.radians(a)
                    q[iR] -= sgn * math.radians(a)
                    sim.glide(q, 0.5)
                    sim.hold(2.0)
            except Tipped:
                tip = sgn * a
            res[name] = tip
        out[f"neck_{off:+.0f}".replace("+0", "0").replace("-0", "0")] = res
    return out


def neck_tip(sim: StandSim | None = None, cap=80.0):
    """deploy/charrun.py necktip from the pose: neck offset (deg, < 0 = forward) at which the robot tips;
    None = no tip by the cap. Runaway = pitch rate > 0.6 rad/s for 3 ticks or pitch > |lean| + 10 deg."""
    sim = sim or StandSim(pose="G")
    iN = sim.j("neck_pitch")
    sim.reset()
    sim.hold(3.0)
    sim.mean_pitch_roll(5.0)
    base = sim.pose.copy()
    ref = sim.mean_pitch_roll(1.0)[0]
    room = min(cap, math.degrees(base[iN] - sim.m.jnt_range[sim.m.joint("neck_pitch").id][0]))
    lean = 0.0
    try:
        while lean < room - 1e-9:
            lean = min(room, lean + (2.0 if lean < 30.0 - 1e-9 else 1.0))
            sim.watch = ("pitch", ref, lean + 10.0)
            q = base.copy()
            q[iN] -= math.radians(lean)
            sim.glide(q, 0.5)
            sim.hold(2.0)
    except Tipped:
        return -lean
    finally:
        sim.watch = None
    return None


def roll_per_hip_roll(sim: StandSim | None = None, max_deg=10) -> dict:
    """Slope of IMU roll against the hip-roll command (both hip rolls together), deg per deg."""
    sim = sim or StandSim()
    iL, iR = sim.j("left_hip_roll"), sim.j("right_hip_roll")
    pts = []
    for sgn in (1.0, -1.0):
        sim.reset()
        sim.hold(3.0)
        ref = sim.mean_pitch_roll(1.0)[1]
        pts.append((0.0, ref))
        sim.watch = ("roll", ref, 8.0)
        try:
            for a in range(1, max_deg + 1):
                q = sim.pose.copy()
                q[iL] += sgn * math.radians(a)
                q[iR] += sgn * math.radians(a)
                sim.glide(q, 0.5)
                sim.hold(1.0)
                pts.append((sgn * a, sim.mean_pitch_roll(0.5)[1]))
        except Tipped:
            pass
    x, y = np.array(pts).T
    slope, icpt = np.polyfit(x, y, 1)
    return dict(slope=float(abs(slope)), signed_slope=float(slope), reached_deg=[float(x.min()), float(x.max())],
                max_dev_from_line_deg=float(np.abs(y - (slope * x + icpt)).max()))


# ---------------------------------------------------------------------------- servo
def servo_heldout(fixture: str = FIXTURE) -> dict:
    """{joint: RMS deg} of the SHIPPED servo model on the held-out blocks, and 'all'."""
    import servo_char_fit as scf

    L = scf.load_fixture(fixture)
    bl = [b for b in scf.blocks(L) if b["role"] == "valid"]
    rp = scf.CharReplay(scene=SCENE)
    p = dict(kp_scale=1.0, delay_ms=L["delay_ms"], vin=motors.ST3215_VIN, max_current=motors.ST3215_CURRENT_LIMIT_A,
             duty_slew=motors.ST3215_DUTY_SLEW)       # kp_scale is inside the shipped error gain
    sims = scf.simulate(rp, L, bl, p)
    per = {}
    for b, s in zip(bl, sims):
        per.setdefault(b["joint"], []).append(scf.block_err(L, b, s)[0])
    out = {j: float(np.sqrt(np.mean(np.square(v)))) for j, v in per.items()}
    out["all"] = float(np.sqrt(np.mean(np.square(list(out.values())))))
    return out


# ---------------------------------------------------------------------------- compare
TIP_TOL_DEG = 1.5
STILL_TOL_DEG = 1.5
ROLL_TOL_DEG_AT_10 = 1.5        # roll per hip roll: the roll at 10 deg of hip roll within this
SERVO_RMS_MAX_DEG = 2.0
#: Points where the integrated model is KNOWN to miss the robot, with the sim value on the
#: day it was recorded. They show as a warning, not a pass; they fail again if the sim
#: moves further than KNOWN_GAP_SLACK from the recorded value, and the test flips (strict
#: xfail) the day one is fixed, so the entry has to be removed. Nothing here is a robot
#: candidate's excuse: a gap is a reason the model is still provisional.
_MASS_WHY = ("back side only since the servo refit (forward tips and the neck tip match): the robot tips 3-3.7 deg "
             "earlier backward, the model CoM sits 7-9 mm inside the CAD heel (robot session, 2026-12-22); with the CAD sole. "
             "Also: the masses are provisional (bottom-up parts, one fastener line, head 210 g, trunk CoM shift 14 mm: a "
             "mass-derived number put in as a distance). The user, 2026-12-22: CAD dimensions are known, masses are not; "
             "segment masses come from the robot sweep set (joint sweeps in the air, slow ankle lean), then the model is "
             "rebuilt from them at the CAD centroids with no shift. Measured meanwhile: CoM height 0.80 x the model's, "
             "head moment ~17 g.m (model 21.8); not applied")
KNOWN_GAPS = {   # sim values of the 2026-12-22 model (CAD sole, hip yaw sign-corrected, servo at the measured duty->torque scale), gain 1.0
    "servo held-out RMS neck_pitch": dict(sim=3.52, date="2026-12-23", why=(
        "the servo set at the measured duty->torque scale (bench_params/st3215hs/m6_robot_set_20261222_torque_scale.json, "
        "no optimiser): the neck in the air carries the head's 17-22 g.m, the old model 1.82 deg; the legs stay 0.4-1.3. "
        "2.59 at gain 0.842; 3.52 at gain 1.0 (A/B branch model-rev-kp1, the user's call 2026-12-23)")),
    "G neck tip forward": dict(sim=-50.0, date="2026-12-23", why=(
        "gain 1.0 (A/B branch model-rev-kp1, the user's call 2026-12-23): the stiffer servo tips 3 deg later than the "
        "robot (-47); at gain 0.842 the sim matched (-47)")),
    "tip window width neck_-15": dict(sim=16.5, date="2026-12-22", why=_MASS_WHY),
    "tip window width neck_0": dict(sim=16.5, date="2026-12-22", why=_MASS_WHY),
    "tip window width neck_+15": dict(sim=16.5, date="2026-12-22", why=_MASS_WHY),
    "G tip neck_-15 back": dict(sim=12.0, date="2026-12-22", why=_MASS_WHY),
    "G tip neck_0 back": dict(sim=9.5, date="2026-12-22", why=_MASS_WHY),
    "G tip neck_+15 back": dict(sim=7.0, date="2026-12-22", why=_MASS_WHY),
    "G tip window width neck_-15": dict(sim=17.5, date="2026-12-22", why=_MASS_WHY),
    "G tip window width neck_0": dict(sim=18.0, date="2026-12-22", why=_MASS_WHY),
    "G tip window width neck_+15": dict(sim=18.5, date="2026-12-22", why=_MASS_WHY),
}
KNOWN_GAP_SLACK = 0.5


def compare(servo: bool = True) -> list[dict]:
    """[{name, sim, robot, tol, ok, known_gap}] for every regression number."""
    facts = json.load(open(FACTS))
    sim = StandSim()
    rows = []

    def add(name, simv, robot, tol, ok=None):
        ok = bool(abs(simv - robot) <= tol) if ok is None else ok
        gap = KNOWN_GAPS.get(name)
        rows.append(dict(name=name, sim=None if simv is None else round(float(simv), 2), robot=robot, tol=tol, ok=ok,
                         known_gap=bool(gap and not ok and simv is not None
                                        and abs(simv - gap["sim"]) <= KNOWN_GAP_SLACK)))

    for pose, pre, tips_key, still_key in (("friend", "", "tip_windows_deg", "still_pose_deg"),
                                           ("G", "G ", "tip_windows_deg_G", "still_pose_deg_G")):
        psim = sim if pose == "friend" else StandSim(pose=pose)
        tw = tip_windows(psim)
        for k, r in facts[tips_key]["value"].items():
            for dirn in ("back", "forward"):
                v = tw[k][dirn]
                add(f"{pre}tip {k} {dirn}", v, r[dirn], TIP_TOL_DEG, ok=False if v is None else None)
        for k, r in facts[tips_key]["value"].items():    # the width, so an even split of a too-wide window still shows
            b, f = tw[k]["back"], tw[k]["forward"]
            add(f"{pre}tip window width {k}", None if None in (b, f) else b - f, r["back"] - r["forward"], TIP_TOL_DEG,
                ok=False if None in (b, f) else None)
        st, real = still_pose(psim), facts[still_key]["value"]
        add(f"{pre}still pitch", st["pitch_deg"], real["pitch"], STILL_TOL_DEG)
        add(f"{pre}still roll", st["roll_deg"], real["roll"], STILL_TOL_DEG)
        if pose == "G":
            nt = neck_tip(psim)
            add("G neck tip forward", nt, facts["neck_tip_forward_deg_G"]["value"], TIP_TOL_DEG, ok=False if nt is None else None)
    add("roll per hip roll", roll_per_hip_roll(sim)["slope"], facts["trunk_roll_per_hip_roll"]["value"],
        ROLL_TOL_DEG_AT_10 / 10.0)
    if servo:
        for j, v in servo_heldout().items():
            add(f"servo held-out RMS {j}", v, 0.0, SERVO_RMS_MAX_DEG, ok=bool(v < SERVO_RMS_MAX_DEG))
    return rows


_HASHED = ("src/mjlab_microduck/robot/microduck/robot_walk_backlash_nobatt.xml",
           "src/mjlab_microduck/robot/microduck/scene_walk_backlash_nobatt.xml",
           "src/mjlab_microduck/robot/microduck/assets/cad/cad_foot_left_sole_measured.stl",
           "src/mjlab_microduck/robot/microduck/assets/cad/cad_foot_right_sole_measured.stl",
           "src/mjlab_microduck/motors/__init__.py", "src/mjlab_microduck/motors/st3215hs.json",
           "src/mjlab_microduck/motors/scs0009.json", "src/mjlab_microduck/robot/microduck_constants.py",
           "src/mjlab_microduck/robot/robot_facts_nobatt.json", "tests/data/char_20261220_heldout.npz",
           "scripts/robot_regression.py", "scripts/servo_char_fit.py", "scripts/servo_replay_fit.py",
           "scripts/infer_policy.py")
CACHE = os.path.join(ROOT, ".robot_regression_cache.json")


def model_hash() -> str:
    import hashlib

    h = hashlib.sha256()
    for f in _HASHED:
        h.update(f.encode())
        h.update(open(os.path.join(ROOT, f), "rb").read())
    return h.hexdigest()


def cached_compare() -> list[dict]:
    """compare(), re-run only when the model, the servo model, the facts or this code changed (~2 min)."""
    key = model_hash()
    try:
        c = json.load(open(CACHE))
        if c["key"] == key:
            return c["rows"]
    except (OSError, ValueError, KeyError):
        pass
    rows = compare()
    with open(CACHE, "w") as fh:
        json.dump(dict(key=key, rows=rows), fh, indent=1)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--servo", action="store_true", help="also replay the held-out servo blocks (about a minute)")
    ap.add_argument("--make-fixture", metavar="CHAR_FULL_CSV", help="cut tests/data/char_20261220_heldout.npz from the robot log")
    a = ap.parse_args()
    if a.make_fixture:
        import servo_char_fit as scf
        print(scf.make_fixture(a.make_fixture, FIXTURE))
        return
    for r in compare(servo=a.servo):
        tag = "ok  " if r["ok"] else ("GAP " if r["known_gap"] else "FAIL")
        print(f"{tag} {r['name']:34s} sim {r['sim']!s:>7}  robot {r['robot']!s:>6}  tol {r['tol']}")


if __name__ == "__main__":
    main()

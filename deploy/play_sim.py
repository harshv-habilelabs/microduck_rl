"""Mac only (never copied to the robot): deploy/play.py against the MuJoCo robot, through harness.main -- the same
code path as the robot run (map, logging, guards), with sim_robot_io.SimRobotIO as the bus.

    <model repo>/.venv/bin/python deploy/play_sim.py --repo <model repo> [--parts ...] [--hz 100]
        [--push "sway:3.0:fwd:1.0:0.2"] [--video out.mp4] [--out result.json] [--log-dir dir]

Replay a walk of the robot's menu, for example walk 3 (key 3; j, k, l = the same walk with 0, 5, 10 mm steps):

    git worktree add ../md_rev_wt origin/model-rev-kp1        # once: the robot model this file needs is on that branch
    .venv/bin/python deploy/play_sim.py --walk 3              # numbers only, about 20 s
    .venv/bin/mjpython deploy/play_sim.py --walk 3 --view     # with the MuJoCo window, in real time (Linux: python instead of mjpython)

The simulated walk is NOT the robot's walk: the lifted foot rises about 1 mm (8 asked) and it covers much less ground.

--repo: the checkout whose model is simulated (default: the sibling worktree md_rev_wt, pose G robot "nobatt_g").
--push LABEL:T:DIR:NEWTON:SECONDS (repeatable): a push on the trunk, T seconds after the first tick whose label
contains LABEL; DIR fwd / back / left / right. The robot starts SITTING (glided there from G with the trunk free).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DIRS = dict(fwd=(1, 0), back=(-1, 0), left=(0, 1), right=(0, -1))


def make(repo):
    import mujoco  # noqa: F401
    import sim_robot_io as S
    for p in (os.path.join(repo, "src"), os.path.join(repo, "scripts")):
        sys.path.insert(0, p)
    import phase_walk_rehearsal as pwr
    assert pwr.__file__.startswith(os.path.realpath(repo)) or pwr.__file__.startswith(repo), pwr.__file__
    S.CONSTANTS = os.path.join(HERE, "policy_constants_onerobot53_G.json")
    S.ROBOT = "nobatt_g"
    sim = pwr.Rehearsal(None, phase_obs=True, robot="nobatt_g")
    S.HOME_Z = sim.home_z
    c = json.load(open(S.CONSTANTS))
    assert list(sim.names) == c["joint_names"]
    io = S.SimRobotIO(sim)
    return S, sim, io, c


def spawn_sitting(S, sim, io, c, seed=0):
    """Spawn standing in G at the model's flat-sole pitch, settle, glide to the sit crouch (2 s), settle."""
    import mujoco

    import harness
    G = np.array(c["home_rad"], float)
    io.reset(seed, q0=G)
    f, p = sim.free, sim.home_pitch
    io.d.qpos[f + 3:f + 7] = [math.cos(p / 2), 0, math.sin(p / 2), 0]
    mujoco.mj_forward(io.m, io.d)
    sit = harness.sit_pose(list(sim.names), G)
    io.target = G.copy()
    for k in range(250):
        u = min(1.0, max(0.0, (k - 50) / 100.0))
        io.target = G + (sit - G) * harness.minjerk(u)
        io.delay.command = io.target.copy()
        io.sleep(0.02)
    assert not io.fallen(), "the sim robot fell while sitting down before the routine"


class Watch:
    """Per write tick: pushes, fall check, foot clearances, travel, optional video frames."""

    def __init__(self, sim, io, pushes, video=None, fps=25, view=False):
        self.sim, self.io, self.pushes = sim, io, [dict(p, t0=None, done=False) for p in pushes]
        self.rows, self.fell = [], None
        self.video, self.frames, self.fps, self._next = video, [], fps, 0.0
        self.r, self.window = None, None
        if view:
            import mujoco.viewer
            self.window = mujoco.viewer.launch_passive(io.m, io.d, show_left_ui=False, show_right_ui=False)
            self.window.cam.distance, self.window.cam.azimuth, self.window.cam.elevation = 0.75, 135, -12
            self.t0 = time.monotonic() - io.now()
        if video:
            import mujoco
            self.r = mujoco.Renderer(io.m, height=480, width=640)
            self.cam = mujoco.MjvCamera()
            self.cam.distance, self.cam.azimuth, self.cam.elevation = 0.75, 135, -12

    def __call__(self, pl):
        sim, io, d = self.sim, self.io, self.io.d
        lab, now = pl.h.label, io.now()
        f = np.zeros(3)
        for p in self.pushes:
            if p["t0"] is None and p["label"] in lab:
                p["t0"] = now
            if p["t0"] is not None and p["t0"] + p["t"] <= now < p["t0"] + p["t"] + p["secs"]:
                R = io.trunk_R()
                yaw = math.atan2(R[1, 0], R[0, 0])
                dx, dy = DIRS[p["dir"]]
                f += p["n"] * np.array([math.cos(yaw) * dx - math.sin(yaw) * dy, math.sin(yaw) * dx + math.cos(yaw) * dy, 0])
                p["done"] = True
        d.xfrc_applied[sim.trunk, :3] = f
        R = io.trunk_R()
        clear = [float((d.geom_xpos[g, 2] + sim.verts[i] @ d.geom_xmat[g].reshape(3, 3)[2]).min())
                 for i, g in enumerate(sim.feet)]
        fx = [float(d.geom_xpos[g, 0]) for g in sim.feet]
        self.rows.append((now, lab, float(d.xpos[sim.trunk, 0]), float(d.xpos[sim.trunk, 1]), float(d.xpos[sim.trunk, 2]),
                          math.degrees(math.atan2(-R[2, 0], R[2, 2])), -math.degrees(math.atan2(R[2, 1], R[2, 2])),
                          clear[0], clear[1], fx[0], fx[1], float(np.linalg.norm(f)),
                          math.degrees(math.atan2(R[1, 0], R[0, 0])), *self._loads(),
                          float(d.subtree_com[sim.trunk, 1] - 0.5 * (d.geom_xpos[sim.feet[0], 1] + d.geom_xpos[sim.feet[1], 1]))))
        if self.window is not None and self.window.is_running():
            self.window.cam.lookat[:] = [d.xpos[sim.trunk, 0], d.xpos[sim.trunk, 1], 0.10]
            self.window.sync()
            time.sleep(max(0.0, self.t0 + now - time.monotonic()))
        if self.fell is None and io.fallen():
            self.fell = (now, lab)
        if self.r is not None and now >= self._next:
            self._next += 1.0 / self.fps
            self.cam.lookat[:] = [d.xpos[sim.trunk, 0], d.xpos[sim.trunk, 1], 0.10]
            self.r.update_scene(d, self.cam)
            self.frames.append(self.r.render().copy())

    def _loads(self):
        import mujoco
        m, d = self.io.m, self.io.d
        out, f6 = [0.0, 0.0], np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            for k, g in enumerate(self.sim.feet):
                if g in (c.geom1, c.geom2):
                    mujoco.mj_contactForce(m, d, i, f6)
                    out[k] += float(f6[0])
        return out

    def summary(self):
        A = np.array([r[2:] for r in self.rows], float)
        labs = [r[1] for r in self.rows]
        out = dict(fell=self.fell, parts={})
        for name in ("play wake", "play rise sit -> G", "play G -> sit", "play sway", "play lift", "play steps",
                     "play guard back to G", *sorted({x for x in labs if x.startswith("play stomp") and "push" in x})):
            m = np.array([l == name for l in labs])
            if not m.any():
                continue
            a = A[m]
            out["parts"][name] = dict(
                seconds=round(float(m.sum()) * (self.rows[1][0] - self.rows[0][0]), 2),
                pitch_deg=[round(float(a[:, 3].min()), 2), round(float(a[:, 3].max()), 2)],
                roll_deg=[round(float(a[:, 4].min()), 2), round(float(a[:, 4].max()), 2)],
                left_foot_max_lift_mm=round(1000 * float(a[:, 5].max() - np.percentile(a[:, 5], 5)), 1),
                right_foot_max_lift_mm=round(1000 * float(a[:, 6].max() - np.percentile(a[:, 6], 5)), 1),
                travel_fwd_mm=round(1000 * float(a[-1, 0] - a[0, 0]), 1),
                travel_side_mm=round(1000 * float(a[-1, 1] - a[0, 1]), 1),
                yaw_change_deg=round(float(a[-1, 10] - a[0, 10]), 1),
                min_load_share=[round(float(np.percentile(a[:, 11] / np.maximum(a[:, 11] + a[:, 12], 1e-6), 2)), 2),
                                round(float(np.percentile(a[:, 12] / np.maximum(a[:, 11] + a[:, 12], 1e-6), 2)), 2)],
                airborne_pct=[round(100 * float(np.mean(a[:, 5] > 0.001)), 1), round(100 * float(np.mean(a[:, 6] > 0.001)), 1)],
                com_side_mm=[round(1000 * float(a[:, 13].min()), 1), round(1000 * float(a[:, 13].max()), 1)])
        return out


def run(repo, parts, hz=100.0, pushes=(), video=None, log_dir=None, extra_opts="", verbose=False, ankle_err=0.0, seed=0, view=False):
    S, sim, io, c = make(repo)
    spawn_sitting(S, sim, io, c, seed)
    if ankle_err:   # both ankle zeros wrong by this many deg: + makes it stand leaning forward, - back
        for n, sg in (("left_ankle", 1.0), ("right_ankle", -1.0)):
            io.inject_zero_error(list(sim.names).index(n), sg * ankle_err)
    import harness
    import play
    w = Watch(sim, io, pushes, video, view=view)
    play.ON_TICK = w
    log_dir = log_dir or tempfile.mkdtemp(prefix="play_sim_")
    os.makedirs(log_dir, exist_ok=True)
    mp = os.path.join(log_dir, "sim_map.json")
    json.dump(S.sim_robot_map(), open(mp, "w"))
    said = []
    say0 = harness.ConsoleUI.say
    harness.ConsoleUI.say = lambda self, msg="": (said.append(str(msg)), print(msg) if verbose else None)[0]
    try:
        rc = harness.main(["play", "--yes", "--map", mp, "--constants", S.CONSTANTS, "--log-dir", log_dir,
                           "--purpose", "SIM play_sim.py", "--play-opts",
                           f"hz={hz:g},parts={'+'.join(parts)}" + ("," + extra_opts if extra_opts else "")], io=io)
    finally:
        harness.ConsoleUI.say = say0
        play.ON_TICK = None
        if w.window is not None:
            w.window.close()
    if os.environ.get("PLAY_TRACE"):      # raw per-write rows for analysis: t, label, x, y, z, pitch, roll, clear L/R, ...
        np.savez(os.path.join(log_dir, "trace.npz"), lab=np.array([r[1] for r in w.rows]), t=np.array([r[0] for r in w.rows]),
                 a=np.array([r[2:] for r in w.rows], float))
    out = w.summary()
    if out["fell"] is None and rc != 0:   # the harness stops at 35 deg, before the 60 deg fall check here
        out["fell"] = [s.strip() for s in said if "STOP" in s] or [f"rc {rc}"]
    out.update(rc=rc, guard=[s.strip() for s in said if "GUARD" in s], result=[s for s in said if s.startswith("RESULT")],
               pushes=[{k: p[k] for k in ("label", "t", "dir", "n", "secs", "done")} for p in w.pushes],
               log_dir=log_dir, fallen_at_end=bool(io.fallen()))
    if video and w.frames:
        import imageio
        os.makedirs(os.path.dirname(os.path.abspath(video)), exist_ok=True)
        imageio.mimsave(video, w.frames, fps=w.fps)
        out["video"] = video
    return out, w


def walk_options(key):
    """The settings of one walk of the robot's menu, and the same start: already standing in the walk's stance."""
    import duck_session
    import harness
    import play
    walks = {w["key"]: w for w in duck_session.WALKS}
    if key not in walks:
        sys.exit("no walk with key %r; there are: %s" % (key, ", ".join(f"{k} = {w['name']}" for k, w in walks.items())))
    global spawn_sitting
    spawn = spawn_sitting

    def standing(S, sim, io, c, seed=0):
        sit = harness.sit_pose
        harness.sit_pose = lambda names, home: play.LowGait(play.Gait(c, np.array(home, float), list(names)), duck_session.CROUCH).home
        try:
            spawn(S, sim, io, c, seed)
        finally:
            harness.sit_pose = sit
    spawn_sitting = standing
    return "imu_fast=0,simple=1," + walks[key]["opts"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.dirname(HERE)), "md_rev_wt"))
    ap.add_argument("--walk", metavar="KEY", help="a walk of the robot's menu (duck_session.py WALKS), e.g. 3")
    ap.add_argument("--view", action="store_true", help="show it in the MuJoCo window, in real time")
    ap.add_argument("--parts", default=None)
    ap.add_argument("--hz", type=float, default=None, help="default 100; 50 with --walk, as on the robot")
    ap.add_argument("--push", action="append", default=[])
    ap.add_argument("--opts", default="", help="extra play options, e.g. balance=0")
    ap.add_argument("--ankle-err", type=float, default=0.0, help="ankle zero error, deg (+ = leans forward, - = back)")
    ap.add_argument("--seed", type=int, default=0, help="sensor noise and command delay seed")
    ap.add_argument("--video")
    ap.add_argument("--out")
    ap.add_argument("--log-dir")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    import play
    if not os.path.exists(os.path.join(a.repo, "scripts", "phase_walk_rehearsal.py")):
        sys.exit(f"The robot model is missing: no checkout at {a.repo}\nRun once, in the repository: git worktree add ../md_rev_wt origin/model-rev-kp1")
    if a.walk:
        a.parts, a.hz, a.opts = a.parts or "rise,stomp,sit", a.hz or 50.0, walk_options(a.walk) + ("," + a.opts if a.opts else "")
    a.hz = a.hz or 100.0
    parts = (a.parts or play.DEFAULT_PARTS).split(",")
    pushes = []
    for s in a.push:
        lab, t, dr, n, secs = s.split(":")
        pushes.append(dict(label="play " + lab, t=float(t), dir=dr, n=float(n), secs=float(secs)))
    out, _ = run(os.path.abspath(a.repo), parts, a.hz, pushes, a.video, a.log_dir, a.opts, a.v, a.ankle_err, a.seed, a.view)
    print(json.dumps(out, indent=1, default=str))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1, default=str)
    return 1 if out["fell"] or out["fallen_at_end"] else 0


if __name__ == "__main__":
    sys.exit(main())

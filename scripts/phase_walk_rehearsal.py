"""Headless CPU deployment rehearsal (+ video) for the phase-walk task.

Same sim as `scripts/infer_policy.py` (Feetech BAM servo model + 20-50 ms command
delay, 200 Hz physics, 50 Hz control), without a viewer. Drives either

  - a phase-walk ONNX (53 inputs; the two phase inputs are appended by
    infer_policy's `phase_obs=True`, i.e. the `--phase-obs` rule), or
  - the baked reference table replayed open-loop (`--reference`),

and prints speed, falls, per-foot lift, swing time and step rate.

    uv run scripts/phase_walk_rehearsal.py --onnx policy.onnx --video sim_videos/policy.mp4
    uv run scripts/phase_walk_rehearsal.py --reference --video sim_videos/reference_gait.mp4
    uv run scripts/phase_walk_rehearsal.py --onnx walk51.onnx --no-phase-obs     # a 51-input policy
    uv run scripts/phase_walk_rehearsal.py --robot nobatt --reference             # the no-battery robot

HOME (and the trunk height at HOME) is the robot cfg's (microduck_constants HOME_FRAME /
NOBATT_HOME_FRAME), not infer_policy.DEFAULT_POSE: that one is still the old knee-0
HOME (2026-12-18), so a policy's action offsets and joint observations are re-based
on the cfg HOME here (sim.policy.default_pose).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import infer_policy as ip  # noqa: E402

from mjlab_microduck import motors  # noqa: E402
from mjlab_microduck.phase_walk import reference as ref  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENES = {
    "nobatt": os.path.join(ROOT, "src/mjlab_microduck/robot/microduck/scene_walk_nobatt.xml"),
}
# "nobatt_g": the same robot with POSE G as the default pose (the walk tasks' pose since
# 2026-12-21), spawned with its flat-sole trunk pitch (microduck_constants.NOBATT_G_*).
SCENES["nobatt_g"] = SCENES["nobatt"]
ROBOTS = tuple(SCENES)
FALL_COS = float(np.cos(np.radians(60)))


def robot_home(robot: str, names) -> tuple[np.ndarray, float]:
    """(HOME as 14 joint angles in `names` order, trunk z at HOME, spawn trunk pitch) of the robot cfg."""
    import re

    import mjlab_microduck.tasks  # noqa: F401  (import order: constants <-> task registry)
    from mjlab_microduck.robot import microduck_constants as mc

    frame, z, pitch = {"nobatt": (mc.NOBATT_HOME_FRAME, mc.NOBATT_HOME_TRUNK_Z, 0.0),
                       "nobatt_g": (mc.NOBATT_G_FRAME, mc.NOBATT_G_TRUNK_Z, mc.NOBATT_G_BASE_PITCH)}[robot]
    home = []
    for n in names:
        hits = [v for k, v in frame.joint_pos.items() if re.fullmatch(k, n)]
        assert len(hits) == 1, (n, hits)
        home.append(hits[0])
    return np.array(home, float), float(z), float(pitch)


class Rehearsal:
    """One robot in the deployment sim. `run(controller, ...)` steps it.

    controller(k, sim) -> 14 absolute joint targets for control tick k.
    """

    def __init__(self, onnx: str | None = None, phase_obs: bool = True, robot: str = "nobatt"):
        self.robot = robot
        with contextlib.redirect_stdout(io.StringIO()):
            self.model, self.data, self.bam, self.names = ip.load_mujoco_with_feetech(SCENES[robot], 0.005)
            self.home, self.home_z, self.home_pitch = robot_home(robot, self.names)
            self.policy = None
            if onnx:
                self.policy = ip.PolicyInference(
                    self.model, self.data, bam_ctrl=self.bam, walking_onnx_path=onnx,
                    use_projected_gravity=True, new_cmd_obs=False, phase_obs=phase_obs,
                )
                # 54 inputs = the pose-G walk with the head-look command (zero = look ahead).
                n_in = self.policy.walking_session.get_inputs()[0].shape[-1]
                self.policy.head_look_obs = n_in == 51 + 3 + (2 if phase_obs else 0)
                self.policy.default_pose = self.home.astype(np.float32)  # training HOME, see module doc
        m = self.model
        self.qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in self.names])
        self.free = m.jnt_qposadr[m.joint("trunk_base_freejoint").id]
        self.floor = m.geom("floor").id
        self.trunk = m.body("trunk_base").id
        self.feet = [m.geom(f"{s}_foot_collision").id for s in ("left", "right")]
        self.verts = [self._verts(g) for g in self.feet]

    def _verts(self, g):
        m = self.model
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            s = m.mesh_vertadr[mid]
            return m.mesh_vert[s:s + m.mesh_vertnum[mid]].copy()
        h = m.geom_size[g]
        return np.array([[x, y, z] for x in (-h[0], h[0]) for y in (-h[1], h[1]) for z in (-h[2], h[2])])

    def run(self, controller, T=10.0, seed=0, video=False, settle_s=2.0, cmd=(0.0, 0.0, 0.0), label=None):
        m, d, bam = self.model, self.data, self.bam
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(m, d)
        HOME = self.home
        d.qpos[self.free:self.free + 3] = [0, 0, self.home_z]
        d.qpos[self.free + 3:self.free + 7] = [np.cos(self.home_pitch / 2), 0, np.sin(self.home_pitch / 2), 0]
        d.qpos[self.qadr] = HOME + (rng.uniform(-0.05, 0.05, 14) if seed else 0)
        bam.reset(d.qpos)
        bam.q_target[:] = HOME
        for c, _ in bam.parts:
            if hasattr(c, "last_ts"):
                c.last_ts = 0.0
        delay = ip.BamCommandDelay(motors.DELAY_MIN_LAG, motors.DELAY_MAX_LAG, seed=seed)
        delay.reset(HOME)
        if self.policy is not None:
            p = self.policy
            p.bam_delay = delay
            p.last_action = np.zeros(14, np.float32)
            p.phase_tick = 0
            with contextlib.redirect_stdout(io.StringIO()):
                p.set_vel_cmd(*cmd)
        mujoco.mj_forward(m, d)

        r = cam = None
        frames = []
        if video:
            m.vis.global_.offwidth, m.vis.global_.offheight = 640, 480
            r = mujoco.Renderer(m, height=480, width=640)
            cam = mujoco.MjvCamera()
            cam.distance, cam.azimuth, cam.elevation = 0.75, 130, -15
        N = int(T * 50)
        vel, clear, con, tilt, joints, tgts, load = [], [], [], [], [], [], []
        cf = np.zeros(6)
        fell = None
        for k in range(N):
            tgt = np.asarray(controller(k, self), float)
            delay.command = tgt.copy()
            for _ in range(4):
                delay.apply(bam)
                bam.update()
                mujoco.mj_step(m, d)
            R = d.xmat[self.trunk].reshape(3, 3)
            yaw = np.arctan2(R[1, 0], R[0, 0])
            c, s = np.cos(yaw), np.sin(yaw)
            v = d.qvel[0:3]
            vel.append([c * v[0] + s * v[1], -s * v[0] + c * v[1], (R @ d.qvel[3:6])[2]])
            tilt.append(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
            clear.append([float((d.geom_xpos[g, 2] + self.verts[i] @ d.geom_xmat[g].reshape(3, 3)[2]).min())
                          for i, g in enumerate(self.feet)])
            touch, fz = [False, False], [0.0, 0.0]
            for j in range(d.ncon):
                g1, g2 = d.contact.geom1[j], d.contact.geom2[j]
                if self.floor in (g1, g2):
                    g = g2 if g1 == self.floor else g1
                    if g in self.feet:
                        touch[self.feet.index(g)] = True
                        mujoco.mj_contactForce(m, d, j, cf)
                        fz[self.feet.index(g)] += float(cf[0])  # normal force, N
            con.append(touch)
            load.append(fz)
            joints.append(d.qpos[self.qadr].copy())
            tgts.append(tgt)
            if fell is None and (R[2, 2] < FALL_COS or d.xpos[self.trunk, 2] < 0.09):
                fell = (k + 1) / 50
            if r is not None and k % 2 == 0:
                cam.lookat[:] = d.xpos[self.trunk]
                r.update_scene(d, cam)
                frames.append(_caption(r.render(), label))
        if r is not None:
            r.close()
        n0 = int(settle_s * 50)
        vel, clear, con = np.array(vel), np.array(clear), np.array(con)
        sw = swings(con, clear, n0)
        real = [[(a, b) for a, b in L if a >= 0.06] for L in sw]
        durs = [a for L in real for a, _ in L]
        out = dict(
            v=np.round(vel[n0:].mean(0), 3).tolist(),
            fell=fell,
            tilt_deg=round(float(np.mean(tilt[n0:])), 1),
            lift_mm=[round(1000 * float(np.median([b for _, b in L])), 1) if L else 0.0 for L in real],
            lift_max_mm=[round(1000 * float(np.max([b for _, b in L])), 1) if L else 0.0 for L in real],
            swing_s=round(float(np.median(durs)), 3) if durs else 0.0,
            steps_per_s=round(len(durs) / (T - settle_s), 2),
            duty=np.round(con[n0:].mean(0), 2).tolist(),
            x_m=round(float(d.qpos[self.free]), 3),
        )
        return out, dict(frames=frames, joints=np.array(joints), targets=np.array(tgts), contact=con, clear=clear,
                         load=np.array(load), tilt=np.array(tilt), vel=vel)


def swings(con, clear, t0):
    """Per foot: (duration s, peak clearance m) of every airborne interval starting after t0."""
    out = []
    for i in range(2):
        L, start = [], None
        for k in range(max(t0, 1), len(con)):
            if not con[k, i]:
                if start is None and con[k - 1, i]:
                    start = k
            elif start is not None:
                L.append(((k - start) / 50, float(clear[start:k, i].max())))
                start = None
        out.append(L)
    return out


def _caption(img, label):
    if not label:
        return img.copy()
    from PIL import Image, ImageDraw

    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, im.width, 28], fill=(0, 0, 0))
    dr.text((10, 8), label, fill=(255, 255, 255))
    return np.array(im)


def reference_controller(table: ref.PhaseReference, cmd, phase0=0.0, ramp_s=0.0, neck=0.0):
    """Open-loop replay of the baked table: targets = HOME + action(cmd, phase(k))."""
    cmd = np.asarray(cmd, float)

    def f(k, sim):
        a = table.full_action(cmd, ref.phase_at(k, phase0)).astype(float)
        g = min(1.0, (k / 50) / ramp_s) if ramp_s > 0 else 1.0
        out = sim.home + g * a
        out[5] += neck
        return out

    return f


def policy_controller(sim: Rehearsal):
    def f(k, _):
        p = sim.policy
        return p.default_pose + p.infer() * p.action_scale

    return f


def save_video(path, frames, fps=25):
    import imageio

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    imageio.mimsave(path, frames, fps=fps)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", help="policy to rehearse")
    ap.add_argument("--reference", action="store_true", help="replay the baked reference table open-loop instead")
    ap.add_argument("--no-phase-obs", action="store_true", help="the ONNX takes the plain 51-D obs")
    ap.add_argument("--commands", default="0,0.1,0.2,0.25", help="forward speeds to test (m/s)")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--video", help="write an mp4 here (one 5 s clip per command)")
    ap.add_argument("--robot", choices=sorted(SCENES), default="nobatt_g", help="robot and default pose (nobatt_g = pose G, the walk tasks; nobatt = the friend pose)")
    args = ap.parse_args()
    assert bool(args.onnx) != bool(args.reference), "give --onnx PATH or --reference"

    sim = Rehearsal(args.onnx, phase_obs=not args.no_phase_obs, robot=args.robot)
    table = ref.load_reference(args.robot) if args.reference else None
    res, frames = {}, []
    for vx in [float(x) for x in args.commands.split(",")]:
        cmd = (vx, 0.0, 0.0)
        ctl = reference_controller(table, cmd) if table else policy_controller(sim)
        rows = [sim.run(ctl, T=args.seconds, seed=s, cmd=cmd)[0] for s in range(args.seeds)]
        res[f"{vx:.2f}"] = rows
        print(f"cmd vx {vx:4.2f}: speed {np.mean([r['v'][0] for r in rows]):6.3f} m/s  falls {sum(r['fell'] is not None for r in rows)}/{len(rows)}"
              f"  lift L/R {rows[0]['lift_mm']} mm  swing {rows[0]['swing_s']} s  steps/s {rows[0]['steps_per_s']}"
              f"  duty {rows[0]['duty']}  tilt {rows[0]['tilt_deg']} deg", flush=True)
        if args.video:
            ctl = reference_controller(table, cmd) if table else policy_controller(sim)
            frames += sim.run(ctl, T=5.0, seed=0, cmd=cmd, video=True, label=f"command: {vx:.2f} m/s forward")[1]["frames"]
    if args.video:
        save_video(args.video, frames)
        json.dump(res, open(os.path.splitext(args.video)[0] + ".json", "w"), indent=1, default=str)
        print("video", args.video)


if __name__ == "__main__":
    main()

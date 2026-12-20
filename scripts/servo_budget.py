#!/usr/bin/env python
"""Torque, thermal and current budget for the Waveshare/Feetech build.

The torque check in docs/servo_retarget.md is a STATIC one: can the servo hold
the pose. That is not what breaks a small biped in the field. What breaks it is
duty cycle -- a joint that sits at 2x its continuous rating walks fine for
thirty seconds and then thermal-protects, and the robot drops.

Stall torque is a transient rating. The number that governs a ten-minute walk
is RMS torque against the CONTINUOUS rating, and the number that governs the
battery and wiring is RMS current against what the pack can deliver.

Both modes read ``data.actuator_force`` from a forward simulation, so contact
forces are included and there is no inverse-dynamics ambiguity about what the
ground is holding up.

    # static holding duty across the crouch envelope -- needs no policy
    uv run python scripts/servo_budget.py --hold

    # full dynamic duty from a joint-target trajectory
    uv run python scripts/servo_budget.py --traj walk.csv

``--traj`` wants a CSV with a ``time`` column plus one column per joint name
(the 14 RL joints), holding position targets in radians. A log from the real
robot works, which makes this a sim2real comparison as well as a budget.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mjlab_microduck.robot import servo_specs as ss  # noqa: E402

DEFAULT_SCENE = (Path(ss.__file__).resolve().parent
                 / "microduck" / "scene_walk_nobatt.xml")

HOME = {
    "left_hip_yaw": 0.0, "right_hip_yaw": 0.0,
    "left_hip_roll": -0.0873, "right_hip_roll": 0.0873,
    "left_hip_pitch": -0.4579, "right_hip_pitch": 0.4579,
    "left_knee": -0.0049, "right_knee": 0.0049,
    "left_ankle": 0.4530, "right_ankle": -0.4530,
    "neck_pitch": 0.3491, "head_pitch": 0.3491, "head_yaw": 0.0, "head_roll": 0.0,
}

# Fraction of stall above which we call a sample "saturated".
SATURATION = 0.9


def actuator_index(model) -> dict[str, int]:
    return {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a): a
            for a in range(model.nu)}


def set_targets(model, data, pose: dict[str, float], act: dict[str, int]) -> None:
    for name, value in pose.items():
        if name in act:
            data.ctrl[act[name]] = value


def settle(model, data, seconds: float = 1.2) -> None:
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)


def crouch_envelope() -> list[tuple[str, dict[str, float]]]:
    """Poses a walking policy actually visits: upright through a deep crouch,
    plus the head at its pitch extremes (where the SCS0009 is marginal)."""
    poses = []
    for depth_deg in (0, 10, 20, 30, 40):
        d = math.radians(depth_deg)
        pose = dict(HOME)
        for side, sign in (("left", -1.0), ("right", 1.0)):
            pose[f"{side}_hip_pitch"] = HOME[f"{side}_hip_pitch"] + sign * d
            pose[f"{side}_knee"] = HOME[f"{side}_knee"] + sign * 2 * d
            pose[f"{side}_ankle"] = HOME[f"{side}_ankle"] - sign * d
        poses.append((f"crouch {depth_deg} deg", pose))
    for pitch_deg in (-80, 0, 80):
        pose = dict(HOME)
        pose["head_pitch"] = math.radians(pitch_deg)
        poses.append((f"head_pitch {pitch_deg:+d} deg", pose))
    return poses


def run_hold(model, scene: Path) -> dict[str, np.ndarray]:
    act = actuator_index(model)
    traces: dict[str, list[float]] = {n: [] for n in act}
    for label, pose in crouch_envelope():
        data = mujoco.MjData(model)
        for name, v in pose.items():
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid >= 0:
                data.qpos[model.jnt_qposadr[jid]] = v
        set_targets(model, data, pose, act)
        mujoco.mj_forward(model, data)
        settle(model, data)
        # Average the last 0.2 s so we read a settled value, not a transient.
        window = int(0.2 / model.opt.timestep)
        acc = np.zeros(model.nu)
        for _ in range(window):
            mujoco.mj_step(model, data)
            acc += np.abs(data.actuator_force)
        for name, a in act.items():
            traces[name].append(acc[a] / window)
        print(f"  held {label}")
    return {k: np.asarray(v) for k, v in traces.items()}


def run_traj(model, path: Path) -> dict[str, np.ndarray]:
    act = actuator_index(model)
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"{path}: empty")
    joints = [c for c in rows[0] if c in act]
    if not joints:
        raise SystemExit(f"{path}: no columns match actuator names {sorted(act)}")
    print(f"  {len(rows)} rows, {len(joints)} joint columns")

    data = mujoco.MjData(model)
    first = {j: float(rows[0][j]) for j in joints}
    for name, v in first.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = v
    set_targets(model, data, first, act)
    mujoco.mj_forward(model, data)
    settle(model, data, 0.5)

    traces: dict[str, list[float]] = {n: [] for n in act}
    times = [float(r["time"]) for r in rows] if "time" in rows[0] else None
    for i, row in enumerate(rows):
        set_targets(model, data, {j: float(row[j]) for j in joints}, act)
        dt = (times[i] - times[i - 1]) if (times and i) else 0.02
        for _ in range(max(1, int(round(dt / model.opt.timestep)))):
            mujoco.mj_step(model, data)
        for name, a in act.items():
            traces[name].append(abs(float(data.actuator_force[a])))
    return {k: np.asarray(v) for k, v in traces.items()}


def report(traces: dict[str, np.ndarray]) -> int:
    print(f"\n{'joint':<17}{'servo':<10}{'peak':>8}{'%stall':>8}"
          f"{'RMS':>8}{'%rated':>8}{'Apk':>7}{'Arms':>7}  verdict")
    print("-" * 88)
    worst = 0
    pack_peak = pack_rms = 0.0
    for joint, trace in traces.items():
        servo = ss.SERVO_FOR_JOINT.get(joint)
        if servo is None or trace.size == 0:
            continue
        peak = float(np.max(trace))
        rms = float(np.sqrt(np.mean(trace ** 2)))
        stall = servo.torque_at_nominal_nm
        rated = servo.rated_torque_nm or 0.2 * stall
        kt = servo.kt_nm_per_a
        a_pk, a_rms = (peak / kt, rms / kt) if kt else (float("nan"),) * 2
        pack_peak += 0 if math.isnan(a_pk) else a_pk
        pack_rms += 0 if math.isnan(a_rms) else a_rms

        if peak > stall:
            verdict, level = "OVER STALL", 3
        elif rms > rated:
            verdict, level = f"THERMAL: {rms/rated:.1f}x rated", 2
        elif peak > SATURATION * stall:
            verdict, level = "near stall", 1
        else:
            verdict, level = f"ok ({rms/rated*100:.0f}% rated)", 0
        worst = max(worst, level)
        print(f"{joint:<17}{servo.name:<10}{peak:8.3f}{100*peak/stall:7.1f}%"
              f"{rms:8.3f}{100*rms/rated:7.1f}%{a_pk:7.2f}{a_rms:7.2f}  {verdict}")

    print("-" * 88)
    print(f"pack current: peak {pack_peak:.1f} A, RMS {pack_rms:.1f} A")
    if pack_rms > 0:
        print(f"  -> a 3S pack must sustain {pack_rms:.1f} A; size wiring and the "
              f"BEC for the {pack_peak:.1f} A peak")
    if worst >= 2:
        print("\nFAIL: at least one joint exceeds its continuous rating. It will "
              "work on the bench and thermal-protect in a sustained walk.")
    elif worst == 1:
        print("\nWARN: a joint is near stall. No headroom for a stumble.")
    else:
        print("\nOK: every joint inside its continuous rating.")
    return 1 if worst >= 2 else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default=str(DEFAULT_SCENE))
    ap.add_argument("--hold", action="store_true",
                    help="static holding duty across the crouch envelope")
    ap.add_argument("--traj", help="CSV of joint position targets over time")
    args = ap.parse_args()
    if not args.hold and not args.traj:
        ap.error("pass --hold or --traj")

    model = mujoco.MjModel.from_xml_path(args.scene)
    print(f"model {Path(args.scene).name}: {model.body_mass.sum()*1000:.0f} g, "
          f"{model.nu} actuators, dt={model.opt.timestep}")
    if not ss.RETARGET_COMPLETE:
        print("NOTE: actuator dynamics are still XL330 (see RETARGET_BLOCKERS); "
              "torques here are indicative, not deployment-grade.")

    traces = run_traj(model, Path(args.traj)) if args.traj else run_hold(model, Path(args.scene))
    return report(traces)


if __name__ == "__main__":
    raise SystemExit(main())

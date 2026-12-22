"""Bake the phase-walk reference table
(src/mjlab_microduck/phase_walk/data/phase_walk_reference_nobatt.json).

The table is a function of gait phase only: leg targets (`action`), leg joint
angles (`joint_pos`) and per-foot stance, for several forward speeds. Rows =
stride scales of ONE scripted gait (data/gait_params_walk_slow_bk.json, found by
scripts/search_phase_gait.py under the pre-training gate's limits): stride 0 = stepping in place, stride 1 =
the full walk. Each robot's table is baked on its own model about its own HOME
(stored in the table as `home`).

Measured 2026-12-11: that gait replayed WITHOUT its balance feedback (pure
function of phase) falls within ~1.2 s in the deployment sim at stride 0, 0.25,
0.75 and 1.0, where the feedback version walks 10 s with 0 falls in 5 seeds. So
the table is baked from the FEEDBACK gait's measured trajectory:

  1. Each row is replayed from HOME in the CPU deployment sim
     (scripts/phase_walk_rehearsal.py: Feetech BAM + command delay) with the
     gait's roll/pitch feedback on and the phase clock of reference.py.
  2. Per phase bin, averaged over cycles and seeds: the leg targets sent
     (-> action), the joint angles reached (-> joint_pos, what the imitation
     reward compares with) and foot contact (-> stance).
  3. All three are mirror-symmetrised (left/right exact mirrors half a cycle
     apart) and written. The row's speed key is the measured forward speed.

The baked `action` replayed open-loop is NOT a stable walk (it is the feedback
gait's average); the policy has to supply the balance. `--video` shows both.

    uv run scripts/bake_phase_reference.py [--robot nobatt]
    uv run scripts/bake_phase_reference.py --video sim_videos/reference_gait.mp4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase_walk_rehearsal as rh  # noqa: E402

from mjlab_microduck.phase_walk import reference as ref  # noqa: E402
from mjlab_microduck.phase_walk.scripted_gait import DATA_DIR, KNEE_MARGIN, ScriptedGait, load_params, without_feedback  # noqa: E402

TICKS = round(ref.GAIT_PERIOD_S / ref.CONTROL_DT)
assert abs(TICKS * ref.CONTROL_DT - ref.GAIT_PERIOD_S) < 1e-9, "the gait period must be a whole number of control ticks"
K = 2 * TICKS  # phase bins, two per control tick (50 at 0.50 s). The clock visits phases j/TICKS, so runs
# start at phase0 = 0 and 1/K to fill every bin; even, so half a cycle is exactly K/2 bins.
STRIDE_SCALES = (0.0, 0.25, 0.5, 0.75, 1.0)
SEEDS = (0, 1, 2, 3, 4, 5)
LEGS = list(ref.LEG_IDS)


def scaled(params: dict, stride: float) -> dict:
    p = dict(params)
    p["S"] = params["S"] * stride
    p["yaw"] = params["yaw"] * stride
    return p


def feedback_controller(gait: ScriptedGait, p: dict, phase0: float = 0.0):
    """The scripted gait with its roll/pitch feedback, on the reference phase clock.
    Head joints stay at HOME (the gait's neck offset is not needed; measured)."""

    def f(k, sim):
        d = sim.data
        R = d.xmat[sim.trunk].reshape(3, 3)
        roll = np.arctan2(R[2, 1], R[2, 2])
        pitch = -np.arcsin(np.clip(R[2, 0], -1, 1))
        w = d.qvel[3:6]
        tgt, _ = gait.targets(p, k / 50, (roll, pitch, w[0], w[1]), phase=float(ref.phase_at(k, phase0)))
        tgt[5:9] = sim.home[5:9]
        return tgt

    return f


def open_loop_action(gait: ScriptedGait, params: dict, stride: float) -> np.ndarray:
    """[K, 10] targets of the gait with feedback gains zeroed (used only to measure
    that the pure open-loop version falls)."""
    p = without_feedback(scaled(params, stride))
    return np.stack([gait.targets(p, 0.0, phase=k / K, ramp=1.0)[0][LEGS] - gait.home[LEGS] for k in range(K)])


def scripted_stance(gait: ScriptedGait, p: dict) -> np.ndarray:
    """[K, 2] stance of the gait's own schedule: a foot is in swing (0) wherever its lift bump
    is non-zero (the window the gait unloads it in), on the ground (1) elsewhere."""
    return np.array([[0.0 if b > 1e-9 else 1.0 for b in gait.targets(p, 0.0, phase=k / K, ramp=1.0)[1]] for k in range(K)])


def symmetrise(x: np.ndarray, sign: float) -> np.ndarray:
    """Average a [K, 2n] (left n, right n) phase table with its mirror image."""
    n = x.shape[1] // 2
    mirrored = sign * np.roll(np.concatenate([x[:, n:], x[:, :n]], axis=1), K // 2, axis=0)
    return 0.5 * (x + mirrored)


def table_from(actions, speeds=None, joint_pos=None, stance=None) -> ref.PhaseReference:
    n = len(actions)
    return ref.PhaseReference(dict(
        gait_period_s=ref.GAIT_PERIOD_S, speeds=list(speeds or range(n)),
        action=[np.asarray(a).tolist() for a in actions],
        joint_pos=[np.asarray(a).tolist() for a in (joint_pos or actions)],
        stance=[np.asarray(a).tolist() for a in (stance or [np.ones((K, 2))] * n)]))


def measure(sim: rh.Rehearsal, make_controller, T=10.0, seeds=SEEDS):
    """Run a controller; return (stats per seed, action [K,10], joint_pos [K,10], stance [K,2])
    binned by phase over the runs that did not fall."""
    stats, asum, qsum, csum, na, nq = [], np.zeros((K, 10)), np.zeros((K, 10)), np.zeros((K, 2)), np.zeros(K), np.zeros(K)
    for s in seeds:
        phase0 = (s % 2) / K
        out, rec = sim.run(make_controller(phase0), T=T, seed=s)
        stats.append(out)
        if out["fell"] is not None:
            continue
        for k in range(100, int(T * 50)):
            b = int(round(float(ref.phase_at(k, phase0)) * K)) % K  # target sent at tick k
            asum[b] += rec["targets"][k][LEGS] - sim.home[LEGS]
            na[b] += 1
            b = int(round(float(ref.phase_at(k + 1, phase0)) * K)) % K  # state after tick k's physics = tick k+1
            qsum[b] += rec["joints"][k][LEGS] - sim.home[LEGS]
            csum[b] += rec["contact"][k]
            nq[b] += 1
    if na.min() == 0 or nq.min() == 0:  # every run fell (or a bin was never visited)
        return stats, None, None, None
    na, nq = na[:, None], nq[:, None]
    return stats, asum / na, qsum / nq, csum / nq


def line(name, stats):
    r = stats[0]
    return (f"{name:34s} speed {np.mean([x['v'][0] for x in stats]):6.3f} m/s  falls {sum(x['fell'] is not None for x in stats)}/{len(stats)}"
            f"  lift L/R {r['lift_mm']} mm  swing {r['swing_s']} s  steps/s {r['steps_per_s']}  duty {r['duty']}  tilt {r['tilt_deg']} deg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="waddle_G_1s")
    ap.add_argument("--robot", choices=sorted(ref.REFERENCE_PATHS), default="nobatt")
    ap.add_argument("--pose", choices=("G", "friend"), default="G",
                    help="the pose the table is baked about (HOME): G = the walk tasks' default pose (2026-12-21)")
    ap.add_argument("--speed-key", choices=("measured", "kinematic"), default="kinematic",
                    help="row speed key: the forward speed the gait measured, or the stride's kinematic speed "
                         "S / ((1 - ds) T) (2026-12-22: the open-loop plain waddle slides in place, measured ~0 m/s)")
    ap.add_argument("--stance", choices=("measured", "scripted"), default="scripted",
                    help="per-foot stance in the table: the measured contact, or the gait's own swing windows "
                         "(2026-12-22: the plain waddle keeps both soles on the floor in the open-loop sim, so the "
                         "measured stance has no swing and would make contact_match's swing gain ~30x)")
    ap.add_argument("--video")
    ap.add_argument("--scene", help="another scene XML of the same robot (a regenerated model in another checkout)")
    ap.add_argument("--dry-run", action="store_true", help="measure only, do not write the table")
    args = ap.parse_args()

    params = load_params(args.params)
    meta = json.loads((DATA_DIR / f"gait_params_{args.params}.json").read_text())
    assert abs(float(meta.get("period_s", ref.GAIT_PERIOD_S)) - ref.GAIT_PERIOD_S) < 1e-9, "gait searched at another period"
    assert abs(params["f"] * ref.GAIT_PERIOD_S - 1.0) < 1e-6, "the gait's own frequency is not 1 / GAIT_PERIOD_S"
    if args.scene:
        rh.SCENES[args.robot] = args.scene
    sim = rh.Rehearsal(robot=f"{args.robot}_g" if args.pose == "G" else args.robot)
    # The IK's knee cap must be the one the gait was searched with (stored by search_phase_gait.py).
    knee_margin = math.radians(meta["knee_margin_deg"]) if "knee_margin_deg" in meta else KNEE_MARGIN
    gait = ScriptedGait.from_model(sim.home, xml=rh.SCENES[args.robot], knee_margin=knee_margin)
    rows = []
    for s in STRIDE_SCALES:
        ol = measure(sim, lambda ph0, t=table_from([open_loop_action(gait, params, s)] * 2): rh.reference_controller(t, (1.0, 0, 0), ph0))[0]
        print(line(f"stride x{s:.2f} no feedback (open loop)", ol), flush=True)
        stats, act, q, st = measure(sim, lambda ph0: feedback_controller(gait, scaled(params, s), ph0))
        print(line(f"stride x{s:.2f} with feedback", stats), flush=True)
        vx = float(np.mean([r["v"][0] for r in stats if r["fell"] is None]))
        falls = sum(r["fell"] is not None for r in stats)
        assert falls <= 1 and act is not None, "reference source gait falls"  # fallen runs are left out of the average
        rows.append(dict(stride=s, vx=vx, falls=falls, action=symmetrise(act, -1.0), joint_pos=symmetrise(q, -1.0),
                         stance=(symmetrise(st if args.stance == "measured" else scripted_stance(gait, scaled(params, s)), 1.0) >= 0.5).astype(float),
                         measured_swing=(1.0 - (symmetrise(st, 1.0) >= 0.5)).mean(0).round(3).tolist(), stats=stats, open_loop_falls=sum(r["fell"] is not None for r in ol)))
        bk = measure(sim, lambda ph0, t=table_from([rows[-1]["action"]] * 2): rh.reference_controller(t, (1.0, 0, 0), ph0))[0]
        rows[-1]["baked_open_loop"] = bk
        print(line(f"stride x{s:.2f} baked table, open loop", bk), flush=True)

    if args.speed_key == "kinematic":
        speeds = [s * params["S"] / ((1.0 - params["ds"]) * ref.GAIT_PERIOD_S) for s in STRIDE_SCALES]
    else:
        speeds = [r["vx"] for r in rows]
    speeds[0] = 0.0  # the in-place row is the reference for (near-)zero forward commands
    # rows must be ordered and distinct for the speed lookup; this robot's whole range is ~0.085 m/s over 5 rows
    assert all(b - a > 0.005 for a, b in zip(speeds, speeds[1:])), f"rows not ordered by speed: {speeds}"
    table = dict(
        provenance=f"scripts/bake_phase_reference.py --robot {args.robot} --pose {args.pose} --params {args.params}, scripted gait "
                   f"data/gait_params_{args.params}.json (backward-knee IK) with its own feedback gains (all 0 = open loop), replayed in the CPU deployment sim (Feetech BAM + command delay) "
                   f"on {os.path.basename(rh.SCENES[args.robot])}; phase-binned mean of targets / joints / contact; offsets from `home`",
        robot=args.robot,
        home=[round(float(x), 6) for x in sim.home],
        gait_period_s=ref.GAIT_PERIOD_S,
        num_bins=K,
        leg_joint_order=["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
                         "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"],
        stride_scales=list(STRIDE_SCALES),
        speeds=speeds,
        speed_key=args.speed_key,
        stance_source=args.stance,
        sign_check="pr 0 vs pi, 6 seeds, stride 0 / 1: pr 0 lift 0.0 / 0.2 mm, tilt 5.6 / 5.9 deg; pr pi lift 0 / 0 mm, tilt 3.4 / 3.7 deg; both 0 falls (2026-12-22, v-next model); pr 0 kept (the foot unloads when the sway is away from it)",
        measured=[dict(stride=r["stride"], vx=round(r["vx"], 4), falls=r["falls"], lift_mm=r["stats"][0]["lift_mm"],
                       swing_s=r["stats"][0]["swing_s"], measured_swing_fraction=r["measured_swing"], steps_per_s=r["stats"][0]["steps_per_s"],
                       open_loop_falls_of_6=r["open_loop_falls"],
                       baked_action_open_loop_falls_of_6=sum(x["fell"] is not None for x in r["baked_open_loop"])) for r in rows],
        action=[np.round(r["action"], 5).tolist() for r in rows],
        joint_pos=[np.round(r["joint_pos"], 5).tolist() for r in rows],
        stance=[r["stance"].tolist() for r in rows],
    )
    if not args.dry_run:
        ref.REFERENCE_PATHS[args.robot].write_text(json.dumps(table))
        ref.load_reference.cache_clear()
        print("wrote", ref.REFERENCE_PATHS[args.robot])
        if args.video:
            frames = []
            for label, stride in (("reference gait (scripted, with balance feedback): stepping in place", 0.0),
                                  (f"reference gait (scripted, with balance feedback): forward, measured {speeds[-1]:.2f} m/s", 1.0)):
                out, rec = sim.run(feedback_controller(gait, scaled(params, stride)), T=5.0, video=True, label=label)
                print(label, out)
                frames += rec["frames"]
            rh.save_video(args.video, frames)
            print("video", args.video)


if __name__ == "__main__":
    main()

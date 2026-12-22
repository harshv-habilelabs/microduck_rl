"""The robot's own numbers that the walk tasks are fitted to (measured on the model,
never carried over from the original robot).

Prints, for a robot's walk model at HOME: each leg joint's room to its CAD limit,
the foot lift the knee can give per limit margin, the forward / sideways / yaw
speed the joint-speed cap and the joint room allow, the stance geometry (sole
edges, hip-roll axis, CoM height) and what the stance means for weight transfer:
this leg has no ankle roll, so a foot is unloaded by swaying the hip roll, and how
far the pressure point moves for a given sway grows with the square of the cadence.

    uv run python scripts/walk_fit_numbers.py --robot nobatt [--scene other/scene_walk_nobatt.xml]

Used by tasks/microduck_velocity_nobatt_env_cfg.py (constants) and the 2026-12-20
walk A/B report.
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def numbers(robot: str = "nobatt", scene: str | None = None) -> dict:
    import phase_walk_rehearsal as rh
    from mjlab_microduck import pretrain_gate as pg
    from mjlab_microduck.phase_walk.scripted_gait import ScriptedGait
    from mjlab_microduck.robot import servo_specs

    if scene:
        rh.SCENES[robot] = scene
    sim = rh.Rehearsal(robot=robot)
    m, d = sim.model, sim.data
    sim.run(lambda k, s: s.home.copy(), T=3.0, seed=0)  # settle on the floor at HOME
    lim = {n: m.jnt_range[m.joint(n).id] for n in sim.names}
    room = {n: (math.degrees(h - lim[n][0]), math.degrees(lim[n][1] - h)) for n, h in zip(sim.names, sim.home)}
    g = ScriptedGait.from_model(sim.home, xml=rh.SCENES[robot], knee_margin=0.0)
    leg = g._reach(g.bend0)
    lift = {mg: 1000 * (leg - g._reach(g.bend_max - math.radians(mg))) for mg in (0, 5, 10, 11, 15, 20)}
    cap = pg.SPEED_FRACTION * servo_specs.ST3215_HS.max_speed_rad_s
    soles = []
    for i, gid in enumerate(sim.feet):
        w = d.geom_xpos[gid] + sim.verts[i] @ d.geom_xmat[gid].reshape(3, 3).T
        s = w[w[:, 2] < w[:, 2].min() + 0.0005]
        soles.append((float(s[:, 1].min()), float(s[:, 1].max())))
    com = d.subtree_com[sim.trunk]
    hip_y = float(d.xanchor[m.joint("left_hip_roll").id][1])
    hip_z = float(d.xanchor[m.joint("left_hip_roll").id][2])
    inner = min(abs(soles[0][0]), abs(soles[0][1]))
    centre = 0.5 * (abs(soles[0][0]) + abs(soles[0][1]))
    return dict(room_deg=room, leg_m=leg, bend_home_deg=math.degrees(g.bend0), lift_mm_by_margin=lift,
                stretch_mm=1000 * (g.r_max - leg), speed_cap=cap, v_fwd=cap * leg / (1.5 * math.pi / 2),
                sole_inner_m=inner, sole_centre_m=centre, sole_width_m=abs(soles[0][1] - soles[0][0]),
                com_z=float(com[2]), hip_roll_y=hip_y, hip_roll_z=hip_z)


def sway_needed(n: dict, period: float, target_m: float) -> tuple[float, float]:
    """(CoM sway amplitude m, hip-roll amplitude deg) that puts the pressure point
    `target_m` from the midline, for a sinusoidal sway at `period` (linear inverted
    pendulum: pressure point = CoM x (1 + w^2 z / g))."""
    w = 2 * math.pi / period
    amp = target_m / (1.0 + w * w * n["com_z"] / 9.81)
    return amp, math.degrees(math.asin(min(1.0, amp / n["hip_roll_z"])))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--robot", default="nobatt_g", choices=("nobatt", "nobatt_g"))
    ap.add_argument("--scene")
    a = ap.parse_args()
    n = numbers(a.robot, a.scene)
    print(f"leg (hip pitch to ankle, sagittal) {1000 * n['leg_m']:.1f} mm, knee bent {n['bend_home_deg']:.1f} deg backward at HOME")
    print("room to the CAD limit at HOME, deg (below, above):")
    for name, (lo, hi) in n["room_deg"].items():
        if name.startswith("left"):
            print(f"  {name:15s} {lo:6.1f} {hi:6.1f}")
    print("foot lift from bending the knee, by margin kept from its limit:")
    print("  " + ", ".join(f"{mg} deg: {mm:.1f} mm" for mg, mm in n["lift_mm_by_margin"].items())
          + f"; straightening the stance leg adds at most {n['stretch_mm']:.1f} mm")
    print(f"joint-speed cap {n['speed_cap']:.2f} rad/s -> forward speed {n['v_fwd']:.3f} m/s (swing 40 % of the cycle, cosine profile)")
    rl = n["room_deg"]["left_hip_roll"]
    yw = n["room_deg"]["left_hip_yaw"]
    side = n["leg_m"] * (math.sin(math.radians(rl[0] - 10)) + math.sin(math.radians(rl[1] - 10))) / 0.5
    print(f"hip roll kept 10 deg from its limits -> sideways {side:.3f} m/s; hip yaw -> {math.radians(yw[0] + yw[1] - 20) / 0.5:.2f} rad/s (0.5 s cycle)")
    print(f"stance: sole {1000 * n['sole_inner_m']:.1f} to {1000 * (n['sole_inner_m'] + n['sole_width_m']):.1f} mm from the midline "
          f"({1000 * n['sole_width_m']:.0f} mm wide), hip-roll axis {1000 * n['hip_roll_y']:.1f} mm out and {1000 * n['hip_roll_z']:.0f} mm up, "
          f"CoM {1000 * n['com_z']:.0f} mm up")
    usable = min(rl) - 10.0
    print(f"hip-roll sway that unloads a foot (pressure point at the other sole's inner edge / centre); usable with a 10 deg margin: {usable:.1f} deg")
    for period in (0.35, 0.44, 0.50, 0.60, 0.90):
        a_in, th_in = sway_needed(n, period, n["sole_inner_m"])
        a_c, th_c = sway_needed(n, period, n["sole_centre_m"])
        print(f"  cycle {period:.2f} s: CoM +-{1000 * a_in:.1f} mm = hip roll +-{th_in:.1f} deg / CoM +-{1000 * a_c:.1f} mm = +-{th_c:.1f} deg")


if __name__ == "__main__":
    main()

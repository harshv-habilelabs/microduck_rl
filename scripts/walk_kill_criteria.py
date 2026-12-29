"""Kill criteria for a walk policy, read off rollouts in the CPU deployment sim.

A policy that fails ANY criterion is not shown as a walk (2026-12-20: earlier walk
policies passed "does not fall, tracks speed" in sim with a gait the hardware
cannot do). Same sim as scripts/phase_walk_rehearsal.py (Feetech BAM + command
delay, 200 Hz physics, 50 Hz control). Per forward command, SEEDS x SECONDS:

  falls        no fall in any run
  speed        mean forward speed within SPEED_TOL of the command; sideways and
               yaw drift small
  alternation  the feet swing in turn (L R L R), each takes its share of the
               swings, and there is no flight phase
  cycle        gait cycle (lift-off to lift-off of the same foot) inside the
               pre-training gate's 0.45-0.90 s
  joint_speed  peak joint speed of the ST3215 joints <= half the servo's no-load
               speed (5.55 rad/s); peak = 99.5th percentile of the tick-to-tick
               speed (two ticks in 400 are impacts, the absolute maximum is printed)
  limits       every joint stays >= 10 deg from its limit, every tick (measured
               limits from robot_facts_<robot>.json where they exist, else CAD)
  stand        at zero command: no steps, no drift, no fall

    uv run scripts/walk_kill_criteria.py --robot nobatt --onnx policy.onnx              # velocity walk (51-D obs)
    uv run scripts/walk_kill_criteria.py --robot nobatt --onnx policy.onnx --phase-obs  # phase walk (53-D obs)
    uv run scripts/walk_kill_criteria.py --robot nobatt_g --gait waddle_G_1s             # the scripted reference gait

Exit code 0 = every criterion passed, 1 = at least one failed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DT = 0.02
SETTLE_S = 2.0                 # not judged: start-up from HOME
SEEDS = (1, 2, 3, 4, 5)        # seed 0 starts exactly at HOME; these start +-0.05 rad off
SECONDS = 10.0
COMMANDS = (0.10, 0.20)        # m/s forward; zero is always tested as well

SPEED_TOL_REL = 0.25           # |v - cmd| <= max(SPEED_TOL_ABS, SPEED_TOL_REL * cmd)
SPEED_TOL_ABS = 0.03           # m/s
DRIFT_VY = 0.03                # m/s, mean sideways speed while commanded straight
DRIFT_WZ = 0.15                # rad/s, mean yaw rate while commanded straight
ALTERNATION_MIN = 0.9          # share of swings that follow a swing of the OTHER foot
SHARE_BAND = (0.4, 0.6)        # each foot's share of the swings
FLIGHT_MAX = 0.02              # share of time with both feet in the air
MIN_SWING_S = 0.06             # shorter air intervals are contact chatter, not steps
SPEED_PERCENTILE = 99.5
LIMIT_MARGIN_DEG = 10.0        # pretrain_gate.LIMIT_MARGIN_MEASURED_DEG
STAND_V = 0.02                 # m/s
STAND_WZ = 0.1                 # rad/s
STAND_STEPS_PER_S = 0.2
ST3215 = [0, 1, 2, 3, 4, 5, 9, 10, 11, 12, 13]   # legs + neck pitch (canonical servo order)


def swing_events(con: np.ndarray, t0: int):
    """[(lift-off tick, foot, duration s)] of every air interval >= MIN_SWING_S that starts at or after t0."""
    ev = []
    for foot in range(2):
        start = None
        for k in range(max(t0, 1), len(con)):
            if not con[k, foot]:
                if start is None and con[k - 1, foot]:
                    start = k
            elif start is not None:
                if (k - start) * DT >= MIN_SWING_S:
                    ev.append((start, foot, (k - start) * DT))
                start = None
    return sorted(ev)


def run_numbers(rec: dict, fell, limits_rad: np.ndarray) -> dict:
    """The numbers the criteria read, from one run's record (contact [N,2] bool,
    joints [N,14] rad, vel [N,3] yaw-frame vx, vy, wz). limits_rad: [14, 2]."""
    t0 = int(SETTLE_S / DT)
    con, q, vel = np.asarray(rec["contact"], bool), np.asarray(rec["joints"], float), np.asarray(rec["vel"], float)
    end = len(con) if fell is None else max(t0 + 1, int(fell / DT))
    ev = [e for e in swing_events(con[:end], t0)]
    feet = [f for _, f, _ in ev]
    alternation = float(np.mean([a != b for a, b in zip(feet, feet[1:])])) if len(feet) > 1 else 0.0
    share = float(np.mean(feet)) if feet else 0.0   # share of swings by the RIGHT foot
    cycles = [b - a for foot in range(2) for a, b in zip(*(lambda t: (t, t[1:]))([k for k, f, _ in ev if f == foot]))]
    qd = np.abs(np.diff(q[t0:end], axis=0)) / DT
    margin = np.minimum(q[t0:end] - limits_rad[:, 0], limits_rad[:, 1] - q[t0:end])
    j = int(margin.min(axis=0).argmin())
    return dict(
        fell=fell,
        v=vel[t0:end].mean(axis=0).tolist(),
        steps_per_s=len(ev) / max((end - t0) * DT, DT),
        alternation=alternation,
        right_share=share,
        flight=float((~con[t0:end].any(axis=1)).mean()),
        cycle_s=float(np.mean(cycles) * DT) if cycles else 0.0,   # mean: a 0.45 s cycle is 22.5 ticks

        joint_speed=float(np.percentile(qd[:, ST3215], SPEED_PERCENTILE, axis=0).max()) if len(qd) else 0.0,
        joint_speed_max=float(qd[:, ST3215].max()) if len(qd) else 0.0,
        fastest_joint=int(ST3215[int(np.percentile(qd[:, ST3215], SPEED_PERCENTILE, axis=0).argmax())]) if len(qd) else 0,
        limit_margin_deg=float(np.degrees(margin.min())),
        tightest_joint=j,
    )


def judge(cmd: float, runs: list[dict], speed_cap: float, period_band=(0.45, 0.90)) -> dict[str, tuple[bool, str]]:
    """{criterion: (passed, what was measured)} for one command, over its runs (worst run decides)."""
    out = {}
    falls = [r["fell"] for r in runs if r["fell"] is not None]
    out["falls"] = (not falls, f"{len(falls)}/{len(runs)} runs fell" + (f" (first at {min(falls):.1f} s)" if falls else ""))
    vx = float(np.mean([r["v"][0] for r in runs]))
    vy = float(np.max([abs(r["v"][1]) for r in runs]))
    wz = float(np.max([abs(r["v"][2]) for r in runs]))
    margin = min(runs, key=lambda r: r["limit_margin_deg"])
    out["limits"] = (margin["limit_margin_deg"] >= LIMIT_MARGIN_DEG,
                     f"closest {margin['limit_margin_deg']:.1f} deg from a limit (joint {margin['tightest_joint']}; needs {LIMIT_MARGIN_DEG:.0f})")
    fast = max(runs, key=lambda r: r["joint_speed"])
    out["joint_speed"] = (fast["joint_speed"] <= speed_cap,
                          f"peak {fast['joint_speed']:.2f} rad/s (joint {fast['fastest_joint']}; absolute max "
                          f"{max(r['joint_speed_max'] for r in runs):.2f}; allowed {speed_cap:.2f})")
    if cmd == 0.0:
        sps = float(np.max([r["steps_per_s"] for r in runs]))
        vmax = float(np.max([math.hypot(r["v"][0], r["v"][1]) for r in runs]))
        out["stand"] = (vmax <= STAND_V and wz <= STAND_WZ and sps <= STAND_STEPS_PER_S,
                        f"drift {vmax:.3f} m/s (<= {STAND_V}), yaw {wz:.2f} rad/s (<= {STAND_WZ}), {sps:.2f} steps/s (<= {STAND_STEPS_PER_S})")
        return out
    tol = max(SPEED_TOL_ABS, SPEED_TOL_REL * abs(cmd))
    out["speed"] = (abs(vx - cmd) <= tol and vy <= DRIFT_VY and wz <= DRIFT_WZ,
                    f"{vx:.3f} m/s for {cmd:.2f} (+-{tol:.3f}); sideways {vy:.3f} (<= {DRIFT_VY}), yaw {wz:.2f} rad/s (<= {DRIFT_WZ})")
    alt = float(np.min([r["alternation"] for r in runs]))
    shares = [r["right_share"] for r in runs]
    flight = float(np.max([r["flight"] for r in runs]))
    out["alternation"] = (alt >= ALTERNATION_MIN and SHARE_BAND[0] <= min(shares) and max(shares) <= SHARE_BAND[1] and flight <= FLIGHT_MAX,
                          f"{100 * alt:.0f} % of swings follow the other foot (>= {100 * ALTERNATION_MIN:.0f}), right foot takes "
                          f"{100 * min(shares):.0f}-{100 * max(shares):.0f} % of them, flight {100 * flight:.1f} % of the time")
    cyc = [r["cycle_s"] for r in runs]
    out["cycle"] = (period_band[0] - 0.005 <= min(cyc) and max(cyc) <= period_band[1] + 0.005,
                    f"gait cycle {min(cyc):.2f}-{max(cyc):.2f} s (allowed {period_band[0]:.2f}-{period_band[1]:.2f}), "
                    f"{np.mean([r['steps_per_s'] for r in runs]):.1f} steps/s")
    return out


def gate_robot(robot):
    """The gate's name for the robot: pose G (nobatt_g) is the same robot, model and facts as nobatt."""
    return "nobatt" if robot == "nobatt_g" else robot


def limits_for(robot: str, names) -> tuple[np.ndarray, int]:
    """([14, 2] rad joint limits in `names` order, how many are measured)."""
    from mjlab_microduck import pretrain_gate as pg

    inp = pg.load_inputs(gate_robot(robot))
    measured = (inp.facts or {}).get("joint_limits_deg", {})
    out, n = [], 0
    for name in names:
        m = measured.get(name)
        if m:
            out.append([math.radians(m[0]), math.radians(m[1])])
            n += 1
        else:
            out.append(list(inp.limits_rad[name]))
    return np.array(out), n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--robot", default="nobatt_g", choices=("nobatt", "nobatt_g"))
    ap.add_argument("--onnx", help="policy to judge")
    ap.add_argument("--phase-obs", action="store_true", help="the ONNX takes the 53-D phase-walk obs")
    ap.add_argument("--gait", help="judge the scripted gait data/gait_params_<name>.json instead (with its feedback); "
                                   "commands are then stride scales' measured speeds")
    ap.add_argument("--commands", default=",".join(f"{c:.2f}" for c in COMMANDS), help="forward speeds, m/s (zero is added)")
    ap.add_argument("--scene", help="another scene XML of the same robot")
    ap.add_argument("--json", help="write every number here")
    ap.add_argument("--video", help="write an mp4 (one 5 s clip per command), captioned with the verdict")
    a = ap.parse_args(argv)
    assert bool(a.onnx) != bool(a.gait), "give --onnx PATH or --gait NAME"

    import phase_walk_rehearsal as rh
    from mjlab_microduck import pretrain_gate as pg
    from mjlab_microduck.robot import servo_specs

    if a.scene:
        rh.SCENES[a.robot] = a.scene
    sim = rh.Rehearsal(a.onnx, phase_obs=a.phase_obs, robot=a.robot)
    limits, n_measured = limits_for(a.robot, sim.names)
    speed_cap = pg.SPEED_FRACTION * (pg._fact(pg.load_inputs(gate_robot(a.robot)).facts, "st3215_fastest_seen_speed_rad_s")
                                     or servo_specs.ST3215_HS.max_speed_rad_s)
    band = (pg.PERIOD_MIN_S, pg.PERIOD_MAX_S)

    if a.gait:
        import bake_phase_reference as bake
        from mjlab_microduck.phase_walk.scripted_gait import DATA_DIR, ScriptedGait, load_params

        meta = json.loads((DATA_DIR / f"gait_params_{a.gait}.json").read_text())
        gait = ScriptedGait.from_model(sim.home, xml=rh.SCENES[a.robot], knee_margin=math.radians(meta.get("knee_margin_deg", 2.9)))
        params = load_params(a.gait)
        # The gait runs on the clock it was searched at (its file's period_s), not the module default.
        period = float(meta.get("period_s", bake.ref.GAIT_PERIOD_S))

        def gait_controller(p):
            def f(k, sim):
                R = sim.data.xmat[sim.trunk].reshape(3, 3)
                w = sim.data.qvel[3:6]
                fb = (np.arctan2(R[2, 1], R[2, 2]), -np.arcsin(np.clip(R[2, 0], -1, 1)), w[0], w[1])
                tgt, _ = gait.targets(p, k / 50, fb, phase=(k * 0.02 / period) % 1.0)
                tgt[5:9] = sim.home[5:9]
                return tgt

            return f

        print(f"scripted gait '{a.gait}', period {period:.2f} s, knee margin {meta.get('knee_margin_deg')} deg")
        cases = [(s, lambda s=s: gait_controller(bake.scaled(params, s))) for s in (0.0, 0.5, 1.0)]
    else:
        cmds = [0.0] + [float(x) for x in a.commands.split(",") if float(x) != 0.0]
        cases = [(c, lambda: rh.policy_controller(sim)) for c in cmds]

    ok, report, frames = True, {}, []
    for key, make in cases:
        runs = []
        for seed in SEEDS:
            out, rec = sim.run(make(), T=SECONDS, seed=seed, cmd=(0.0 if a.gait else key, 0.0, 0.0))
            runs.append(run_numbers(rec, out["fell"], limits))
        # A scripted gait has no command: its stride row is judged against the speed it reaches itself.
        cmd = key if not a.gait else (0.0 if key == 0.0 else float(np.mean([r["v"][0] for r in runs])))
        res = judge(cmd, runs, speed_cap, band)
        label = f"command {cmd:.2f} m/s" if not a.gait else f"stride x{key:.2f} ({cmd:.3f} m/s)"
        print(label)
        for name, (passed, detail) in res.items():
            print(f"  [{'PASS' if passed else 'FAIL'}] {name:<12} {detail}")
            ok &= passed
        report[label] = dict(criteria={k: dict(passed=bool(p), detail=d) for k, (p, d) in res.items()}, runs=runs)
        if a.video:
            verdict = "passes" if all(p for p, _ in res.values()) else "FAILS: " + ", ".join(k for k, (p, _) in res.items() if not p)
            frames += sim.run(make(), T=5.0, seed=1, cmd=(0.0 if a.gait else key, 0.0, 0.0), video=True,
                              label=f"{label}: {verdict}")[1]["frames"]
    kind = f"{n_measured}/14 joint limits measured, the rest CAD"
    print(f"\n{'PASSES every kill criterion' if ok else 'FAILS: not to be shown as a walk'} ({len(SEEDS)} seeds x {SECONDS:.0f} s per command; {kind})")
    if a.json:
        json.dump(report, open(a.json, "w"), indent=1, default=str)
    if a.video:
        rh.save_video(a.video, frames)
        print("video", a.video)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

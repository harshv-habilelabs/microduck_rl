#!/usr/bin/env python
"""Validate the bench pipeline end to end without any hardware.

Simulates a servo whose parameters we CHOSE, writes the result out as if it were
a real recording, fits it back, and reports how close the fit lands. It exercises
``mjlab_microduck.bench`` -> ``scripts/bench_fit.py`` -> ``bam.fit`` on the same
path a real recording takes, so a green run means the plumbing, the actuator
registration and the log schema are all correct.

What it does NOT prove: that a real servo behaves like BAM's model, or that the
priors are right. Only a bench can tell you that.

    uv run scripts/bench_selftest.py --servo st3215hs --model m1 --trials 300
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import mjlab_microduck.bench  # noqa: E402,F401  (registers the servos)
from bam.actuators import actuators  # noqa: E402
from bam.model import models  # noqa: E402
from bam.simulate import Simulator  # noqa: E402
from bam.trajectory import trajectories  # noqa: E402

from mjlab_microduck.robot.servo_specs import SCS0009, ST3215_HS  # noqa: E402

SPECS = {"st3215hs": ST3215_HS, "scs0009": SCS0009}

# The parameters we pretend the real servo has. Deliberately off the priors, so
# a fit that merely returns its starting point does not look like a success.
TRUTH = {
    "st3215hs": {"kt": 0.95, "R": 3.4, "armature": 0.0072,
                 "friction_base": 0.035, "friction_viscous": 0.028},
    "scs0009": {"kt": 0.19, "R": 7.5, "armature": 0.00031,
                "friction_base": 0.012, "friction_viscous": 0.009},
}
# Pendulum geometry, sized so each servo sees a real but safe gravity load.
BENCH = {
    "st3215hs": {"mass": 0.25, "arm_mass": 0.03, "length": 0.10, "vin": 11.1},
    "scs0009": {"mass": 0.03, "arm_mass": 0.008, "length": 0.05, "vin": 6.0},
}


def build(servo: str, model_name: str, truth: bool):
    model = models[model_name]()
    model.set_actuator(actuators[servo]())
    if truth:
        params = model.get_parameters()
        for k, v in TRUTH[servo].items():
            if k in params:
                params[k].value = v
    return model


def synth_log(servo: str, model, traj_name: str, kp: int, dt: float) -> dict:
    """Roll the truth model through a trajectory and emit it as a processed log."""
    traj = trajectories[traj_name]
    bench = BENCH[servo]
    n = int(traj.duration / dt)
    entries = []
    for i in range(n):
        t = i * dt
        goal, torque_enable = traj(t)
        entries.append({
            "timestamp": t, "goal_position": float(goal),
            "torque_enable": bool(torque_enable),
            "position": 0.0, "speed": 0.0,
            "load": 0.0, "input_volts": bench["vin"], "temp": 25.0,
        })
    log = {**bench, "kp": kp, "motor": servo, "trajectory": traj_name,
           "dt": dt, "entries": entries}

    positions, velocities, _ = Simulator(model).rollout_log(log, simulate_control=True)
    for e, q, dq in zip(log["entries"], positions, velocities):
        e["position"], e["speed"] = float(q), float(dq)
    return log


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--servo", default="st3215hs", choices=sorted(TRUTH))
    ap.add_argument("--model", default="m1", help="m1 is quick; m6 is what the repo uses")
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--keep", help="keep the synthetic logs in this directory")
    ap.add_argument("--mass", type=float, help="override pendulum tip mass [kg]")
    ap.add_argument("--length", type=float, help="override arm length [m]")
    ap.add_argument("--arm-mass", type=float, help="override arm mass [kg]")
    args = ap.parse_args()

    # Overriding the geometry turns this into a bench-SIZING tool: try your
    # planned pendulum here and see whether the parameters come back before you
    # build it. Too light a load and kt/R stay degenerate.
    for key, val in (("mass", args.mass), ("length", args.length),
                     ("arm_mass", args.arm_mass)):
        if val is not None:
            BENCH[args.servo][key] = val
    b = BENCH[args.servo]
    spec = SPECS[args.servo]
    grav = (b["mass"] + b["arm_mass"] / 2) * 9.81 * b["length"]
    print(f"bench: {b['mass']*1000:.0f} g at {b['length']*100:.0f} cm "
          f"-> {grav:.4f} N.m horizontal "
          f"({100*grav/spec.torque_at_nominal_nm:.1f}% of stall at {b['vin']} V)")

    truth_model = build(args.servo, args.model, truth=True)
    print(f"truth parameters ({args.servo}, {args.model}):")
    for k, v in TRUTH[args.servo].items():
        print(f"    {k:18s} {v}")

    tmp = Path(args.keep) if args.keep else Path(tempfile.mkdtemp(prefix="bench_selftest_"))
    logdir = tmp / "processed"
    logdir.mkdir(parents=True, exist_ok=True)

    # Two kp values and several trajectories: gravity drops excite friction,
    # the sinusoids excite the velocity terms.
    n = 0
    for traj_name in ("lift_and_drop", "sin_time_square", "sin_sin"):
        for kp in (8, 32):
            truth_model.reset()
            log = synth_log(args.servo, truth_model, traj_name, kp, args.dt)
            (logdir / f"{traj_name}_kp{kp}.json").write_text(json.dumps(log))
            n += 1
    print(f"\nwrote {n} synthetic logs -> {logdir}")

    out = tmp / "params.json"
    rc = subprocess.run(
        [sys.executable, str(REPO / "scripts/bench_fit.py"),
         "--servo", args.servo, "--logdir", str(logdir),
         "--model", args.model, "--trials", str(args.trials),
         "--output", str(out)],
        cwd=REPO,
    ).returncode
    if rc != 0:
        print("FAIL: bench_fit.py exited non-zero")
        return rc
    if not out.exists():
        print("FAIL: no params written")
        return 1

    fitted = json.loads(out.read_text())
    print(f"\n{'parameter':<20}{'truth':>12}{'fitted':>12}{'rel err':>10}")
    print("-" * 54)
    worst = 0.0
    for k, v in TRUTH[args.servo].items():
        if k not in fitted:
            continue
        f = fitted[k]
        rel = abs(f - v) / max(abs(v), 1e-12)
        worst = max(worst, rel)
        print(f"{k:<20}{v:12.5g}{f:12.5g}{rel*100:9.1f}%")

    # The metric that actually decides whether a model is usable: how far the
    # fitted model drifts from the recording. Parameters trade off against each
    # other, so a big relative error on one of them is not by itself a bad fit.
    from bam.model import load_model

    fit_model = load_model(json_file=str(out))
    errs = []
    for f in sorted(logdir.glob("*.json")):
        log = json.loads(f.read_text())
        log.setdefault("arm_mass", 0.0)
        pos, _, _ = Simulator(fit_model).rollout_log(log, simulate_control=True)
        truth_pos = [e["position"] for e in log["entries"]]
        errs.append(sum(abs(a - b) for a, b in zip(pos, truth_pos)) / len(truth_pos))
    mean_err, worst_err = sum(errs) / len(errs), max(errs)
    print("\nrollout error vs the synthetic recordings:")
    print(f"    mean |dq|  {mean_err:.5f} rad  ({mean_err*57.2958:.2f} deg)")
    print(f"    worst log  {worst_err:.5f} rad  ({worst_err*57.2958:.2f} deg)")

    ok = mean_err < 0.05
    print(f"\n{'PASS' if ok else 'POOR FIT'}: pipeline ran end to end"
          + ("" if ok else " but the fit did not converge -- raise --trials"))
    print(f"fitted file: {out}")
    print("Expect worse on real data: this is noise-free and generated by the")
    print("same model being fitted, so it is a best case, not a target.")
    if args.keep:
        print(f"synthetic logs kept in {logdir}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

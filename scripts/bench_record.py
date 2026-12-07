#!/usr/bin/env python
"""Record a BAM identification trajectory from an ST3215-HS or SCS0009 on the pendulum bench.

Writes logs in the schema ``python -m bam.process`` expects. Built on rustypot
(already a dependency, and what the real robot's runtime speaks) rather than
BAM's own feetech recorder, which needs pypot and hardcodes the port and id.

Check the wiring first -- this reads only, and moves nothing:

    uv run scripts/bench_record.py --servo st3215hs --port /dev/ttyACM0 --probe

Then record. Repeat per trajectory, and record at TWO kp values so the fit has a
held-out validation set (``--validation_kp`` in bam.fit):

    uv run scripts/bench_record.py --servo st3215hs --port /dev/ttyACM0 \
        --mass 0.2 --length 0.1 --arm-mass 0.02 --vin 11.1 --kp 32 \
        --trajectory lift_and_drop --logdir data/st3215hs

See docs/bam_bench.md for the bench build and the full matrix.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bam.trajectory import trajectories  # noqa: E402

from mjlab_microduck.robot.servo_specs import SCS0009, ST3215_HS  # noqa: E402

SERVOS = {"st3215hs": ST3215_HS, "scs0009": SCS0009}
CONTROLLER = {"st3215hs": "Sts3215PyController", "scs0009": "Scs0009PyController"}


def connect(servo: str, port: str, baud: int, timeout: float):
    import rustypot

    ctrl = getattr(rustypot, CONTROLLER[servo])
    return ctrl(port, baud, timeout)


def _try(fn, *a):
    """Call an optional rustypot register; return None if the servo lacks it."""
    try:
        return fn(*a)
    except Exception:
        return None


# Abort above this. Only meaningful when the servo actually reports temperature.
TEMP_ABORT_C = 65.0


def _temp_reading(io, sid: int) -> float | None:
    """Servo temperature in C, or None when the servo does not report one.

    Both families DO have the register (ST and SC memory tables, address 63,
    read-only Celsius), so None means something is wrong: wrong firmware, bad
    wiring, or a clone. A servo that answers with nothing, or with a
    constant 0, must never be mistaken for a cold one: this bench deliberately
    holds servos near stall for minutes at a time, and that is exactly when a
    silently-dead thermal guard costs you a gearbox.
    """
    t = _try(io.read_present_temperature, sid)
    if t is None:
        return None
    t = float(t)
    # A real servo at room temperature reads ~20-30 C. 0 is the classic
    # "register does not exist" answer; >100 means the units are not Celsius.
    return t if 0.0 < t < 100.0 else None


def read_state(io, sid: int, servo: str) -> dict:
    """One sample, in BAM's entry schema. Position/speed are radians and rad/s."""
    position = io.read_present_position(sid)
    speed = io.read_present_speed(sid)
    volts = _try(io.read_present_voltage, sid)
    load = _try(io.read_present_load, sid)
    temp = _temp_reading(io, sid)
    return {
        "position": float(position),
        "speed": float(speed),
        "load": float(load) if load is not None else 0.0,
        "input_volts": float(volts) if volts is not None else 0.0,
        "temp": float(temp) if temp is not None else 0.0,
    }


def probe(io, sid: int, servo: str) -> int:
    """Read-only wiring and units check. Moves nothing."""
    spec = SERVOS[servo]
    print(f"ping id={sid}: {_try(io.ping, sid)}")
    raw = _try(io.read_raw_present_position, sid)
    st = read_state(io, sid, servo)
    print(f"  present_position : {st['position']:.4f}   (raw {raw})")
    print(f"  present_speed    : {st['speed']:.4f}")
    print(f"  input_volts      : {st['input_volts']:.2f} V")
    temp_c = _temp_reading(io, sid)
    print(f"  temp             : "
          + (f"{temp_c:.0f} C" if temp_c is not None
             else "NOT ANSWERING  <-- addr 63 should answer; check wiring/firmware"))
    print(f"  p_coefficient    : {_try(io.read_p_coefficient, sid)}")
    print(f"  d_coefficient    : {_try(io.read_d_coefficient, sid)}")
    print(f"  torque_enable    : {_try(io.read_torque_enable, sid)}")
    print()
    print("CONFIRM BEFORE RECORDING:")
    print(f"  * present_position must be RADIANS. If it reads like raw steps")
    print(f"    (0..{spec.encoder_steps}) or degrees, this rustypot build is not")
    print(f"    converting and the recorder needs a scale factor.")
    print(f"  * input_volts must match the rail you intend ({servo} wants "
          f"{spec.voltage_min}-{spec.voltage_max} V).")
    print(f"  * the arm must hang FREELY and be able to swing through the whole")
    print(f"    trajectory without hitting anything.")
    if temp_c is None:
        print(f"  * address 63 is NOT answering, so the {TEMP_ABORT_C:.0f} C software abort")
        print(f"    cannot protect this servo. BOTH families should report it, so")
        print(f"    check the rail, the bus wiring and the firmware before recording.")
        print(f"    --no-temp-sensor records anyway, with you as the protection.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--servo", required=True, choices=sorted(SERVOS))
    ap.add_argument("--port", required=True, help="e.g. /dev/ttyACM0, /dev/ttyUSB0")
    ap.add_argument("--id", type=int, default=1)
    ap.add_argument("--baud", type=int, default=1_000_000)
    ap.add_argument("--timeout", type=float, default=0.02)
    ap.add_argument("--probe", action="store_true", help="read-only check, then exit")

    ap.add_argument("--mass", type=float, help="pendulum tip mass [kg]")
    ap.add_argument("--arm-mass", type=float, default=0.0, help="arm mass [kg]")
    ap.add_argument("--length", type=float, help="axis to tip mass [m]")
    ap.add_argument("--vin", type=float, help="supply voltage [V]")
    ap.add_argument("--kp", type=int, default=32, help="firmware P coefficient")
    ap.add_argument("--trajectory", default="lift_and_drop", choices=sorted(trajectories))
    ap.add_argument("--logdir", help="output directory")
    ap.add_argument("--rate", type=float, default=100.0, help="target sample rate [Hz]")
    ap.add_argument("--no-temp-sensor", action="store_true",
                    help="record a servo whose temperature register does not answer. "
                         "Both families should report it, so prefer fixing the cause. "
                         "You take over thermal protection with an IR thermometer.")
    args = ap.parse_args()

    spec = SERVOS[args.servo]
    io = connect(args.servo, args.port, args.baud, args.timeout)

    if args.probe:
        return probe(io, args.id, args.servo)

    missing = [f"--{k}" for k in ("mass", "length", "vin", "logdir")
               if getattr(args, k) is None]
    if missing:
        ap.error("recording needs " + ", ".join(missing))

    if not (spec.voltage_min <= args.vin <= spec.voltage_max):
        ap.error(f"--vin {args.vin} is outside the {args.servo} range "
                 f"{spec.voltage_min}-{spec.voltage_max} V")

    measured = read_state(io, args.id, args.servo)["input_volts"]
    if measured and abs(measured - args.vin) > 0.5:
        print(f"WARNING: servo reports {measured:.2f} V but --vin is {args.vin:.2f} V.")
        print("         The fit uses --vin, so a wrong value corrupts the model.")
        if input("         continue? [y/N] ").strip().lower() != "y":
            return 1

    # The guard below compares against entry["temp"], which falls back to 0.0
    # when the register is absent -- so it would silently never fire. Decide
    # here, once, whether there is a thermal cutout at all.
    temp_c = _temp_reading(io, args.id)
    temp_ok = temp_c is not None
    if temp_ok:
        print(f"thermal guard: ARMED (now {temp_c:.0f} C, abort at {TEMP_ABORT_C:.0f} C)")
        if temp_c > TEMP_ABORT_C - 15.0:
            print(f"WARNING: already {temp_c:.0f} C before starting -- let it cool first.")
    elif not args.no_temp_sensor:
        ap.error(
            f"{args.servo} id={args.id} is not answering the temperature register, "
            f"so the {TEMP_ABORT_C:.0f} C abort cannot fire and this run would have "
            "NO thermal protection. Both ST and SC servos expose it at address 63, "
            "so this is a FAULT, not a feature: check the rail, the bus wiring and "
            "the firmware first. Pass --no-temp-sensor to record anyway, and watch "
            "the case with an IR thermometer -- stop at 60 C."
        )
    else:
        print("thermal guard: DISABLED -- the temperature register is not answering.")
        print("  Watch the case with an IR thermometer and stop by hand at 60 C.")
        print("  Let it cool to room temperature between runs: friction drifts with")
        print("  temperature, so a hot servo fits parameters that no longer")
        print("  describe the cold one the policy will meet.")

    traj = trajectories[args.trajectory]
    half_travel = math.radians(spec.travel_deg) / 2.0

    # Position mode (STS only -- the SCS0009 has no mode register) and gains.
    _try(io.write_mode, args.id, 0)
    _try(io.write_p_coefficient, args.id, args.kp)
    _try(io.write_d_coefficient, args.id, 0)

    log = {
        "mass": args.mass,
        "arm_mass": args.arm_mass,
        "length": args.length,
        "kp": args.kp,
        "vin": args.vin,
        "motor": args.servo,
        "trajectory": args.trajectory,
        "entries": [],
    }

    print(f"recording {args.trajectory} ({traj.duration:.1f} s) "
          f"on {args.servo} id={args.id} at kp={args.kp}, vin={args.vin} V")
    period = 1.0 / args.rate
    torque_enable = None
    start = time.time()
    try:
        while (t := time.time() - start) < traj.duration:
            goal, want_torque = traj(t)
            if want_torque != torque_enable:
                (io.write_torque_enable(args.id, 1) if want_torque
                 else io.write_torque_enable(args.id, 0))
                torque_enable = want_torque
            if want_torque:
                io.write_goal_position(args.id, max(-half_travel, min(half_travel, goal)))

            t0 = time.time() - start
            entry = read_state(io, args.id, args.servo)
            t1 = time.time() - start
            entry["timestamp"] = (t0 + t1) / 2.0
            entry["goal_position"] = float(goal)
            entry["torque_enable"] = bool(want_torque)
            log["entries"].append(entry)

            if temp_ok and entry["temp"] > TEMP_ABORT_C:
                print(f"\nABORT: {entry['temp']:.0f} C -- let it cool.")
                break
            time.sleep(max(0.0, period - (time.time() - start - t1)))
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        _try(io.write_torque_enable, args.id, 0)

    n = len(log["entries"])
    if n < 10:
        print(f"only {n} samples -- not saving")
        return 1
    span = log["entries"][-1]["timestamp"] - log["entries"][0]["timestamp"]
    out = Path(args.logdir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out / f"{args.servo}_{args.trajectory}_kp{args.kp}_{stamp}.json"
    path.write_text(json.dumps(log))
    print(f"{n} samples over {span:.1f} s ({n/max(span,1e-9):.0f} Hz) -> {path}")
    if not temp_ok:
        print("Check the case temperature now, and let it return to room "
              "temperature before the next run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

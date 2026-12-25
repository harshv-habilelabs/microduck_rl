"""Get up from lying face down, by replaying key poses you set by hand.

Needs stand.py, st3215.py and robot_pose.json in the same folder; uses them as they are.
Writes only getup_poses.json and getup_trace.json.

  python3 getup.py record --port /dev/ttyS3            save the legs' current position as
                                                       the next key pose (torque is NOT
                                                       touched: pose the legs by hand)
  python3 getup.py trace  --port /dev/ttyS3            record the legs and IMU for a while
                                                       as you move it by hand (no torque)
  python3 getup.py pick   --at 3.5,6.0                 add the trace moments at these
                                                       seconds as the next key poses
  python3 getup.py list                                show the saved key poses
  python3 getup.py drop --index N                      delete key pose N
  python3 getup.py play   --port /dev/ttyS3 --air      held in the AIR: watch the motion
  python3 getup.py play   --port /dev/ttyS3            lying face down on the table

Key pose 0 is how the robot lies after a fall. play checks with the IMU that the robot is
lying like that, then moves through poses 1, 2, ... and finally to the walking stance
gait.py uses (--com, default 8 mm), so gait.py can start right after.
  --upto N     stop after key pose N (build the sequence up one pose at a time)
  --seq LIST   play exactly these instead, e.g. stance,1  (stance = walking stance)
  --hold-from STEP  from this step on, the IMU steers the hips to keep the body upright
  --seconds S  time for each move (slower is safer)
  --seq 1,2,3,4,5,6@0.4,7   a step written N@S takes S seconds; under 0.8 s = full speed
  --catch right   from the first fast step on, if it tips forward (--catch-pitch,
               --catch-rate) step forward with that leg at full speed, then stand up
               (--step-hip/--step-lift/--step-reach, --rise; with --air it always steps)
"""
import argparse
import json
import math
import time
from pathlib import Path

import stand
from st3215 import ST3215, ADDR_TORQUE

POSES = Path(__file__).with_name("getup_poses.json")
TRACE = Path(__file__).with_name("getup_trace.json")
STOP = Path("/tmp/getup_stop")   # trace ends when this file appears
MATCH_DEG = 35          # lying must be within this of the recorded lying position


def load_poses():
    return json.loads(POSES.read_text())["poses"] if POSES.exists() else []


def save_poses(poses):
    POSES.write_text(json.dumps({"poses": poses}, indent=2))


def leg_ids():
    return sorted(stand.target_pose(stand.load()))


def tilt_of(accel):
    """Pitch (+ forward) and roll (+ to its left) of a gravity reading, in degrees."""
    axes = stand.load().get("imu")
    if not axes:
        return None
    up, fwd = axes["up"], axes["fwd"]
    side = stand.cross(up, fwd)
    u = stand.dot(accel, up)
    return (math.degrees(math.atan2(stand.dot(accel, fwd), u)),
            math.degrees(math.atan2(stand.dot(accel, side), u)))


def angle_between(a, b):
    a, b = stand.norm(a), stand.norm(b)
    return math.degrees(math.acos(max(-1.0, min(1.0, stand.dot(a, b)))))


def read_imu(bus):
    try:
        return stand.MPU6050(bus).average(150)[0]
    except Exception as e:
        print(f"IMU not read: {e}")
        return None


def describe(accel):
    t = tilt_of(accel) if accel else None
    return f"pitch {t[0]:+6.1f}  roll {t[1]:+6.1f}" if t else "no IMU reading"


# ---------------------------------------------------------------- modes
def mode_record(args):
    ids = leg_ids()
    poses = load_poses()
    with ST3215(args.port) as bot:
        on = [i for i in ids if (bot.read(i, ADDR_TORQUE, 1) or [0])[0]]
        if on:
            raise SystemExit(f"Torque is ON for servos {on}. Release it first; nothing saved.")
        servos = {str(i): stand.read_pos(bot, i) for i in ids}
    accel = read_imu(args.i2c_bus)
    poses.append({"name": args.name or f"pose {len(poses)}", "servos": servos, "accel": accel})
    save_poses(poses)
    print(f"Saved key pose {len(poses) - 1} ({poses[-1]['name']}): {describe(accel)}")
    stand_pose = stand.target_pose(stand.load())
    print("  degrees from the standing pose: " + "  ".join(
        f"{i}:{(servos[str(i)] - stand_pose[i]) / stand.STEPS_PER_DEG:+.0f}" for i in ids))


def mode_trace(args):
    ids = leg_ids()
    stand_pose = stand.target_pose(stand.load())
    try:
        imu = stand.MPU6050(args.i2c_bus)
    except Exception as e:
        imu = None
        print(f"IMU not read: {e}")
    rows = []
    with ST3215(args.port) as bot:
        on = [i for i in ids if (bot.read(i, ADDR_TORQUE, 1) or [0])[0]]
        if on:
            raise SystemExit(f"Torque is ON for servos {on}. Release it first; nothing saved.")
        STOP.unlink(missing_ok=True)
        for n in range(int(args.countdown), 0, -1):
            print(f"starting in {n}...", flush=True)
            time.sleep(1)
        print(f"RECORDING (up to {args.duration:.0f} s, or until {STOP} appears): move it now",
              flush=True)
        start = time.monotonic()
        while (t := time.monotonic() - start) < args.duration and not STOP.exists():
            servos = {}
            for i in ids:
                p = bot.position(i)
                if p is not None:
                    servos[str(i)] = p
            accel = imu.average(3)[0] if imu else None
            rows.append({"t": round(t, 2), "servos": servos, "accel": accel})
    STOP.unlink(missing_ok=True)
    print("done.")
    if TRACE.exists():                   # keep the previous trace one step back
        TRACE.replace(TRACE.with_name("getup_trace_prev.json"))
    TRACE.write_text(json.dumps({"rows": rows}))
    print(f"Saved {len(rows)} samples to {TRACE.name}. Degrees from standing:")
    print("    t   pitch   roll | " + " ".join(f"{i:>5d}" for i in ids))
    for r in rows:
        tl = tilt_of(r["accel"]) if r["accel"] else None
        body = f"{tl[0]:+6.1f} {tl[1]:+6.1f}" if tl else "     -      -"
        print(f"{r['t']:5.2f} {body} | " + " ".join(
            f"{(r['servos'][str(i)] - stand_pose[i]) / stand.STEPS_PER_DEG:+5.0f}"
            if str(i) in r["servos"] else "    ?" for i in ids))


def mode_pick(args):
    rows = json.loads(TRACE.read_text())["rows"] if TRACE.exists() else []
    if not rows:
        raise SystemExit("No trace recorded yet.")
    ids = [str(i) for i in leg_ids()]
    poses = load_poses()
    for at in (float(x) for x in args.at.split(",")):
        r = min(rows, key=lambda row: abs(row["t"] - at))
        if any(i not in r["servos"] for i in ids):
            raise SystemExit(f"The sample at {r['t']} s is missing a servo; pick another time.")
        poses.append({"name": f"trace {r['t']:.1f}s", "servos": r["servos"],
                      "accel": r["accel"]})
        print(f"Key pose {len(poses) - 1} from t={r['t']:.2f} s: {describe(r['accel'])}")
    save_poses(poses)


def mode_list(args):
    poses = load_poses()
    if not poses:
        print("No key poses saved yet.")
    stand_pose = stand.target_pose(stand.load())
    for n, p in enumerate(poses):
        print(f"{n}: {p['name']:12s} {describe(p['accel'])}")
        print("   degrees from standing: " + "  ".join(
            f"{i}:{(v - stand_pose[int(i)]) / stand.STEPS_PER_DEG:+.0f}"
            for i, v in sorted(p["servos"].items(), key=lambda kv: int(kv[0]))))


def mode_drop(args):
    poses = load_poses()
    if not 0 <= args.index < len(poses):
        raise SystemExit(f"No key pose {args.index}.")
    gone = poses.pop(args.index)
    save_poses(poses)
    print(f"Deleted key pose {args.index} ({gone['name']}). {len(poses)} left.")


def report(bot, ids, target):
    """Print each servo's load, temperature and how far it is from its goal.
    Returns (id, temp) if a servo is hot on two readings in a row, else None."""
    hot, parts = None, []
    for sid in ids:
        s = bot.status(sid)
        if not s:
            parts.append(f"{sid}: no reply")
            continue
        if s["temp"] >= 60:
            time.sleep(0.02)
            s2 = bot.status(sid)
            if s2 and s2["temp"] >= 60:
                hot = (sid, s2["temp"])
        miss = (target[sid] - s["pos"]) / stand.STEPS_PER_DEG
        load = signed_load(s["load"])    # ST3215: bit 10 is the direction, 0-1000 = 0-100%
        parts.append(f"{sid}: load {load / 10:+4.0f}% {s['temp']}C miss {miss:+.0f}deg")
    for k in range(0, len(parts), 5):
        print("     " + " | ".join(parts[k:k + 5]))
    return hot


def signed_load(raw):
    return -(raw - 1024) if raw >= 1024 else raw     # bit 10 = direction


def falling(tilt, catch):
    """True if the body is tipping forward too far or too fast (catch settings)."""
    pitch, rate = tilt.pitch, tilt.rate
    return pitch > catch["pitch"] or (pitch > catch["pitch"] - 20 and rate > catch["rate"])


def leg_move(pose, side, hip=0.0, knee=0.0):
    """pose with one leg's hip pitch (+ = leg forward) and knee (+ = more bent) changed
    by these degrees; the ankle follows (-(hip + knee)) so the sole keeps its angle,
    the same rule gait.py's leg_angles() uses."""
    from walk import ANKLE, HIP_PITCH, KNEE_BEND
    out = dict(pose)
    for joint, deg in ((HIP_PITCH, hip), (KNEE_BEND, knee), (ANKLE, -(hip + knee))):
        sid, sign = joint[side]
        out[sid] = int(max(0, min(4095, round(out[sid] + sign * deg * stand.STEPS_PER_DEG))))
    return out


def spread(pose, deg):
    """pose with both legs swung outward by deg at the hip roll (servo 5 left, 1 right).
    walk.HIP_ROLL + = foot toward the robot's right: left leg -deg, right leg +deg."""
    from walk import HIP_ROLL
    out = dict(pose)
    for side, d in (("left", -deg), ("right", deg)):
        sid, sign = HIP_ROLL[side]
        out[sid] = int(max(0, min(4095, round(out[sid] + sign * d * stand.STEPS_PER_DEG))))
    return out


def catch_step(bot, ids, start, args, tilt, stance):
    """Falling forward: lift the --catch leg, swing it forward and put it down, all at
    full speed, then rise into the walking stance. Prints the body pitch at each stage."""
    side = args.catch
    wide = spread(start, args.step_spread)          # legs apart first: they collide otherwise
    lift = leg_move(wide, side, hip=args.step_hip / 2, knee=args.step_lift)
    place = leg_move(wide, side, hip=args.step_hip, knee=-args.step_reach)

    def go(goal, seconds, label):
        if args.step_seconds:            # slow check of the step: smooth move, then report
            ramp_watch(bot, {i: goal[i] for i in ids}, args.step_seconds, None, tilt=tilt)
            report(bot, ids, goal)
            print(f"   {label}")
            return
        bot.sync_move({i: goal[i] for i in ids}, speed=0, acc=0)
        end, top = time.monotonic() + seconds, -999.0
        while time.monotonic() < end:
            if tilt:
                top = max(top, tilt.update()[0])
            time.sleep(0.005)
        print(f"   {label}" + (f": pitch now {tilt.pitch:+.0f} (max {top:+.0f}),"
                               f" roll {tilt.roll:+.0f}" if tilt else ""))

    print(f"-> CATCH STEP with the {side} leg: hip +{args.step_hip:g}, lift {args.step_lift:g},"
          f" reach {args.step_reach:g}, legs {args.step_spread:g} deg outward")
    go(lift, 0.10, "foot up")
    go(place, 0.15, "foot down ahead")
    go(place, 0.30, "landed")
    if tilt and tilt.pitch > 70:
        print("   still fell forward (pitch past 70): not standing up. Pick it up.")
        return
    print(f"-> standing up into the walking stance (com {args.com:g} mm), {args.rise:g} s")
    ramp_watch(bot, {i: stance[i] for i in ids}, args.rise, None, tilt=tilt)


def ramp_watch(bot, target, seconds, imu, hold=None, tilt=None, catch=None, settle=0.0):
    """stand.ramp, but while moving it reads the body pitch/roll and, one servo per
    tick, the loads. Prints the pitch range and each servo's peak load.
    hold = (pitch_target, kp, settle_s): steer both hip pitch servos so the body stays at
    pitch_target (hip + = leg forward = body tilts forward), during the move and for
    settle_s after it. Stops steering if the body is past 70 deg (it has fallen).
    Moves shorter than 0.8 s run the servos at full speed and skip the load readings.
    tilt + catch: watch the gyro-filtered pitch during the move and for `settle` s after;
    return the goal sent at that moment (move unfinished) if falling() says it is tipping
    forward, else None."""
    from walk import HIP_PITCH
    ids = sorted(target)
    start = stand.hold_here(bot, ids)
    fast = seconds < 0.8
    speed = 0 if fast else 1500          # 0 = no speed limit on the ST3215
    pitches, rolls, peak, corrs = [], [], {}, []
    pf, corr, top_rate = None, 0.0, 0.0
    t0, k = time.monotonic(), 0
    total = seconds + (hold[2] if hold else 0.0) + settle
    while (t := time.monotonic() - t0) < total:
        if STOP.exists():                # stop request: hold where the legs are now
            STOP.unlink(missing_ok=True)
            stand.hold_here(bot, ids)
            raise KeyboardInterrupt
        s = 0.5 - 0.5 * math.cos(math.pi * min(t / seconds, 1.0))
        goal = {i: start[i] + (target[i] - start[i]) * s for i in ids}
        if tilt:
            p, r, rate = tilt.update()
            pitches.append(p)
            rolls.append(r)
            top_rate = max(top_rate, rate)
            if catch and falling(tilt, catch):
                print(f"     FALLING FORWARD at t={t:.2f} s: pitch {p:+.0f},"
                      f" tipping {rate:+.0f} deg/s")
                return goal                  # where the legs were sent: the step starts here
        elif imu:
            tl = tilt_of(imu.read()[0])
            if tl:
                pitches.append(tl[0])
                rolls.append(tl[1])
                pf = tl[0] if pf is None else pf + 0.3 * (tl[0] - pf)
        if hold and pf is not None:
            if abs(pf) > 70:
                if corr:
                    print(f"     body at {pf:+.0f} deg: fallen, steering stopped")
                hold, corr = None, 0.0
            else:
                corr = max(-40.0, min(40.0, hold[1] * (hold[0] - pf)))
                corrs.append(corr)
                for side in ("left", "right"):
                    sid, sign = HIP_PITCH[side]
                    goal[sid] += sign * corr * stand.STEPS_PER_DEG
        bot.sync_move({i: int(max(0, min(4095, round(goal[i])))) for i in ids},
                      speed=speed, acc=0)
        if not fast:
            sid = ids[k % len(ids)]
            k += 1
            st = bot.status(sid)
            if st:
                load = signed_load(st["load"]) / 10
                if abs(load) > abs(peak.get(sid, 0)):
                    peak[sid] = load
        time.sleep(0.005)
    if pitches:
        print(f"     body pitch {pitches[0]:+.0f} -> {pitches[-1]:+.0f}"
              f" (range {min(pitches):+.0f}..{max(pitches):+.0f}),"
              f" roll range {min(rolls):+.0f}..{max(rolls):+.0f}"
              + (f", fastest forward tip {top_rate:+.0f} deg/s" if tilt else ""))
    if corrs:
        print(f"     upright hold: hip correction {min(corrs):+.0f}..{max(corrs):+.0f} deg,"
              f" last {corrs[-1]:+.0f}")
    if peak:
        print("     peak load during move: " + "  ".join(
            f"{i}:{peak[i]:+.0f}%" for i in ids if i in peak))
    return None


def mode_play(args):
    import signal                        # started in the background, Ctrl+C is ignored:
    signal.signal(signal.SIGINT, signal.default_int_handler)   # make `pkill -INT` stop it
    STOP.unlink(missing_ok=True)
    poses = load_poses()
    if len(poses) < 2:
        raise SystemExit("Record the lying pose (0) and at least one more key pose first.")
    last = len(poses) - 1 if args.upto is None else min(args.upto, len(poses) - 1)
    stand_pose = stand.target_pose(stand.load())
    if not args.air:
        now = read_imu(args.i2c_bus)
        ref = poses[0]["accel"]
        if now is None or ref is None:
            raise SystemExit("Need the IMU to check how it is lying. Nothing moved.")
        off = angle_between(now, ref)
        print(f"Now: {describe(now)}   recorded lying: {describe(ref)}   ({off:.0f} deg apart)")
        if off > MATCH_DEG:
            raise SystemExit("It is not lying the way pose 0 was recorded. Nothing moved.")
    import gait                          # same walking stance gait.py starts from
    walk_stance = gait.standing(stand_pose, gait.load_settings(), args.com)
    stance_step = (f"walking stance (com {args.com:g} mm)", walk_stance)

    def key(n):
        return (f"key pose {n} ({poses[n]['name']})",
                {int(i): v for i, v in poses[n]["servos"].items()})

    times = {}                           # plan step -> its own move time ("6@0.4")
    if args.seq:                         # e.g. "stance,1": exactly these, in this order
        plan, labels = [], []
        for item in args.seq.split(","):
            item = item.strip()
            if "@" in item:
                item, secs = item.split("@", 1)
                try:
                    secs = float(secs)
                except ValueError:
                    raise SystemExit(f"--seq: '{item}@{secs}' needs a number after @.")
                if not 0.25 <= secs <= 8:
                    raise SystemExit(f"--seq: time for '{item}' must be 0.25 to 8 s.")
                times[len(plan)] = secs
            if item == "stance":
                plan.append(stance_step)
            elif item.isdigit() and int(item) < len(poses):
                plan.append(key(int(item)))
            else:
                raise SystemExit(f"--seq: '{item}' is not 'stance' or a saved key pose.")
            labels.append(item)
    else:
        plan = [key(n) for n in range(1, last + 1)]
        labels = [str(n) for n in range(1, last + 1)]
        if last == len(poses) - 1:
            plan.append(stance_step)
            labels.append("stance")
    hold_at = None
    if args.hold_from:
        if args.air:
            raise SystemExit("--hold-from needs the IMU: not with --air.")
        if args.hold_from not in labels:
            raise SystemExit(f"--hold-from {args.hold_from} is not in the plan {labels}.")
        hold_at = labels.index(args.hold_from)
        print(f"Upright hold from step '{args.hold_from}': body pitch {args.hold_pitch:+g},"
              f" kp {args.hold_kp:g}, settle {args.hold_settle:g} s")
    watch_from = None
    if args.catch:
        if hold_at is not None:
            raise SystemExit("--catch and --hold-from cannot be used together.")
        fast_steps = sorted(n for n in times if times[n] < 0.8)
        if fast_steps:
            watch_from = fast_steps[0]
        elif args.air:                   # slow AIR check: step after the last pose
            watch_from = len(plan) - 1
        else:                            # lying face down is pitch ~+80: never watch from start
            raise SystemExit("--catch needs a fast step in --seq (e.g. 6@0.4): it watches "
                             "from the throw on.")
        if args.air:
            print(f"Catch (AIR test): right after step {labels[watch_from]}, do the {args.catch}"
                  " catch step anyway, then the stance")
        else:
            print(f"Catch: from step {labels[watch_from]} on, if pitch > {args.catch_pitch:g}"
                  f" (or > {args.catch_pitch - 20:g} and tipping > {args.catch_rate:g} deg/s),"
                  f" step forward with the {args.catch} leg, then stand up")
    print("Plan: " + " -> ".join(
        name + (f" in {times[n]:g} s" if n in times else "") for n, (name, _) in enumerate(plan))
        + f"; others {args.seconds:.1f} s each")

    ids = sorted(stand_pose)
    with ST3215(args.port) as bot:
        try:
            ask = (lambda msg: None) if args.go else input
            ask("Hold the robot (in the air with --air, else lying face down), press Enter...")
            imu, tilt, catch = None, None, None
            if not args.air:
                try:
                    imu = stand.MPU6050(args.i2c_bus)
                except Exception as e:
                    print(f"IMU not read during moves: {e}")
            if args.catch and not args.air:
                if not imu:
                    raise SystemExit("--catch needs the IMU, which did not answer. Nothing moved.")
                import gait
                tilt = gait.Tilt(imu, stand.need(stand.load(), "imu", "imu"), 0.3)
                print(f"lying now: pitch {tilt.pitch:+.0f}  roll {tilt.roll:+.0f}")
                catch = {"pitch": args.catch_pitch, "rate": args.catch_rate}
            for n, (name, target) in enumerate(plan):
                print(f"-> {name}" + (f"  (FAST, {times[n]:g} s)" if n in times and times[n] < 0.8
                                      else ""))
                hold = None
                if hold_at is not None and n >= hold_at and imu:
                    hold = (args.hold_pitch, args.hold_kp, args.hold_settle)
                watching = catch if watch_from is not None and n >= watch_from else None
                fell = ramp_watch(bot, {i: target[i] for i in ids}, times.get(n, args.seconds),
                                  imu, hold, tilt, watching,
                                  settle=args.catch_watch if watching else 0.0)
                if fell is None and args.air and args.catch and n == watch_from:
                    fell = {i: target[i] for i in ids}      # AIR test: step from here anyway
                if fell is not None:
                    catch_step(bot, ids, fell, args, tilt, walk_stance)
                    print("Stopped the sequence after the catch step.")
                    break
                time.sleep(args.pause)
                hot = report(bot, ids, target)
                if hot:
                    print(f"Servo {hot[0]} is at {hot[1]} C: stopping here.")
                    break
            if not args.air:
                print(f"Finished at: {describe(read_imu(args.i2c_bus))}"
                      "  (pitch/roll near 0 = standing upright)")
        except KeyboardInterrupt:
            print("\nStopped (Ctrl+C).")
        finally:
            if args.keep_torque:
                print("Torque left ON: it holds its last pose. Release it later while holding it.")
            else:
                try:
                    input("HOLD THE ROBOT, then press Enter to release torque...")
                except (EOFError, KeyboardInterrupt):
                    pass
                for sid in ids:
                    bot.torque(sid, False)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("record", "trace", "pick", "list", "drop", "play"))
    ap.add_argument("--duration", type=float, default=12.0, help="trace length, seconds")
    ap.add_argument("--countdown", type=float, default=3, help="seconds before a trace starts")
    ap.add_argument("--at", help="trace times to keep as key poses, e.g. 3.5,6.0 (pick)")
    ap.add_argument("--port", default="/dev/ttyS3")
    ap.add_argument("--air", action="store_true")
    ap.add_argument("--name", help="label for a recorded key pose")
    ap.add_argument("--index", type=int, help="key pose to delete (drop)")
    ap.add_argument("--upto", type=int, help="stop after this key pose (play)")
    ap.add_argument("--seq", help="play exactly these, e.g. stance,1 (play)")
    ap.add_argument("--hold-from", help="from this step on (e.g. 6 or stance), steer the "
                    "hips with the IMU to keep the body upright (play)")
    ap.add_argument("--hold-pitch", type=float, default=10.0, help="upright target, deg")
    ap.add_argument("--hold-kp", type=float, default=0.8, help="hip deg per deg of error")
    ap.add_argument("--hold-settle", type=float, default=1.0, help="keep steering after "
                    "each held move, s")
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--pause", type=float, default=0.3)
    ap.add_argument("--com", type=float, default=8.0,
                    help="finish in gait.py's stance for this --com (mm)")
    ap.add_argument("--catch", choices=("left", "right"),
                    help="play: if it starts falling forward during/after the fast throw, step "
                    "forward with this leg at full speed, then stand up (--air: always do it "
                    "right after the throw, to watch it)")
    ap.add_argument("--step-hip", type=float, default=25.0,
                    help="catch step: swing leg forward this much at the hip (deg)")
    ap.add_argument("--step-lift", type=float, default=10.0,
                    help="catch step: extra knee bend to lift the foot (deg)")
    ap.add_argument("--step-reach", type=float, default=10.0,
                    help="catch step: knee straightens this much to put the foot down ahead (deg)")
    ap.add_argument("--step-spread", type=float, default=8.0,
                    help="catch step: both legs outward this much at the hip roll, servos 5/1 (deg)")
    ap.add_argument("--step-seconds", type=float, default=0.0,
                    help="catch step: 0 = full speed (real use); e.g. 3 = each part of the step "
                    "as a slow smooth move, with loads and misses printed (checking)")
    ap.add_argument("--rise", type=float, default=1.5,
                    help="catch step: seconds to stand up into the walking stance after it")
    ap.add_argument("--catch-pitch", type=float, default=55.0,
                    help="catch when body pitch passes this (deg, + = forward)")
    ap.add_argument("--catch-rate", type=float, default=150.0,
                    help="...or when within 20 deg of it and tipping faster than this (deg/s)")
    ap.add_argument("--catch-watch", type=float, default=1.0,
                    help="keep watching this long after each watched move (s)")
    ap.add_argument("--go", action="store_true", help="play: no Enter prompt before moving")
    ap.add_argument("--keep-torque", action="store_true",
                    help="play: leave the servos powered at the end")
    ap.add_argument("--i2c-bus", type=int, default=4)
    args = ap.parse_args()
    if not 0.8 <= args.seconds <= 8:
        ap.error("--seconds must be between 0.8 and 8")
    for name, lo, hi in (("step_hip", 0, 40), ("step_lift", 0, 35), ("step_reach", 0, 30),
                         ("rise", 0.8, 5), ("step_seconds", 0, 8), ("step_spread", 0, 20), ("catch_pitch", 20, 80), ("catch_watch", 0, 3)):
        if not lo <= getattr(args, name) <= hi:
            ap.error(f"--{name.replace('_', '-')} must be between {lo} and {hi}")
    {"record": mode_record, "trace": mode_trace, "pick": mode_pick, "list": mode_list,
     "drop": mode_drop, "play": mode_play}[args.mode](args)


if __name__ == "__main__":
    main()

"""Continuous periodic walking for the 10-servo duck.

Needs stand.py, walk.py, st3215.py and robot_pose.json in the same folder. They are used
as they are; this script writes nothing except the --log file.

  python3 gait.py bench  --port /dev/ttyS3          held in the AIR: bus and servo speed
  python3 gait.py run    --port /dev/ttyS3 --air    held in the AIR: watch the gait
  python3 gait.py run    --port /dev/ttyS3          on the table

Gait settings (run):
  --freq    full left+right cycles per second (1.0 = 2 steps/s)
  --roll    side-to-side hip swing, degrees
  --phase   how early the side swing leads the foot lift, fraction of a cycle
  --shift   side-to-side centre, + toward the robot's right
  --swing   fraction of the cycle each foot is in the air
  --lift    foot height, mm
  --stride  foot travel front to back, mm (0 = step in place, - = backward)
  --com     body position over the feet, mm (+ = forward). Tipping backward: raise it
"""
import argparse
import json
import math
import time
from collections import deque
from pathlib import Path

import stand
from st3215 import ST3215
from walk import ANKLE, HIP_PITCH, HIP_ROLL, KNEE_BEND   # same IDs and directions

SETTINGS = Path(__file__).with_name("gait_settings.json")

# Leg geometry used to turn millimetres into joint angles. Lengths are from the resized-leg
# design, angles are estimated from your photos. Measure yours and put the values in
# gait_settings.json to override them.
GEOMETRY = {
    "thigh_mm": 78.0,    # hip pitch axis to knee axis
    "shank_mm": 80.0,    # knee axis to ankle axis
    "thigh_deg": 35.0,   # standing: thigh angle from vertical (knee behind the hip)
    "shin_deg": 35.0,    # standing: shin angle from vertical (ankle ahead of the knee)
}

# Goal speed in steps/s. ST3215-HS tops out near 106 rpm (about 7200 steps/s).
# Sent explicitly so nothing depends on what "0" means in the servo's settings.
SPEED = 6800
ACC = 0                  # 0 = no acceleration ramp, so streamed targets are not delayed
RATE_HZ = 100
MAX_JOINT_DEG = 35       # never move a joint further than this from the standing pose


def load_settings():
    s = dict(GEOMETRY, com_mm=4.0)      # body 4 mm ahead of your standing pose
    if SETTINGS.exists():
        s.update(json.loads(SETTINGS.read_text()))
    return s


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def smooth(s):
    return 0.5 - 0.5 * math.cos(math.pi * clamp(s, 0.0, 1.0))


# ---------------------------------------------------------------- kinematics
def leg_angles(geo, x, up):
    """Move the foot x mm forward and 'up' mm from standing, sole staying parallel.
    Returns joint changes in degrees: (hip forward, knee bend, ankle toe-up)."""
    l1, l2 = geo["thigh_mm"], geo["shank_mm"]
    a0, b0 = math.radians(geo["thigh_deg"]), math.radians(geo["shin_deg"])
    tx = -l1 * math.sin(a0) + l2 * math.sin(b0) + x
    tz = l1 * math.cos(a0) + l2 * math.cos(b0) - up
    knee = math.acos(clamp((tx * tx + tz * tz - l1 * l1 - l2 * l2) / (2 * l1 * l2), -1, 1))
    a = math.atan2(l2 * math.sin(knee), l1 + l2 * math.cos(knee)) - math.atan2(tx, tz)
    da, db = math.degrees(a - a0), math.degrees(knee - a - b0)
    return -da, da + db, -db


def targets(pose, geo, roll, feet, ankle_fix):
    """roll: + = body leans right. feet: {side: (x_mm, up_mm)}.
    ankle_fix: {side: degrees}, + = toe down."""
    out = dict(pose)
    for side, (x, up) in feet.items():
        hip, knee, ankle = leg_angles(geo, x, up)
        for joint, deg in ((HIP_ROLL, roll), (HIP_PITCH, hip), (KNEE_BEND, knee),
                           (ANKLE, ankle - ankle_fix[side])):
            sid, sign = joint[side]
            deg = clamp(deg, -MAX_JOINT_DEG, MAX_JOINT_DEG)
            out[sid] = int(clamp(round(pose[sid] + sign * deg * stand.STEPS_PER_DEG), 0, 4095))
    return out


def standing(pose, geo, com):
    return targets(pose, geo, 0, {"left": (-com, 0), "right": (-com, 0)},
                   {"left": 0, "right": 0})


# ---------------------------------------------------------------- trajectory
def foot_path(phase, swing, stride, lift):
    """One leg over one cycle; it is in the air for 'swing' of the cycle, centred on
    phase 0.25. Returns (x_mm, up_mm). Position and velocity are continuous."""
    start = 0.25 - swing / 2
    end = start + swing
    if start <= phase < end:
        s = (phase - start) / swing
        m = -stride * swing / (1 - swing)      # leaves and lands at ground speed
        x = ((2 * s**3 - 3 * s**2 + 1) * (-stride / 2) + (s**3 - 2 * s**2 + s) * m
             + (-2 * s**3 + 3 * s**2) * (stride / 2) + (s**3 - s**2) * m)
        return x, lift * math.sin(math.pi * s) ** 2
    u = ((phase - end) % 1.0) / (1 - swing)    # on the ground, pushing back steadily
    return stride / 2 - stride * u, 0.0


def gait_at(t, a):
    """Side roll and foot positions at time t, including smooth start and stop."""
    period = 1.0 / a.freq
    cycle = t / period
    phase = cycle % 1.0
    stop = smooth(a.cycles - cycle)            # fade out over the last cycle
    rock = smooth(cycle) * stop                # side swing first,
    step = smooth(cycle - 0.5) * stop          # then foot lift,
    walk = smooth(cycle - 1.5) * stop          # then forward travel
    roll = rock * (a.shift + a.roll * math.sin(2 * math.pi * (phase + a.phase)))
    feet = {}
    for side, offset in (("left", 0.0), ("right", 0.5)):
        x, up = foot_path((phase + offset) % 1.0, a.swing, a.stride * walk, a.lift * step)
        feet[side] = (x - a.com, up)
    return roll, feet


# ---------------------------------------------------------------- IMU
class Tilt(stand.Tilt):
    """stand.Tilt with a longer filter: walking shakes the accelerometer."""

    def __init__(self, imu, axes, tau):
        super().__init__(imu, axes["up"], axes["fwd"])
        self.tau = tau
        self.t = time.monotonic()

    def update(self):
        accel, gyro = self.imu.read()
        gyro = [x - b for x, b in zip(gyro, self.bias)]
        now = time.monotonic()
        dt, self.t = now - self.t, now
        self.rate = stand.dot(gyro, stand.cross(self.fwd, self.up))
        roll_rate = stand.dot(gyro, stand.cross(self.side, self.up))
        ap, ar = self._accel_angles(accel)
        k = self.tau / (self.tau + dt)
        self.pitch = k * (self.pitch + self.rate * dt) + (1 - k) * ap
        self.roll = k * (self.roll + roll_rate * dt) + (1 - k) * ar
        return self.pitch, self.roll, self.rate


def watch(tilt, seconds):
    """Keep the filter running for a while; return the average and last pitch."""
    total, n, end = 0.0, 0, time.monotonic() + seconds
    while n == 0 or time.monotonic() < end:
        pitch = tilt.update()[0]
        total, n = total + pitch, n + 1
        time.sleep(0.01)
    return total / n, pitch


def still(tilt):
    """Pitch and roll of a motionless robot, averaged over about a second."""
    return tilt._accel_angles(tilt.imu.average(150)[0])


def span(values):
    return f"[{min(values):+5.1f} {max(values):+5.1f}]"


def print_cycle(number, rows):
    _, pitch, roll, ankle = zip(*rows)
    print(f"cycle {number:2d}: pitch avg {sum(pitch) / len(pitch):+5.1f} {span(pitch)}"
          f"  roll {span(roll)}  ankle {span(ankle)}")


def print_trace(rows):
    print("Last moments:")
    for t, pitch, roll, ankle in list(rows)[::-10][::-1]:
        print(f"  t={t:5.2f}  pitch {pitch:+5.1f}  roll {roll:+5.1f}  ankle {ankle:+5.1f}")


# ---------------------------------------------------------------- modes
def mode_bench(bot, pose, geo, args):
    input("Hold the robot IN THE AIR, legs free, press Enter...")
    stand.ramp(bot, pose)

    def ms(fn, n=200):
        t = time.perf_counter()
        for _ in range(n):
            fn()
        return (time.perf_counter() - t) * 1000 / n

    flush = bot.ser.flush
    print(f"sync write, with flush    : {ms(lambda: bot.sync_move(pose, SPEED, ACC)):.2f} ms")
    bot.ser.flush = lambda: None
    print(f"sync write, without flush : {ms(lambda: bot.sync_move(pose, SPEED, ACC)):.2f} ms")
    bot.ser.flush = flush
    time.sleep(0.2)
    print(f"read one position         : {ms(lambda: bot.position(2), 100):.2f} ms")
    try:
        imu = stand.MPU6050(args.i2c_bus)
        print(f"read IMU                  : {ms(imu.read, 100):.2f} ms")
    except Exception as e:                                  # IMU is optional here
        print(f"IMU not read: {e}")

    sid, sign = KNEE_BEND["left"]
    for speed in (1000, SPEED):
        start = stand.read_pos(bot, sid)
        goal = round(start + sign * 15 * stand.STEPS_PER_DEG)
        samples, t0 = [], time.perf_counter()
        bot.sync_move({sid: goal}, speed=speed, acc=ACC)
        while time.perf_counter() - t0 < 0.5:
            p = bot.position(sid)
            if p is not None:
                samples.append((time.perf_counter() - t0, (p - start) / (goal - start)))
        t10 = next((t for t, f in samples if f >= 0.1), None)
        t90 = next((t for t, f in samples if f >= 0.9), None)
        final = samples[-1][1] if samples else 0
        if t10 is None or t90 is None:
            print(f"knee 15 deg, speed={speed}: only reached {final * 100:.0f}%")
        else:
            print(f"knee 15 deg, speed={speed}: starts {t10 * 1000:.0f} ms, 90% at "
                  f"{t90 * 1000:.0f} ms, about {0.8 * 15 / max(t90 - t10, 1e-3):.0f} deg/s")
        bot.sync_move({sid: start}, speed=SPEED, acc=ACC)
        time.sleep(0.8)

    names = ((18, 1, "phase"), (21, 1, "P"), (22, 1, "D"), (23, 1, "I"),
             (24, 2, "min start force"), (26, 1, "CW dead zone"), (33, 1, "mode"),
             (48, 2, "torque limit"), (84, 1, "max speed"), (85, 1, "max acc"),
             (86, 1, "acc multiplier"))
    for sid in (2, 8):
        print(f"servo {sid} registers:", end="")
        for addr, n, name in names:
            d = bot.read(sid, addr, n)
            value = None if not d else sum(v << (8 * i) for i, v in enumerate(d[:n]))
            print(f" {name}={value};", end="")
        print()


def mode_run(bot, pose, geo, args):
    imu = None
    if not args.air:
        axes = stand.need(stand.load(), "imu", "imu")
        imu = stand.MPU6050(args.i2c_bus)
    base = standing(pose, geo, args.com)
    input("Hold the robot (in the air with --air, else on the table), press Enter...")
    stand.ramp(bot, base)
    print("settings: " + " ".join(f"{k}={getattr(args, k)}" for k in (
        "freq", "roll", "phase", "shift", "swing", "lift", "stride", "com",
        "cycles", "kp", "kd")) + (" AIR" if args.air else ""))
    tilt, zero, roll0 = None, 0.0, 0.0
    if imu:
        input("Let it stand by itself, then press Enter...")
        tilt = Tilt(imu, axes, args.tau)
        zero, roll0 = still(tilt)
        tilt.pitch, tilt.roll = zero, roll0
        print(f"standing before start: pitch {zero:+.1f}  roll {roll0:+.1f}"
              "  (degrees from the calibrated upright)")
        print("Below: pitch + = forward, roll + = to its left, ankle + = toes pressing"
              " down. All relative to standing.")
    input("Press Enter to start (Ctrl+C stops)...")

    ids = sorted(base)
    log = open(args.log, "w") if args.log else None
    if log:
        log.write("t,pitch,roll,ankle_fix,hip_roll_cmd,servo,commanded,actual\n")
    flush, bot.ser.flush = bot.ser.flush, (lambda: None)   # do not wait for the UART
    stopped = False
    late, ticks, goal = 0, 0, base
    cycle, rows, recent = 1, [], deque(maxlen=200)    # 200 ticks = last 2 s
    total = args.cycles / args.freq
    start = next_t = time.monotonic()
    if tilt:
        tilt.t = start
    try:
        while (t := time.monotonic() - start) < total:
            pitch = roll_meas = 0.0
            fix = 0.0
            if tilt:
                pitch, roll_meas, rate = tilt.update()
                err = pitch - zero
                fix = clamp(args.kp * err + args.kd * rate, -10, 10)
                sample = (t, err, roll_meas - roll0, fix)
                if int(t * args.freq) + 1 != cycle and rows:
                    print_cycle(cycle, rows)
                    cycle, rows = int(t * args.freq) + 1, []
                rows.append(sample)
                recent.append(sample)
                if abs(err) > 30 or abs(roll_meas - roll0) > 30:
                    print("Fallen over: stopped. Pick it up.")
                    stopped = True
                    break
            roll, feet = gait_at(t, args)
            ankle_fix = {s: fix * (1 - 0.7 * feet[s][1] / max(args.lift, 1))
                         for s in feet}                  # mostly on the standing foot
            previous, goal = goal, targets(pose, geo, roll, feet, ankle_fix)
            bot.sync_move(goal, speed=SPEED, acc=ACC)
            ticks += 1
            sid = ids[ticks % len(ids)]
            if log:
                actual = bot.position(sid)
                log.write(f"{t:.3f},{pitch - zero:.2f},{roll_meas - roll0:.2f},{fix:.2f},{roll:.2f},"
                          f"{sid},{previous[sid]},{actual}\n")
            if ticks % 50 == 0:
                status = bot.status(ids[(ticks // 50) % len(ids)])
                if status and status["temp"] >= 60:
                    print(f"A servo is at {status['temp']} C: stopping.")
                    stopped = True
                    break
            next_t += 1.0 / RATE_HZ
            wait = next_t - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            else:
                late, next_t = late + 1, time.monotonic()
        elapsed = time.monotonic() - start
        if rows:
            print_cycle(cycle, rows)
        print(f"Ran {elapsed:.1f} s at {ticks / max(elapsed, 1e-3):.0f} Hz ({late} late loops).")
        if stopped:                            # after a fall, hold still
            if recent:
                print_trace(recent)
        else:
            stand.ramp(bot, base, 0.5)
            if tilt:
                pitch1, roll1 = still(tilt)
                print(f"standing after: pitch {pitch1:+.1f} (change {pitch1 - zero:+.1f})"
                      f"  roll {roll1:+.1f} (change {roll1 - roll0:+.1f})")
    except KeyboardInterrupt:
        print("\nStopping (Ctrl+C).")
        if recent:
            print_trace(recent)
        stand.ramp(bot, base, 1.0)
    finally:
        bot.ser.flush = flush
        if log:
            log.close()
            print(f"Log written to {args.log}")


MODES = {"bench": mode_bench, "run": mode_run}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=MODES)
    ap.add_argument("--port", required=True)
    ap.add_argument("--air", action="store_true")
    ap.add_argument("--freq", type=float, default=1.2)
    ap.add_argument("--roll", type=float, default=7.0)
    ap.add_argument("--phase", type=float, default=-0.1)
    ap.add_argument("--shift", type=float, default=1.5)
    ap.add_argument("--swing", type=float, default=0.28)
    ap.add_argument("--lift", type=float, default=12.0)
    ap.add_argument("--stride", type=float, default=0.0)
    ap.add_argument("--com", type=float)
    ap.add_argument("--cycles", type=int, default=8)
    ap.add_argument("--kp", type=float, default=0.2)
    ap.add_argument("--kd", type=float, default=0.02)
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--log", help="CSV file to record the run")
    ap.add_argument("--keep-torque", action="store_true",
                    help="leave the servos powered when done (do not release torque)")
    ap.add_argument("--i2c-bus", type=int, default=4)
    return ap


LIMITS = {"freq": (0.4, 2.5), "roll": (0, 14), "phase": (-0.25, 0.25), "shift": (-5, 5),
          "swing": (0.2, 0.48), "lift": (0, 30), "stride": (-50, 50), "com": (-40, 40),
          "cycles": (4, 60), "kp": (0, 0.5), "kd": (0, 0.1), "tau": (0.3, 5)}


def main():
    ap = build_parser()
    args = ap.parse_args()
    settings = load_settings()
    if args.com is None:
        args.com = settings["com_mm"]
    for name, (lo, hi) in LIMITS.items():
        if not lo <= getattr(args, name) <= hi:
            ap.error(f"--{name} must be between {lo} and {hi}")

    pose = stand.target_pose(stand.load())
    with ST3215(args.port) as bot:
        if 11 in pose and not any(bot.ping(11) for _ in range(3)):
            pose.pop(11)                       # neck not fitted yet
        try:
            MODES[args.mode](bot, pose, settings, args)
        finally:
            if args.keep_torque:
                print("Torque left ON: the robot keeps holding its pose. Release it later"
                      " while holding the robot.")
                return
            try:
                input("HOLD THE ROBOT, then press Enter to release torque...")
            except (EOFError, KeyboardInterrupt):
                pass
            for sid in pose:
                bot.torque(sid, False)


if __name__ == "__main__":
    main()

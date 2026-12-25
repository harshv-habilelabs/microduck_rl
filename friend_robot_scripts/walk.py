"""Step in place, or walk forward with --stride. Needs stand.py, st3215.py and robot_pose.json in the same folder.

  python3 walk.py --port /dev/ttyS3 --air     FIRST: robot held in the air, no IMU
  python3 walk.py --port /dev/ttyS3           on the table, hand around it

--lean  hip side lean in degrees (how far the weight shifts)
--shift moves the side-to-side centre: + toward the robot's right, - toward left
--lift  size of the foot lift in degrees (6 is roughly 1 cm)
--time  seconds per movement (smaller = quicker)
--steps number of left+right step pairs
--stride hip swing in degrees for walking forward (0 = step in place, - = backward)
"""
import argparse
import math
import time

import stand
from st3215 import ST3215

# Raw servo direction for a positive logical angle
HIP_ROLL = {"left": (5, +1), "right": (1, +1)}    # + = foot toward robot's right
HIP_PITCH = {"left": (9, +1), "right": (7, -1)}   # + = leg forward
KNEE_BEND = {"left": (2, -1), "right": (6, +1)}   # + = more bent
ANKLE = {"left": (8, +1), "right": (10, -1)}      # + = toe up


def targets(pose, lean, lift, ankle_fix, swing):
    """lean: + = body leans right. lift, swing (+ = forward): per-leg degrees.
    ankle_fix: + = toe down."""
    out = dict(pose)

    def add(joint, side, deg):
        sid, sign = joint[side]
        out[sid] = max(0, min(4095, round(out[sid] + sign * deg * stand.STEPS_PER_DEG)))

    for side in ("left", "right"):
        d = lift[side]
        add(HIP_ROLL, side, lean)
        h = swing[side]
        add(HIP_PITCH, side, h - d)   # thigh back,
        add(KNEE_BEND, side, 2 * d)   # knee bends: foot goes straight up
        add(ANKLE, side, -d - h - ankle_fix)   # and stays level
    return out


def smooth(s):
    return 0.5 - 0.5 * math.cos(math.pi * s)


def plan(steps, lean, lift, stride):
    """List of (lean, left lift, right lift, left swing, right swing) key points."""
    keys = [(0, 0, 0, 0, 0)]
    left = right = 0.0

    def step(side, new_left, new_right):
        nonlocal left, right
        l = lean if side == "left" else -lean      # weight onto the other foot
        up = (lift, 0) if side == "left" else (0, lift)
        keys.append((l, 0, 0, left, right))                 # lean
        keys.append((l, *up, left, right))                  # lift
        if (new_left, new_right) != (left, right):
            left, right = new_left, new_right
            keys.append((l, *up, left, right))              # swing, other leg pushes
        keys.append((l, 0, 0, left, right))                 # put down
        keys.append((0, 0, 0, left, right))                 # centre

    for _ in range(steps):
        step("left", stride, -stride)
        step("right", -stride, stride)
    if stride:
        step("left", 0, 0)                                  # feet together again
    return keys


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True)
    ap.add_argument("--air", action="store_true", help="robot held in the air, IMU off")
    ap.add_argument("--lean", type=float, default=15.0)
    ap.add_argument("--shift", type=float, default=1.5)
    ap.add_argument("--lift", type=float, default=10.0)
    ap.add_argument("--time", type=float, default=0.6)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--stride", type=float, default=0.0)
    ap.add_argument("--kp", type=float, default=0.4)
    ap.add_argument("--kd", type=float, default=0.02)
    ap.add_argument("--i2c-bus", type=int, default=4)
    args = ap.parse_args()
    if not (0 <= args.lean <= 15 and 0 <= args.lift <= 15 and 0.2 <= args.time <= 3
            and abs(args.shift) <= 5 and abs(args.stride) <= 10):
        ap.error("keep --lean/--lift 0-15, --time 0.2-3, --shift -5 to 5, --stride -10 to 10")

    cfg = stand.load()
    pose = stand.target_pose(cfg)
    pose.pop(11, None)
    axes = None if args.air else stand.need(cfg, "imu", "imu")
    imu = None if args.air else stand.MPU6050(args.i2c_bus)

    with ST3215(args.port) as bot:
        try:
            input("Hold the robot (in the air with --air, else on the table), press Enter...")
            stand.ramp(bot, pose)
            tilt = None
            if imu:
                input("Let it stand by itself, then press Enter...")
                tilt = stand.Tilt(imu, axes["up"], axes["fwd"])
                zero = tilt.pitch
            input("Press Enter to start stepping (Ctrl+C stops)...")
            if tilt:
                tilt.t = time.monotonic()
            keys = plan(args.steps, args.lean, args.lift, args.stride)
            keys = keys[:1] + [(k[0] + args.shift, *k[1:]) for k in keys[1:]]
            for a, b in zip(keys, keys[1:]):
                start = time.monotonic()
                while True:
                    s = min(1.0, (time.monotonic() - start) / args.time)
                    lean, left, right, fl, fr = (x + (y - x) * smooth(s) for x, y in zip(a, b))
                    fix = 0.0
                    if tilt:
                        pitch, roll, rate = tilt.update()
                        if abs(pitch - zero) > 30 or abs(roll) > 30:
                            print("Fallen over: stopped. Pick it up.")
                            return
                        fix = max(-12, min(12, args.kp * (pitch - zero) + args.kd * rate))
                    bot.sync_move(targets(pose, lean, {"left": left, "right": right}, fix,
                                          {"left": fl, "right": fr}),
                                  speed=0, acc=0)
                    if s >= 1.0:
                        break
                    time.sleep(0.01)
            print("Done.")
        except KeyboardInterrupt:
            print("\nStopping.")
            stand.ramp(bot, pose, 1.0)
        finally:
            try:
                input("HOLD THE ROBOT, then press Enter to release torque...")
            except (EOFError, KeyboardInterrupt):
                pass
            for sid in pose:
                bot.torque(sid, False)


if __name__ == "__main__":
    main()

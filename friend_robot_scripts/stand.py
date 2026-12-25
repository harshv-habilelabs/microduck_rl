"""Stand and balance for the 10 leg servos + neck bottom (ST3215). Needs st3215.py in the same folder.

Run these in order (add --port COM9 on Windows, --port /dev/ttyACM0 on the Radxa):
  python stand.py check     ping all 11 servos, print position / voltage / temperature
  python stand.py capture   pose each leg by hand, save it as the standing pose
  python stand.py signs     find which direction is "toe down" on each ankle
  python stand.py stand     move slowly to the saved pose and hold (trim by typing)
  python stand.py imu       (Radxa) teach the script how the MPU6050 is mounted
  python stand.py balance   (Radxa) stand + ankle correction from the IMU

Settings are saved in robot_pose.json next to this file.
"""
import argparse
import json
import math
import time
from pathlib import Path

from st3215 import ST3215, ADDR_PRESENT

LEGS = {
    "left":  [8, 2, 9, 5, 3],     # ankle, thigh vert, thigh horiz, vert, horiz
    "right": [10, 6, 7, 1, 4],
    "neck":  [11],                # held still so the head does not flop
}
ANKLE = {"left": 8, "right": 10}
IDS = LEGS["left"] + LEGS["right"] + LEGS["neck"]
STEPS_PER_DEG = 4096 / 360.0
CFG = Path(__file__).with_name("robot_pose.json")


# ---------------------------------------------------------------- config
def load():
    return json.loads(CFG.read_text()) if CFG.exists() else {}


def save(cfg):
    CFG.write_text(json.dumps(cfg, indent=2))
    print(f"saved {CFG.name}")


def need(cfg, key, mode):
    if key not in cfg:
        raise SystemExit(f"Run 'python stand.py {mode}' first.")
    return cfg[key]


# ---------------------------------------------------------------- servos
def read_pos(bot, sid, tries=5):
    for _ in range(tries):
        p = bot.position(sid)
        if p is not None:
            return p
        time.sleep(0.01)
    raise SystemExit(f"Servo {sid} is not answering. Check its cable and power.")


def hold_here(bot, ids):
    """Set goal = present position before torque on, so nothing jumps."""
    now = {i: read_pos(bot, i) for i in ids}
    bot.sync_move(now, speed=200, acc=20)
    for i in ids:
        bot.torque(i, True)
    return now


def ramp(bot, target, seconds=4.0):
    """Move all servos together, smoothly, from where they are to target."""
    start = hold_here(bot, list(target))
    n = max(1, int(seconds * 50))
    for k in range(1, n + 1):
        s = 0.5 - 0.5 * math.cos(math.pi * k / n)
        bot.sync_move({i: round(start[i] + (target[i] - start[i]) * s) for i in target},
                      speed=1500, acc=0)
        time.sleep(0.02)


def relax(bot):
    for i in IDS:
        bot.torque(i, False)


def health(bot, verbose=False):
    """Return False if any servo is too hot or not answering."""
    ok = True
    for i in IDS:
        d = bot.read(i, ADDR_PRESENT, 8)
        if not d:
            print(f"  ID {i:2d}: no reply")
            ok = False
            continue
        pos, volt, temp = d[0] | d[1] << 8, d[6] / 10, d[7]
        if verbose:
            print(f"  ID {i:2d}: pos {pos:4d}  {volt:4.1f} V  {temp} C")
        if temp >= 60:
            print(f"  ID {i:2d} is hot: {temp} C")
            ok = False
    return ok


# ---------------------------------------------------------------- IMU
def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def norm(a):
    m = math.sqrt(dot(a, a))
    return [x / m for x in a]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


class MPU6050:
    def __init__(self, bus=4, addr=0x68):
        from smbus2 import SMBus
        self.bus, self.addr = SMBus(bus), addr
        self.bus.write_byte_data(addr, 0x6B, 0x01)   # wake up
        self.bus.write_byte_data(addr, 0x1A, 0x03)   # ~44 Hz low-pass
        self.bus.write_byte_data(addr, 0x1B, 0x00)   # gyro +/-250 deg/s
        self.bus.write_byte_data(addr, 0x1C, 0x00)   # accel +/-2 g
        time.sleep(0.1)

    def read(self):
        """(accel in g, gyro in deg/s)"""
        d = self.bus.read_i2c_block_data(self.addr, 0x3B, 14)
        v = [int.from_bytes(bytes(d[i:i + 2]), "big", signed=True) for i in range(0, 14, 2)]
        return [x / 16384 for x in v[0:3]], [x / 131 for x in v[4:7]]

    def average(self, n=200):
        a, g = [0.0] * 3, [0.0] * 3
        for _ in range(n):
            ai, gi = self.read()
            a = [x + y / n for x, y in zip(a, ai)]
            g = [x + y / n for x, y in zip(g, gi)]
            time.sleep(0.005)
        return a, g


class Tilt:
    """Pitch (+ = leaning forward) and roll from a complementary filter."""

    def __init__(self, imu, up, fwd):
        self.imu, self.up, self.fwd = imu, up, fwd
        self.side = cross(up, fwd)
        print("Keep the robot still: measuring gyro bias...")
        _, self.bias = imu.average()
        self.pitch, self.roll = self._accel_angles(imu.read()[0])
        self.rate = 0.0
        self.t = time.monotonic()

    def _accel_angles(self, a):
        u = dot(a, self.up)
        return (math.degrees(math.atan2(dot(a, self.fwd), u)),
                math.degrees(math.atan2(dot(a, self.side), u)))

    def update(self):
        a, g = self.imu.read()
        g = [x - b for x, b in zip(g, self.bias)]
        now = time.monotonic()
        dt, self.t = now - self.t, now
        self.rate = dot(g, cross(self.fwd, self.up))
        roll_rate = dot(g, cross(self.side, self.up))
        ap, ar = self._accel_angles(a)
        k = 0.5 / (0.5 + dt)
        self.pitch = k * (self.pitch + self.rate * dt) + (1 - k) * ap
        self.roll = k * (self.roll + roll_rate * dt) + (1 - k) * ar
        return self.pitch, self.roll, self.rate


def mount_axes(upright, tilted):
    """From two gravity readings work out which way is up and forward on the sensor."""
    up, t = norm(upright), norm(tilted)
    d = [x - dot(t, up) * y for x, y in zip(t, up)]
    angle = math.degrees(math.asin(min(1.0, math.sqrt(dot(d, d)))))
    if angle < 8:
        raise SystemExit(f"Only {angle:.0f} deg of tilt seen. Tilt it further and retry.")
    # d is where the gravity reading moves on a forward lean (sensor frame)
    return up, norm(d)


# ---------------------------------------------------------------- modes
def mode_check(bot, cfg, args):
    health(bot, verbose=True)


def mode_capture(bot, cfg, args):
    print("Torque off. Rest the robot on its side or support the body.")
    print("Pose: knees slightly bent, foot parallel to the body's bottom, legs matching.")
    relax(bot)
    pose = {}
    for name, ids in LEGS.items():
        input(f"Hold the {name.upper()} part in the standing pose, then press Enter...")
        pose.update(hold_here(bot, ids))
        print(f"  {name} locked: " + ", ".join(f"{i}={pose[i]}" for i in ids))
    for i, p in pose.items():
        if p < 400 or p > 3695:
            print(f"WARNING: ID {i} is at {p}, close to the 0/4095 limit. Re-seat that horn.")
    cfg["pose"] = {str(i): p for i, p in pose.items()}
    save(cfg)


def mode_signs(bot, cfg, args):
    signs = {}
    input("Hold the robot in the air so both feet hang free, then press Enter...")
    for name, sid in ANKLE.items():
        start = hold_here(bot, [sid])[sid]
        input(f"Watch the {name.upper()} foot (ID {sid}). Press Enter to nudge it...")
        bot.sync_move({sid: round(start + 12 * STEPS_PER_DEG)}, speed=300, acc=20)
        ans = ""
        while ans not in ("d", "u"):
            ans = input("Did the TOE go down or up? [d/u]: ").strip().lower()
        signs[name] = 1 if ans == "d" else -1
        bot.sync_move({sid: start}, speed=300, acc=20)
        time.sleep(0.5)
        bot.torque(sid, False)
    cfg["ankle_sign"] = signs
    save(cfg)


def target_pose(cfg):
    return {int(i): p for i, p in need(cfg, "pose", "capture").items()}


def mode_stand(bot, cfg, args):
    pose = target_pose(cfg)
    input("Put the robot upright, hold it loosely, press Enter...")
    ramp(bot, pose)
    print("Holding. Trim with '<id> <degrees>' (e.g. 8 2), 's' save, 'h' health, 'q' quit.")
    while True:
        parts = input("stand> ").split()
        if not parts:
            continue
        if parts[0] == "q":
            break
        if parts[0] == "h":
            health(bot, verbose=True)
        elif parts[0] == "s":
            cfg["pose"] = {str(i): p for i, p in pose.items()}
            save(cfg)
        else:
            try:
                sid, deg = int(parts[0]), float(parts[1])
                if sid not in pose or abs(deg) > 10:
                    raise ValueError
            except (ValueError, IndexError):
                print("use a servo ID from the list and at most 10 degrees, e.g. 8 -2")
                continue
            pose[sid] = max(0, min(4095, round(pose[sid] + deg * STEPS_PER_DEG)))
            bot.sync_move({sid: pose[sid]}, speed=200, acc=20)


def mode_imu(bot, cfg, args):
    imu = MPU6050(args.i2c_bus)
    input("Hold the robot UPRIGHT and still, press Enter...")
    upright, _ = imu.average()
    input("Tilt it FORWARD about 20-30 degrees, hold still, press Enter...")
    tilted, _ = imu.average()
    up, fwd = mount_axes(upright, tilted)
    cfg["imu"] = {"up": up, "fwd": fwd}
    save(cfg)


def mode_balance(bot, cfg, args):
    pose = target_pose(cfg)
    signs = need(cfg, "ankle_sign", "signs")
    axes = need(cfg, "imu", "imu")
    imu = MPU6050(args.i2c_bus)

    input("Put the robot upright, hold it loosely, press Enter...")
    ramp(bot, pose)
    input("Hold it at its balance point, feet flat, then press Enter...")
    tilt = Tilt(imu, axes["up"], axes["fwd"])
    zero = tilt.pitch
    print(f"Balancing around pitch {zero:+.1f} deg. Kp={args.kp} Kd={args.kd}. Ctrl+C to stop.")

    n = 0
    next_t = time.monotonic()
    try:
        while True:
            pitch, roll, rate = tilt.update()
            err = pitch - zero
            if abs(err) > 30 or abs(roll) > 30:
                print("\nFallen over: torque off.")
                break
            u = max(-args.max_deg, min(args.max_deg, args.kp * err + args.kd * rate))
            bot.sync_move({sid: max(0, min(4095, round(
                pose[sid] + signs[name] * u * STEPS_PER_DEG)))
                for name, sid in ANKLE.items()}, speed=0, acc=0)
            n += 1
            if n % 25 == 0:
                print(f"\rpitch {err:+5.1f}  roll {roll:+5.1f}  ankle {u:+5.1f}   ",
                      end="", flush=True)
            if n % 100 == 0:
                for sid in ANKLE.values():
                    s = bot.status(sid)
                    if s and s["temp"] >= 60:
                        print(f"\nID {sid} is at {s['temp']} C: stopping.")
                        return
            next_t += 0.01
            time.sleep(max(0.0, next_t - time.monotonic()))
    except KeyboardInterrupt:
        print()


MODES = {"check": mode_check, "capture": mode_capture, "signs": mode_signs,
         "stand": mode_stand, "imu": mode_imu, "balance": mode_balance}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=MODES)
    ap.add_argument("--port", help="e.g. COM9 or /dev/ttyACM0")
    ap.add_argument("--i2c-bus", type=int, default=4)
    ap.add_argument("--kp", type=float, default=0.3, help="ankle deg per deg of tilt")
    ap.add_argument("--kd", type=float, default=0.02, help="ankle deg per deg/s")
    ap.add_argument("--max-deg", type=float, default=12.0)
    args = ap.parse_args()

    cfg = load()
    if args.mode == "imu":                 # no servo adapter needed
        return mode_imu(None, cfg, args)
    if not args.port:
        ap.error("--port is required")
    with ST3215(args.port) as bot:
        if not any(bot.ping(11) for _ in range(3)):    # neck not fitted yet
            print("Neck (ID 11) not connected: skipping it.")
            LEGS.pop("neck")
            IDS.remove(11)
        try:
            MODES[args.mode](bot, cfg, args)
        finally:
            if args.mode != "check":
                try:
                    input("\nHOLD THE ROBOT, then press Enter to release torque...")
                except (EOFError, KeyboardInterrupt):
                    pass
                relax(bot)


if __name__ == "__main__":
    main()

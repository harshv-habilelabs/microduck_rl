"""Continuous periodic walking for the 10-servo duck.

Needs stand.py, walk.py, st3215.py and robot_pose.json in the same folder. They are used
as they are; this script writes nothing except the --log file.

  python3 gait.py bench  --port /dev/ttyS3          held in the AIR: bus and servo speed
  python3 gait.py run    --port /dev/ttyS3 --air    held in the AIR: watch the gait
  python3 gait.py run    --port /dev/ttyS3          on the table
  python3 gait.py stand  --port /dev/ttyS3 --air    held in the AIR: tilt it, check directions
  python3 gait.py stand  --port /dev/ttyS3          on the table: balance against small pushes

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
# Hip yaw (servo 3 left, 4 right): + = foot turned toward its left, seen from above.
# User checked: 3 + = "radially back", 4 + = "radially forward" (same turning sense).
# Table test (gyro): servo + on both turns the robot to its RIGHT, hence -1.
HIP_YAW = {"left": (3, -1), "right": (4, -1)}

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


def targets(pose, geo, roll, feet, ankle_fix, hip_bend=0.0, yaw=None, side_roll=None):
    """roll: + = body leans right. feet: {side: (x_mm, up_mm)}.
    ankle_fix: {side: degrees}, + = toe down. hip_bend: + = upper body bends forward.
    side_roll: {side: degrees} extra hip roll for that leg only (sideways foot placement)."""
    out = dict(pose)
    for side, (x, up) in feet.items():
        hip, knee, ankle = leg_angles(geo, x, up)
        leg_roll = roll + (side_roll or {}).get(side, 0.0)
        for joint, deg in ((HIP_ROLL, leg_roll), (HIP_PITCH, hip + hip_bend), (KNEE_BEND, knee),
                           (ANKLE, ankle - ankle_fix[side])):
            sid, sign = joint[side]
            deg = clamp(deg, -MAX_JOINT_DEG, MAX_JOINT_DEG)
            out[sid] = int(clamp(round(pose[sid] + sign * deg * stand.STEPS_PER_DEG), 0, 4095))
    for side, deg in (yaw or {}).items():
        sid, sign = HIP_YAW[side]
        deg = clamp(deg, -15, 15)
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


def step_turn_yaw(ph, swing):
    """Turning WITHOUT skidding (--step-turn): returns this leg's twist in units of the turn,
    +0.5 .. -0.5. In the air the foot turns out to +0.5. On the ground the hip turns it back to
    -0.5 ONLY while the other foot is in the air (one foot down = the body rotates around it).
    While both feet are down nothing twists."""
    def ss(v):
        v = min(1.0, max(0.0, v)); return 3 * v * v - 2 * v ** 3
    start = 0.25 - swing / 2
    if start <= ph < start + swing:                          # this foot in the air
        return -0.5 + ss((ph - start) / swing)
    u0 = ((ph - start - swing) % 1.0) / (1 - swing)          # 0..1 through this foot's stance
    ds = max(0.0, (1 - 2 * swing) / 2) / (1 - swing)         # both-feet-down part at each end
    if u0 <= ds:
        return 0.5
    if u0 >= 1 - ds:
        return -0.5
    return 0.5 - ss((u0 - ds) / max(1e-6, 1 - 2 * ds))


def gait_at(t, a, turn=None):
    """Side roll and foot positions at time t, including smooth start and stop."""
    period = 1.0 / a.freq
    cycle = t / period
    phase = cycle % 1.0
    stop = smooth(a.cycles - cycle)            # fade out over the last cycle
    rock = smooth(cycle) * stop                # side swing first,
    step = smooth(cycle - 0.5) * stop          # then foot lift,
    walk = smooth(cycle - 1.5) * stop          # then forward travel
    roll = rock * (a.shift + a.roll * math.sin(2 * math.pi * (phase + a.phase)))
    feet, yaw, side_roll = {}, {}, {}
    for side, offset in (("left", 0.0), ("right", 0.5)):
        stride = a.stride + (a.steer if side == "right" else -a.steer)   # + = steer to its left
        x, up = foot_path((phase + offset) % 1.0, a.swing, stride * walk, a.lift * step)
        feet[side] = (x - a.com, up)
        # turning: the foot on the ground twists from +turn/2 to -turn/2 (like a stride),
        # so the body turns toward its left for + turn; the lifted foot twists back.
        u, _ = foot_path((phase + offset) % 1.0, a.swing, 1.0, 0.0)
        if getattr(a, "step_turn", False):
            u = step_turn_yaw((phase + offset) % 1.0, a.swing)
        yaw[side] = (a.turn if turn is None else turn) * walk * u
        # sideways stepping, like stride but in hip roll: the lifted leg swings toward
        # +side, the standing leg pushes back, so the body travels sideways each step.
        sx, _ = foot_path((phase + offset) % 1.0, a.swing, getattr(a, "side", 0.0) * walk, 0.0)
        side_roll[side] = sx
    return roll, feet, yaw, side_roll


# ---------------------------------------------------------------- IMU
class Tilt(stand.Tilt):
    """stand.Tilt with a longer filter: walking shakes the accelerometer."""

    def __init__(self, imu, axes, tau):
        super().__init__(imu, axes["up"], axes["fwd"])
        self.tau = tau
        self.t = time.monotonic()
        self.yaw = 0.0

    def update(self):
        accel, gyro = self.imu.read()
        gyro = [x - b for x, b in zip(gyro, self.bias)]
        now = time.monotonic()
        dt, self.t = now - self.t, now
        self.rate = stand.dot(gyro, stand.cross(self.fwd, self.up))
        roll_rate = stand.dot(gyro, stand.cross(self.side, self.up))
        self.roll_rate = roll_rate
        self.yaw += stand.dot(gyro, self.up) * dt    # heading change, + = turned to its left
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


def too_hot(bot, sid, limit=60):
    """Temperature of servo sid if it is really at or above limit, else None. A hot reading
    is read again at once: a single garbled reply (seen as 69-71 C) is ignored."""
    first = bot.status(sid)
    if not first or first["temp"] < limit:
        return None
    again = bot.status(sid)
    if again and again["temp"] >= limit:
        return again["temp"]
    print(f"(ignored one bad temperature reading from servo {sid}: {first['temp']} C)")
    return None


def print_cycle(number, rows, yaw=None):
    _, pitch, roll, ankle = zip(*rows)
    turn = "" if yaw is None else f"  heading {yaw:+6.1f}"
    print(f"cycle {number:2d}: pitch avg {sum(pitch) / len(pitch):+5.1f} {span(pitch)}"
          f"  roll {span(roll)}  ankle {span(ankle)}{turn}")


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


# ---------------------------------------------------------------- head stabilizer
HEAD_FILE = Path(__file__).with_name("head_pose.json")
SCS_STEPS_PER_DEG = 1024 / 300.0      # SCS0009 head servos 11-14 (ttyS5)


class HeadStab:
    """Keeps the head level and facing the start direction while the body moves.
    Servo 15 (neck pitch at the body, STS3215 on the leg bus) and 14 (head pitch) cancel
    body pitch, 12 cancels body roll, 13 cancels heading change, 11 (mouth) stays closed.
    head_pose.json "stab" holds the gains and each servo's sign:
      sign 15/14: + moves the head NOSE UP;  12: + rolls the head to ITS LEFT;
      13: + turns the head to ITS LEFT. Run 'gait.py head' with the robot standing to test."""

    def __init__(self, bot, args):
        from scs0009 import SCS0009
        cfg = json.loads(HEAD_FILE.read_text())
        st = cfg.get("stab") or {}
        sign = st.get("sign") or {}
        missing = [k for k in ("12", "13", "14", "15") if sign.get(k) not in (1, -1)]
        if missing:
            raise SystemExit(f"head_pose.json stab.sign not set for {missing}: run the sign test first")
        self.sign = {int(k): v for k, v in sign.items()}
        self.ref = {int(k): v for k, v in cfg["ref"].items()}
        self.ref15 = cfg["servo_15"]["ref"]
        g = {"k15": 0.5, "k14": 0.5, "k12": 1.0, "k13": 1.0, "max": 25.0, "smooth": 0.4}
        g.update(st.get("gain") or {})
        for k in ("k15", "k14", "k12", "k13", "smooth"):
            v = getattr(args, "head_" + k, None)
            if v is not None:
                g[k] = v
        self.g = g
        self.bot = bot
        self.h = SCS0009(cfg.get("port", "/dev/ttyS5"))
        self.h_flush, self.h.ser.flush = self.h.ser.flush, (lambda: None)
        self.cmd = {15: 0.0, 14: 0.0, 12: 0.0, 13: 0.0}       # degrees from ref
        now = stand.read_pos(bot, 15)
        bot.sync_move({15: now}, speed=200, acc=20)
        bot.torque(15, True)
        for sid, ref in self.ref.items():
            self.h.move(sid, ref, speed=150)
            self.h.torque(sid, True)
        print(f"head stabilizer on: gains {self.g}  signs {self.sign}")

    def update(self, pitch_err, roll_err, yaw):
        """Errors in degrees: pitch + = body leaning forward, roll + = leaning to its left,
        yaw + = turned to its left. Returns {15: goal} for the leg-bus packet and sends 11-14."""
        m, a = self.g["max"], self.g["smooth"]
        want = {15: self.g["k15"] * pitch_err, 14: self.g["k14"] * pitch_err,
                12: -self.g["k12"] * roll_err, 13: -self.g["k13"] * yaw}
        for sid, w in want.items():
            self.cmd[sid] += a * (clamp(w, -m, m) - self.cmd[sid])
        pos = {sid: self.ref[sid] + self.sign[sid] * self.cmd[sid] * SCS_STEPS_PER_DEG
               for sid in (12, 13, 14)}
        want14 = pos[14]
        pos[14] = clamp(pos[14], 190, 595)          # servo 14 hard stops ~181 / ~608
        # what 14 could not do (at its limit) is added to 15, in the same nose-up degrees
        spill = (want14 - pos[14]) / (self.sign[14] * SCS_STEPS_PER_DEG)
        c15 = clamp(self.cmd[15] + spill, -self.g["max"], self.g["max"])
        pos[11] = self.ref[11]
        self.h.sync_move({k: round(v) for k, v in pos.items()}, speed=0)
        # record how far each head servo is moved (degrees, as commanded) for the end summary
        used = {15: c15, 14: (pos[14] - self.ref[14]) / (self.sign[14] * SCS_STEPS_PER_DEG), 12: self.cmd[12], 13: self.cmd[13]}
        rng_ = self.__dict__.setdefault("swing", {})
        for sid, v in used.items():
            lo, hi = rng_.get(sid, (v, v)); rng_[sid] = (min(lo, v), max(hi, v))
        return {15: int(round(self.ref15 + self.sign[15] * c15 * stand.STEPS_PER_DEG))}

    def home(self, seconds=0.5):
        """Glide back to idle (no snap): fade the stabilizer corrections out over 'seconds'."""
        n = max(1, int(seconds * 50))
        c0 = dict(self.cmd)
        for k in range(1, n + 1):
            f = 0.5 + 0.5 * math.cos(math.pi * k / n)          # 1 -> 0
            self.cmd = {sid: c0[sid] * f for sid in c0}
            pos = {sid: self.ref[sid] + self.sign[sid] * self.cmd[sid] * SCS_STEPS_PER_DEG
                   for sid in (12, 13, 14)}
            pos[14] = clamp(pos[14], 190, 595)
            pos[11] = self.ref[11]
            self.h.sync_move({k2: round(v) for k2, v in pos.items()}, speed=0)
            self.bot.sync_move({15: int(round(self.ref15 + self.sign[15] * self.cmd[15]
                                              * stand.STEPS_PER_DEG))}, speed=SPEED, acc=ACC)
            time.sleep(0.02)
        self.cmd = {k: 0.0 for k in self.cmd}

    def close(self):
        self.h.ser.flush = self.h_flush
        self.h.close()


def mode_head(bot, pose, geo, args):
    """Stand still in the stance (legs held) and run only the head stabilizer for
    --seconds. Tilt / turn the robot by hand and watch the head stay level."""
    axes = stand.need(stand.load(), "imu", "imu")
    imu = stand.MPU6050(args.i2c_bus)
    base = standing(pose, geo, args.com)
    stand.ramp(bot, base, 2.0)
    tilt = Tilt(imu, axes, args.tau)
    zero, roll0 = still(tilt)
    tilt.pitch, tilt.roll, tilt.yaw = zero, roll0, 0.0
    head = HeadStab(bot, args)
    flush, bot.ser.flush = bot.ser.flush, (lambda: None)
    start = next_t = time.monotonic()
    tilt.t = start
    try:
        while (t := time.monotonic() - start) < args.seconds:
            p, r, _ = tilt.update()
            g15 = head.update(p - zero, r - roll0, tilt.yaw)
            bot.sync_move(g15, speed=SPEED, acc=ACC)
            if int(t * 100) % 50 == 0:
                print(f"t {t:5.1f}  pitch {p - zero:+5.1f}  roll {r - roll0:+5.1f}  yaw {tilt.yaw:+5.1f}"
                      f"  ->  15 {head.cmd[15]:+5.1f}  14 {head.cmd[14]:+5.1f}"
                      f"  12 {head.cmd[12]:+5.1f}  13 {head.cmd[13]:+5.1f} deg", flush=True)
            next_t += 1.0 / RATE_HZ
            wait = next_t - time.monotonic()
            time.sleep(wait) if wait > 0 else None
            if wait <= 0:
                next_t = time.monotonic()
    except KeyboardInterrupt:
        print("stopped")
    finally:
        bot.ser.flush = flush
        head.home()
        head.close()


def mode_run(bot, pose, geo, args):
    imu = None
    if not args.air:
        axes = stand.need(stand.load(), "imu", "imu")
        imu = stand.MPU6050(args.i2c_bus)
    base = standing(pose, geo, args.com)
    ask = (lambda msg: None) if args.go else input     # --go: no prompts, start at once
    ask("Hold the robot (in the air with --air, else on the table), press Enter...")
    stand.ramp(bot, base, 1.0 if args.go else 4.0)
    print("settings: " + " ".join(f"{k}={getattr(args, k)}" for k in (
        "freq", "roll", "phase", "shift", "swing", "lift", "stride", "steer", "turn", "hold", "com",
        "cycles", "kp", "kd")) + (" AIR" if args.air else ""))
    tilt, zero, roll0 = None, 0.0, 0.0
    if imu:
        ask("Let it stand by itself, then press Enter...")
        tilt = Tilt(imu, axes, args.tau)
        zero, roll0 = still(tilt)
        tilt.pitch, tilt.roll = zero, roll0
        print(f"standing before start: pitch {zero:+.1f}  roll {roll0:+.1f}"
              "  (degrees from the calibrated upright)")
        ref = Path(__file__).with_name("stand_ref.json")
        if ref.exists() and not args.air:      # refuse to walk if it is not standing upright
            saved = json.loads(ref.read_text())
            dp, dr = zero - saved["pitch"], roll0 - saved["roll"]
            if abs(dp) > 8 or abs(dr) > 8:
                print(f"NOT STANDING UPRIGHT: leaning {dp:+.1f} deg forward, {dr:+.1f} deg to its"
                      " left (limit 8). Not walking. Stand it up and try again.")
                return
        print("Below: pitch + = forward, roll + = to its left, ankle + = toes pressing"
              " down. All relative to standing.")
    ask("Press Enter to start (Ctrl+C stops)...")

    ids = [int(x) for x in args.log_ids.split(',')] if args.log_ids else sorted(base)
    log = open(args.log, "w") if args.log else None
    if log:
        log.write("t,pitch,roll,ankle_fix,hip_roll_cmd,servo,commanded,actual\n")
    flush, bot.ser.flush = bot.ser.flush, (lambda: None)   # do not wait for the UART
    stopped = guarded = False
    late, ticks, goal = 0, 0, base
    cycle, rows, recent = 1, [], deque(maxlen=200)    # 200 ticks = last 2 s
    allrows = []                                       # every IMU sample, for the wobble summary
    total = args.cycles / args.freq
    start = next_t = time.monotonic()
    if tilt:
        tilt.t, tilt.yaw = start, 0.0
    head = HeadStab(bot, args) if (args.head and tilt) else None
    hold_turn = 0.0      # --hold: extra hip twist that steers the heading back to 0
    wb_roll = wb_bend = 0.0   # whole-body balance: hip roll + hip bend corrections (smoothed)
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
                    print_cycle(cycle, rows, tilt.yaw)
                    cycle, rows = int(t * args.freq) + 1, []
                rows.append(sample)
                allrows.append(sample)
                recent.append(sample)
                if abs(err) > 30 or abs(roll_meas - roll0) > 30:
                    print("Fallen over: stopped. Pick it up.")
                    stopped = True
                    break
                if args.guard and (abs(err) > args.guard or abs(roll_meas - roll0) > args.guard):
                    print_cycle(cycle, rows, tilt.yaw); rows = []
                    print(f"GUARD: about to fall (pitch {err:+.1f}, roll {roll_meas - roll0:+.1f}) at t={t:.2f}s:"
                          " stop stepping, plant both feet.")
                    if err > 0 and args.guard_crouch > 0:
                        # tipping FORWARD: drop into the crouch (key pose 62) - body goes low and back
                        # over the flat feet; straightening the legs does not stop a forward fall
                        cr = json.load(open(Path(__file__).with_name("getup_poses.json")))["poses"][62]["servos"]
                        cr = {int(k): v for k, v in cr.items()}
                        print(f"GUARD: forward -> crouch in {args.guard_crouch:.2f} s")
                        stand.ramp(bot, {k: cr[k] for k in base if k in cr}, args.guard_crouch)
                    else:
                        stand.ramp(bot, base, 0.25)
                    guarded = True
                    break
            if tilt and args.hold:
                # --heading: the target heading moves slowly (--turn-rate deg/s) toward --heading,
                # so the gyro steers an even, slow turn whatever the feet slip
                tgt = 0.0
                if args.heading:
                    tgt = math.copysign(min(abs(args.heading), args.turn_rate * max(0.0, t - 0.5)), args.heading)
                want = clamp(-args.hold * (tilt.yaw - tgt), -args.max_twist, args.max_twist)    # drifted left -> twist right
                hold_turn += 0.02 * (want - hold_turn)           # smooth, about 0.5 s
            roll, feet, yaw, side_roll = gait_at(t, args, args.turn + hold_turn)
            if tilt and args.lift_comp:
                rerr = roll_meas - roll0                 # + = leaning to its left = left hip lower
                extra = {"left": max(0.0, args.lift_comp * rerr), "right": max(0.0, -args.lift_comp * rerr)}
                feet = {sd: (x, up * (1 + min(extra[sd], 8.0) / max(args.lift, 1))) for sd, (x, up) in feet.items()}
            if tilt and (args.wkr or args.wkrd or args.whip):
                rerr = roll_meas - roll0                 # + = leaning to its left
                want_r = clamp(args.wkr * rerr + args.wkrd * tilt.roll_rate, -6, 6)
                want_b = clamp(-args.whip * err, -8, 8)  # lean forward -> upper body back
                wb_roll += 0.3 * (want_r - wb_roll)
                wb_bend += 0.3 * (want_b - wb_bend)
                roll += wb_roll                          # + = body toward its right
            ankle_fix = {s: fix * (1 - 0.7 * feet[s][1] / max(args.lift, 1))
                         for s in feet}                  # mostly on the standing foot
            previous, goal = goal, targets(pose, geo, roll, feet, ankle_fix, hip_bend=wb_bend,
                                           yaw=yaw, side_roll=side_roll)
            if head:
                goal.update(head.update(pitch - zero, roll_meas - roll0, tilt.yaw))
            bot.sync_move(goal, speed=SPEED, acc=ACC)
            ticks += 1
            sid = ids[ticks % len(ids)]
            if log:
                actual = bot.position(sid)
                log.write(f"{t:.3f},{pitch - zero:.2f},{roll_meas - roll0:.2f},{fix:.2f},{roll:.2f},"
                          f"{sid},{previous[sid]},{actual}\n")
            if ticks % 50 == 0:
                sid = ids[(ticks // 50) % len(ids)]
                hot = too_hot(bot, sid)
                if hot:
                    print(f"Servo {sid} is at {hot} C (read twice): stopping.")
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
            print_cycle(cycle, rows, tilt.yaw)
        print(f"Ran {elapsed:.1f} s at {ticks / max(elapsed, 1e-3):.0f} Hz ({late} late loops).")
        steady = [r for r in allrows if r[0] > 1.0 / args.freq]   # skip the first cycle
        if len(steady) > 20:
            ps = [r[1] for r in steady]; rs = [r[2] for r in steady]
            pm, rm = sum(ps) / len(ps), sum(rs) / len(rs)
            prms = (sum((x - pm) ** 2 for x in ps) / len(ps)) ** 0.5
            rrms = (sum((x - rm) ** 2 for x in rs) / len(rs)) ** 0.5
            if head is not None and getattr(head, "swing", None):
                nm = {15: "neck15", 14: "head-pitch14", 12: "head-roll12", 13: "head-yaw13"}
                print("HEAD MOVES (deg, min..max): " + "  ".join(f"{nm[k]} {lo:+.1f}..{hi:+.1f}" for k, (lo, hi) in sorted(head.swing.items(), reverse=True)))
            print(f"WOBBLE (after cycle 1): pitch rms {prms:.2f} p-p {max(ps) - min(ps):.1f} avg {pm:+.1f} | "
                  f"roll rms {rrms:.2f} p-p {max(rs) - min(rs):.1f} avg {rm:+.1f}")
        if args.wkr or args.wkrd or args.whip:
            print(f"whole-body balance: wkr {args.wkr} wkrd {args.wkrd} whip {args.whip}"
                  f" (last hip roll corr {wb_roll:+.1f} deg, hip bend {wb_bend:+.1f} deg)")
        if tilt:
            way = "to its LEFT" if tilt.yaw > 0 else "to its RIGHT"
            print(f"Turned {abs(tilt.yaw):.1f} deg {way} during the walk (gyro).")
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
        if head:
            head.home()
            head.close()
        if log:
            log.close()
            print(f"Log written to {args.log}")


def mode_stand(bot, pose, geo, args):
    """Hold the walking stance and push back against tilt: forward/back lean through
    the ankles (--kp, --kd), sideways lean through hip roll (--kr, --krd)."""
    axes = stand.need(stand.load(), "imu", "imu")
    imu = stand.MPU6050(args.i2c_bus)
    base = standing(pose, geo, args.com)
    where = "in the AIR" if args.air else "on the table"
    ask = (lambda msg: None) if args.go else input     # --go: no prompts, start at once
    ask(f"Hold the robot {where}, press Enter...")
    stand.ramp(bot, base, 1.0 if args.go else 4.0)
    print(f"stand: hip_k={args.hip_k} hip_dz={args.hip_dz} hip_max={args.hip_max}"
          f" hip_back_only={args.hip_back_only} hip_flip={args.hip_flip} dz_angle={args.dz_angle} dz_rate={args.dz_rate} legs_back_only={args.legs_back_only} rate_filter={args.rate_filter} back_gain={args.back_gain} kp={args.kp} kd={args.kd} kr={args.kr} krd={args.krd} com={args.com}"
          f" seconds={args.seconds}" + (" AIR" if args.air else ""))
    ask("Hold it still (the gyro is being zeroed), then press Enter...")
    tilt = Tilt(imu, axes, args.tau)
    now_p, now_r = still(tilt)
    tilt.pitch, tilt.roll = now_p, now_r
    ref = Path(__file__).with_name("stand_ref.json")
    if ref.exists():                  # fixed reference: the IMU while standing on the table
        saved = json.loads(ref.read_text())
        zero, roll0 = saved["pitch"], saved["roll"]
        print(f"standing reference ({ref.name}): pitch {zero:+.1f}  roll {roll0:+.1f}")
    else:
        zero, roll0 = now_p, now_r
        print("no stand_ref.json: using the position now as the reference")
    print(f"right now: pitch {now_p:+.1f}  roll {now_r:+.1f}  ->  lean from standing:"
          f" {now_p - zero:+.1f} forward, {now_r - roll0:+.1f} to its left")
    print("Each second: pitch + = forward, roll + = to its left, ankle + = toes pressing"
          " down, hip + = body pushed to its right.")
    print("Expected: tilt it forward -> ankle goes +; tilt it to its left -> hip goes +.")
    ask("Press Enter to start balancing (Ctrl+C stops)...")
    lean_p, lean_r = (now_p, now_r) if args.go else still(tilt)
    if not args.air and (abs(lean_p - zero) > 3 or abs(lean_r - roll0) > 3):
        print(f"Not starting: it leans {lean_p - zero:+.1f} forward, {lean_r - roll0:+.1f} to its"
              " left from standing (more than 3). Set it standing flat and try again.")
        return
    tilt.pitch, tilt.roll = lean_p, lean_r

    print("BALANCING NOW")
    print(f"Small tilt: ankles only. Past {args.leg_dz} deg: whole legs move the body back over"
          f" the feet, {args.kx} mm per degree, up to {args.max_shift} mm (shift + = body back)."
          f" Legs look {args.lead} s ahead using the gyro.")
    ids = sorted(base)
    flush, bot.ser.flush = bot.ser.flush, (lambda: None)
    late, ticks, rows, second, shift, rate_f = 0, 0, [], 1, 0.0, 0.0
    bend = bend_est = 0.0                       # hip bend: commanded, and where the servos are
    recent = deque(maxlen=100)                  # last second, printed after a fall
    start = next_t = time.monotonic()
    tilt.t = start
    try:
        while (t := time.monotonic() - start) < args.seconds:
            pitch, roll_meas, rate = tilt.update()
            perr, rerr = pitch - zero, roll_meas - roll0
            prev_est = bend_est
            bend_est += 0.15 * (bend - bend_est)        # servos follow in ~60 ms
            perr -= bend_est                           # IMU is on the upper body: remove its own bend
            rate -= (bend_est - prev_est) / 0.01
            limit = 60 if args.air else 30           # in the air you hold it: tilt freely
            if abs(perr) > limit or abs(rerr) > limit:
                print("Fallen over: stopped. Pick it up.")
                print("Last second before the stop (every 50 ms):")
                for row in list(recent)[::-5][::-1]:
                    print("  t=%5.2f  lean %+5.1f  tip speed %+6.0f deg/s  roll %+5.1f"
                          "  ankle %+5.1f  legs %+5.1f mm  hip %+4.1f  bend %+5.1f" % row)
                break
            rate_f += args.rate_filter * (rate - rate_f)   # smooth gyro: stops buzzing
            # dead zone: a tiny buzz gets no reaction (dies out); a real push still does
            p_in = math.copysign(max(0.0, abs(perr) - args.dz_angle), perr)
            r_in = math.copysign(max(0.0, abs(rate_f) - args.dz_rate), rate_f)
            ankle = args.kp * p_in + args.kd * r_in
            if ankle < 0:                    # leaning back: toes up, pushed harder (--back-gain)
                ankle *= args.back_gain
            ankle = clamp(ankle, -min(10 * args.back_gain, 16), 10)
            hip = clamp(args.kr * rerr + args.krd * tilt.roll_rate, -8, 8)
            # hard push: past the dead zone, hip+knee+ankle move the body back over the feet
            # react to where the lean is heading (gyro), not only where it is: a push
            # shows up as tipping speed before the angle has grown
            ahead = perr + args.lead * rate_f
            excess = max(0.0, abs(ahead) - args.leg_dz)
            want = math.copysign(min(args.kx * excess, args.max_shift), ahead)
            if args.legs_back_only and want > 0:     # forward lean: ankles only
                want = 0.0
            shift += args.react * (want - shift)
            # hip bend: upper body bends against the lean (lean back -> bend forward)
            want_b = math.copysign(min(args.hip_k * max(0.0, abs(perr) - args.hip_dz),
                                       args.hip_max), -perr)
            if args.hip_back_only and want_b < 0:
                want_b = 0.0
            if args.hip_flip:                         # bend the other way
                want_b = -want_b
            bend += args.hip_react * (want_b - bend)
            feet = {"left": (-args.com + shift, 0), "right": (-args.com + shift, 0)}
            goal = targets(pose, geo, hip, feet, {"left": ankle, "right": ankle}, bend)
            bot.sync_move(goal, speed=SPEED, acc=ACC)
            rows.append((perr, rerr, ankle, hip, shift, bend))
            recent.append((t, perr, rate_f, rerr, ankle, shift, hip, bend))
            if int(t) + 1 != second:
                p, r, a, h, sh, bd = zip(*rows)
                check = []
                for side in ("left", "right"):          # servos 8 and 10: sent vs actual
                    sid, sign = ANKLE[side]
                    actual = bot.position(sid)
                    sent = -(goal[sid] - base[sid]) * sign / stand.STEPS_PER_DEG
                    got = ("--" if actual is None else
                           f"{-(actual - base[sid]) * sign / stand.STEPS_PER_DEG:+5.1f}")
                    check.append(f"s{sid} sent {sent:+5.1f} actual {got}")
                print(f"t {second:3d}s  pitch {span(p)}  roll {span(r)}"
                      f"  ankle {span(a)}  hip {span(h)}  legs {span(sh)}  bend {span(bd)}  | "
                      + "  ".join(check))
                second, rows = int(t) + 1, []
            ticks += 1
            if ticks % 50 == 0:
                sid = ids[(ticks // 50) % len(ids)]
                hot = too_hot(bot, sid)
                if hot:
                    print(f"Servo {sid} is at {hot} C (read twice): stopping.")
                    break
            next_t += 1.0 / RATE_HZ
            wait = next_t - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            else:
                late, next_t = late + 1, time.monotonic()
        print(f"Balanced {time.monotonic() - start:.1f} s ({late} late loops).")
    except KeyboardInterrupt:
        print("\nStopping (Ctrl+C).")
    finally:
        bot.ser.flush = flush
    stand.ramp(bot, base, 0.5)


MODES = {"bench": mode_bench, "run": mode_run, "stand": mode_stand, "head": mode_head}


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
    ap.add_argument("--hold", type=float, default=0.0,
                    help="keep straight with the gyro: hip twist per degree of heading drift (0 = off)")
    ap.add_argument("--side", type=float, default=0.0,
                    help="deg of hip roll per step: sideways stepping to cancel sideways drift")
    ap.add_argument("--turn", type=float, default=0.0,
                    help="deg of hip twist per step (servos 3/4): + = turn to its left, - = right")
    ap.add_argument("--guard-crouch", type=float, default=0.0,
                    help="s: when the guard sees a FORWARD tip, drop into crouch pose 62 this fast (0 = old: plant feet straight)")
    ap.add_argument("--step-turn", action="store_true",
                    help="turn without skidding: twist only with ONE foot down (body rotates on it), foot turns out in the air")
    ap.add_argument("--heading", type=float, default=0.0,
                    help="deg: turn to this heading with the gyro (+ = left), needs --hold > 0")
    ap.add_argument("--turn-rate", type=float, default=6.0,
                    help="deg/s: how fast the --heading target moves (slow = smooth)")
    ap.add_argument("--max-twist", type=float, default=15.0,
                    help="deg: largest hip twist the heading hold may use")
    ap.add_argument("--steer", type=float, default=0.0,
                    help="mm: right step longer by this, left shorter (+ = steer to its left)")
    ap.add_argument("--cycles", type=int, default=8)
    ap.add_argument("--kp", type=float, default=0.2)
    ap.add_argument("--kd", type=float, default=0.02)
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--kr", type=float, default=0.3,
                    help="stand: hip roll degrees per degree of sideways lean")
    ap.add_argument("--krd", type=float, default=0.02,
                    help="stand: hip roll degrees per deg/s of sideways tipping")
    ap.add_argument("--seconds", type=float, default=20,
                    help="stand: how long to balance")
    ap.add_argument("--leg-dz", type=float, default=6.0,
                    help="stand: degrees of lean the ankles handle alone before the legs join")
    ap.add_argument("--kx", type=float, default=1.5,
                    help="stand: mm of body shift per degree of lean past --leg-dz")
    ap.add_argument("--max-shift", type=float, default=20.0,
                    help="stand: largest body shift, mm")
    ap.add_argument("--lead", type=float, default=0.1,
                    help="stand: seconds ahead the legs predict the lean from the gyro")
    ap.add_argument("--react", type=float, default=0.6,
                    help="stand: leg response per 10 ms loop (1 = instant, 0.6 = ~10 ms)")
    ap.add_argument("--log", help="CSV file to record the run")
    ap.add_argument("--log-ids", default=None,
                    help="run: only read these servos for the log, e.g. 2,6 (default: all legs in turn)")
    ap.add_argument("--hip-k", type=float, default=0.0,
                    help="stand: hip bend degrees per degree of lean past --hip-dz (0 = off)")
    ap.add_argument("--hip-dz", type=float, default=3.0,
                    help="stand: lean (deg) before the hips bend")
    ap.add_argument("--hip-max", type=float, default=15.0, help="stand: largest hip bend, deg")
    ap.add_argument("--hip-react", type=float, default=0.3,
                    help="stand: hip bend response per 10 ms loop (0.3 = ~25 ms)")
    ap.add_argument("--hip-flip", action="store_true",
                    help="stand: hips bend the opposite way (lean back -> upper body back)")
    ap.add_argument("--hip-back-only", action="store_true",
                    help="stand: bend only when leaning back (pushed from the front)")
    ap.add_argument("--dz-angle", type=float, default=0.5,
                    help="stand: lean (deg) the ankles ignore, stops buzzing")
    ap.add_argument("--dz-rate", type=float, default=10.0,
                    help="stand: tipping speed (deg/s) the ankles ignore, stops buzzing")
    ap.add_argument("--legs-back-only", action="store_true",
                    help="stand: legs help only when leaning back; forward = ankles only")
    ap.add_argument("--rate-filter", type=float, default=0.3,
                    help="stand: gyro smoothing per 10 ms loop (1 = none, 0.3 = ~25 ms)")
    ap.add_argument("--back-gain", type=float, default=1.0,
                    help="stand: toes-up (leaning back) reaction x this; cap grows too, max 16 deg")
    ap.add_argument("--go", action="store_true",
                    help="run/stand: no prompts, 1 s move to the stance, starts in ~3 s")
    ap.add_argument("--wkr", type=float, default=0.0,
                    help="run: whole-body balance - hip roll degrees per degree of sideways lean (0 = off)")
    ap.add_argument("--wkrd", type=float, default=0.0,
                    help="run: hip roll degrees per deg/s of sideways tipping")
    ap.add_argument("--whip", type=float, default=0.0,
                    help="run: upper body bends against forward/back lean, degrees per degree (0 = off)")
    ap.add_argument("--lift-comp", type=float, default=0.0,
                    help="run: extra foot lift (mm per degree of sideways lean) for the foot on the LOWER side, "
                         "so both feet clear the floor equally when the body tilts (0 = off)")
    ap.add_argument("--pose", default=None,
                    help="JSON file with a 'pose' to use as the base stand pose (default robot_pose.json)")
    ap.add_argument("--guard", type=float, default=0.0,
                    help="run: if pitch or roll goes this many degrees past standing, stop stepping and "
                         "plant both feet in the stand pose fast (0 = off)")
    ap.add_argument("--keep-torque", action="store_true",
                    help="leave the servos powered when done (do not release torque)")
    ap.add_argument("--i2c-bus", type=int, default=4)
    ap.add_argument("--head", action="store_true",
                    help="run: stabilize the head (servos 15, 14, 12, 13) with the IMU")
    for k in ("k15", "k14", "k12", "k13"):
        ap.add_argument(f"--head-{k}", type=float,
                        help=f"head gain {k} (default from head_pose.json stab.gain)")
    ap.add_argument("--head-smooth", type=float,
                    help="head command smoothing per 10 ms loop, 0-1 (default 0.4 = jumpy; 0.08 = soft)")
    return ap


LIMITS = {"freq": (0.4, 2.5), "roll": (0, 14), "phase": (-0.25, 0.25), "shift": (-5, 5),
          "swing": (0.2, 0.48), "lift": (0, 30), "stride": (-50, 50), "com": (-40, 40),
          "cycles": (4, 60), "steer": (-10, 10), "turn": (-30, 30), "hold": (0, 3), "kp": (-1.0, 1.0), "kd": (-0.1, 0.1), "tau": (0.3, 5),
          "kr": (0, 1), "krd": (0, 0.1), "seconds": (3, 300),
          "leg_dz": (2, 20), "kx": (0, 3), "max_shift": (0, 30),
          "lead": (0, 0.3), "react": (0.05, 1), "back_gain": (1, 2.5), "rate_filter": (0.05, 1), "dz_angle": (0, 3), "dz_rate": (0, 40),
          "hip_k": (0, 3), "hip_dz": (1, 15), "hip_max": (0, 25), "hip_react": (0.05, 1)}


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
    if args.pose:
        pose = {int(k): v for k, v in json.loads(Path(args.pose).read_text())["pose"].items()}
        print(f"base stand pose from {args.pose}")
    with ST3215(args.port) as bot:
        if 11 in pose and not any(bot.ping(11) for _ in range(3)):
            pose.pop(11)                       # neck not fitted yet
        try:
            MODES[args.mode](bot, pose, settings, args)
        finally:
            if args.keep_torque:
                print("Torque left ON: the robot keeps holding its pose. Release it later"
                      " while holding the robot.")
            else:            # no `return` in finally: it would hide errors from the run
                try:
                    input("HOLD THE ROBOT, then press Enter to release torque...")
                except (EOFError, KeyboardInterrupt):
                    pass
                for sid in pose:
                    bot.torque(sid, False)


if __name__ == "__main__":
    main()

"""deploy_policy.py - run an ONNX walking/standing policy on the real robot.

Radxa Zero 3W + Waveshare bus adapter (ST3215 and SCS0009 on ONE port) + MPU6050.
Uses YOUR drivers (st3215.py, scs0009.py) and their sync_move (= sync write).

Everything marked TODO must be matched to the Kaggle training code.

Install:  pip install numpy onnxruntime smbus2 pyserial

Usage (DRY RUN is the default: nothing is sent to the servos):
  python deploy_policy.py --model policy.onnx --port /dev/ttyACM0
  python deploy_policy.py --model policy.onnx --fake-imu          # test on laptop, no hardware motion
Real run (robot hanging, feet off the ground first!):
  python deploy_policy.py --model policy.onnx --port /dev/ttyACM0 --run
"""
import argparse
import math
import signal
import sys
import threading
import time
from dataclasses import dataclass

import numpy as np
import serial

# --- share ONE open serial port between the two drivers (same trick as demo) ---
_real_serial = serial.Serial
_shared = {}


def _shared_serial(*a, **k):
    ser = _shared.get("ser")
    if ser is None or not ser.is_open:
        ser = _shared["ser"] = _real_serial(*a, **k)
    return ser


serial.Serial = _shared_serial
import st3215 as st_mod      # noqa: E402
import scs0009 as scs_mod    # noqa: E402

# =============================================================================
# TODO 1: JOINT TABLE  (order MUST be the policy's action order in the sim)
#   sign        : +1 / -1, does positive sim rotation = positive servo rotation?
#   offset_deg  : servo degrees from servo center when the SIM joint angle is 0
#   default_rad : standing pose the sim uses (the policy outputs offsets from it)
#   lo/hi_deg   : hardware limits in servo degrees from center (from your CAD)
# =============================================================================


@dataclass
class Joint:
    name: str
    sid: int
    kind: str          # "ST" or "SCS"
    sign: int
    offset_deg: float
    default_rad: float
    lo_deg: float
    hi_deg: float


# Bench robot: 6 ST3215 connected so far. All servos are at their zero (centre) pose
# when the robot is in the sim's default pose, so offset_deg = 0 and default_rad = 0.
# TODO: put these rows in the SAME ORDER as the policy's action outputs, and confirm
# each name against the sim joint (and the sign: +1 / -1).
JOINTS = [
    Joint("l_thigh_vertical",   2, "ST", +1, 0.0, 0.0, -45, 45),
    Joint("l_thigh_horizontal", 9, "ST", +1, 0.0, 0.0, -45, 45),
    Joint("l_foot",             8, "ST", +1, 0.0, 0.0, -45, 45),
    Joint("r_thigh_vertical",   6, "ST", +1, 0.0, 0.0, -45, 45),
    Joint("r_thigh_horizontal", 7, "ST", +1, 0.0, 0.0, -45, 45),
    Joint("r_foot",            10, "ST", +1, 0.0, 0.0, -45, 45),
]
N = len(JOINTS)

# =============================================================================
# TODO 2: values from the training env config
# =============================================================================
CONTROL_HZ = 50.0
ACTION_SCALE = np.full(N, 0.5)       # rad per unit action (can be per-joint)
ACTION_CLIP = 1.0                    # policy outputs clipped to +/- this
ACTION_LOWPASS = 0.0                 # 0 = off; e.g. 0.2 -> target = 0.8*new + 0.2*old
COMMAND = np.array([0.0, 0.0, 0.0])  # vx, vy, yaw rate (zeros = stand)
GYRO_SCALE, JVEL_SCALE = 1.0, 1.0    # observation scales used in training

# IMU axes: rows map chip axes -> robot body axes (x fwd, y left, z up as in sim).
# TODO 3: set from how the MPU6050 is mounted.
AXIS_MAP = np.eye(3)

# Safety
MAX_STEP_RAD = 0.15        # max change of any joint target per tick
MIN_UPRIGHT = 0.5          # stop if body tilts beyond ~60 deg (gravity z-component)
MAX_TEMP_C = 65
MAX_FAILED_READS = 5       # consecutive failed position reads before stopping
RAMP_S = 2.0               # smooth move to the default pose before the policy starts

ST_SPEED, ST_ACC = 3000, 0     # fast tracking; do NOT use the slow demo speeds
SCS_SPEED = 0                  # 0 = max speed
RAMP_ST_SPEED, RAMP_SCS_SPEED = 600, 300   # slow speeds used only for the start-up ramp
RAMP_MAX_RAD_S = 0.5           # start-up ramp never asks for more than this joint speed
READ_TIMEOUT_S = 0.015         # a missed servo reply costs this long (driver default is 0.05)
# On the Radxa's native UART, pyserial's flush() (tcdrain) takes ~13 ms per call, which
# made every servo read ~13 ms slower (measured with uart_latency_test.py). The reply
# wait already guarantees the request was sent, so skipping it is safe. Not needed on USB.
SKIP_FLUSH = sys.platform.startswith("linux")


# =============================================================================
# unit conversion
# =============================================================================
def _consts(kind):
    if kind == "ST":
        return st_mod.CENTER, st_mod.STEPS_PER_REV, 360.0
    return scs_mod.CENTER, scs_mod.STEPS_PER_REV, float(scs_mod.RANGE_DEG)


def q_to_pos(j, q):
    deg = j.sign * math.degrees(q) + j.offset_deg
    deg = max(j.lo_deg, min(j.hi_deg, deg))
    c, steps, rng = _consts(j.kind)
    return int(max(0, min(steps - 1, round(c + deg * steps / rng))))


def pos_to_q(j, pos):
    c, steps, rng = _consts(j.kind)
    deg = (pos - c) * rng / steps
    return j.sign * math.radians(deg - j.offset_deg)


DEFAULT_Q = np.array([j.default_rad for j in JOINTS])


# =============================================================================
# robot (servos)
# =============================================================================
class Robot:
    def __init__(self, port, baud):
        self.st = st_mod.ST3215(port, baud)
        self.scs = scs_mod.SCS0009(port, baud)
        self.bot = {"ST": self.st, "SCS": self.scs}
        self.st.ser.timeout = READ_TIMEOUT_S      # one shared port object
        if SKIP_FLUSH:
            self.st.ser.flush = lambda: None      # shared by both drivers
        self.last_q = DEFAULT_Q.copy()
        self.fails = 0
        self._health_i = 0

    def check_present(self):
        bad = [j.sid for j in JOINTS if not self.bot[j.kind].ping(j.sid)]
        if bad:
            sys.exit(f"Servos not answering: {bad}")

    def read_q(self):
        ok_all = True
        q = self.last_q.copy()
        for i, j in enumerate(JOINTS):
            p = self.bot[j.kind].position(j.sid)
            if p is None:
                ok_all = False
            else:
                q[i] = pos_to_q(j, p)
        self.fails = 0 if ok_all else self.fails + 1
        self.last_q = q
        return q

    def send_q(self, q_target, slow=False):
        st_t, scs_t = {}, {}
        for j, q in zip(JOINTS, q_target):
            (st_t if j.kind == "ST" else scs_t)[j.sid] = q_to_pos(j, q)
        if st_t:
            self.st.sync_move(st_t, speed=RAMP_ST_SPEED if slow else ST_SPEED, acc=ST_ACC)
        if scs_t:
            self.scs.sync_move(scs_t, speed=RAMP_SCS_SPEED if slow else SCS_SPEED)

    def hold_current(self):
        """Write each servo's CURRENT position as its goal (slowly) BEFORE torque is enabled,
        so turning torque on cannot snap the servo to an old goal left in its memory."""
        st_t, scs_t = {}, {}
        for j in JOINTS:
            p = self.bot[j.kind].position(j.sid)
            if p is None:
                print(f"NOTE: no position from {j.name} (ID {j.sid}); its old goal may remain")
                continue
            (st_t if j.kind == "ST" else scs_t)[j.sid] = p
        if st_t:
            self.st.sync_move(st_t, speed=RAMP_ST_SPEED, acc=ST_ACC)
        if scs_t:
            self.scs.sync_move(scs_t, speed=RAMP_SCS_SPEED)

    def torque(self, on):
        for j in JOINTS:
            self.bot[j.kind].torque(j.sid, on)

    def health_ok(self):
        """Check ONE servo per call (round robin) so the loop stays fast."""
        j = JOINTS[self._health_i % N]
        self._health_i += 1
        s = self.bot[j.kind].status(j.sid)
        if s and s["temp"] > MAX_TEMP_C:
            print(f"!! {j.name} temperature {s['temp']} C")
            return False
        return True

    def close(self, release_torque=True):
        try:
            if release_torque:
                self.torque(False)
        finally:
            self.st.close()


# =============================================================================
# IMU: MPU6050 -> gyro (rad/s) + gravity direction in body frame
# =============================================================================
class MPU6050:
    """Background thread at ~200 Hz. Complementary filter on the gravity vector
    (no yaw needed). Upright robot gives gravity ~ [0, 0, -1]."""

    def __init__(self, bus=4, addr=0x68, alpha=0.98):
        import smbus2
        self.bus, self.addr, self.alpha = smbus2.SMBus(bus), addr, alpha
        w = self.bus.write_byte_data
        w(addr, 0x6B, 0x00)   # wake up
        w(addr, 0x1A, 0x03)   # DLPF ~42 Hz
        w(addr, 0x19, 0x04)   # sample rate 200 Hz
        w(addr, 0x1B, 0x08)   # gyro +/-500 dps
        w(addr, 0x1C, 0x08)   # accel +/-4 g
        self.g = np.array([0.0, 0.0, -1.0])
        self.w = np.zeros(3)
        self.bias = np.zeros(3)
        self.lock = threading.Lock()
        self._stop = False

    def _read(self):
        d = self.bus.read_i2c_block_data(self.addr, 0x3B, 14)

        def s16(h, l):
            v = (h << 8) | l
            return v - 65536 if v & 0x8000 else v
        acc = np.array([s16(d[0], d[1]), s16(d[2], d[3]), s16(d[4], d[5])]) / 8192.0
        gyr = np.array([s16(d[8], d[9]), s16(d[10], d[11]), s16(d[12], d[13])]) / 65.5
        return AXIS_MAP @ acc, AXIS_MAP @ np.radians(gyr)

    def calibrate(self, secs=2.0):
        print(f"IMU: keep the robot STILL for {secs:.0f} s (gyro bias) ...")
        t0, buf = time.time(), []
        while time.time() - t0 < secs:
            buf.append(self._read()[1])
            time.sleep(0.005)
        self.bias = np.mean(buf, axis=0)
        _, _ = self._read()
        acc, _ = self._read()
        self.g = -acc / np.linalg.norm(acc)
        print(f"IMU gyro bias (rad/s): {self.bias}, start gravity: {self.g}")

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        last = time.perf_counter()
        while not self._stop:
            now = time.perf_counter()
            dt, last = now - last, now
            try:
                acc, gyr = self._read()
            except OSError:
                continue
            gyr = gyr - self.bias
            g_gyro = self.g - np.cross(gyr, self.g) * dt     # rotate gravity by gyro
            n = np.linalg.norm(acc)
            g_acc = -acc / n if n > 1e-3 else g_gyro
            g = self.alpha * g_gyro + (1 - self.alpha) * g_acc
            g /= np.linalg.norm(g)
            with self.lock:
                self.g, self.w = g, gyr
            time.sleep(0.003)

    def get(self):
        with self.lock:
            return self.g.copy(), self.w.copy()


class FakeIMU:
    def calibrate(self, *a): pass
    def start(self): pass
    def get(self): return np.array([0.0, 0.0, -1.0]), np.zeros(3)


# =============================================================================
# TODO 4: observation - must be EXACTLY the sim's get_obs (order, scale, history)
# =============================================================================
def build_obs(gyro, gravity, q, qd, last_action):
    return np.concatenate([
        gyro * GYRO_SCALE,         # 3
        gravity,                   # 3   projected gravity in body frame
        COMMAND,                   # 3   vx, vy, yaw rate
        q - DEFAULT_Q,             # N   joint positions relative to default
        qd * JVEL_SCALE,           # N   joint velocities
        last_action,               # N   previous action
    ]).astype(np.float32)[None, :]


# =============================================================================
def load_policy(path):
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    inp, out = sess.get_inputs()[0], sess.get_outputs()[0]
    print(f"Policy input '{inp.name}' {inp.shape}, output '{out.name}' {out.shape}")
    return sess, inp.name


class DummyPolicy:
    """Bench-test 'policy': slow sine wave on every joint (no ONNX needed).
    Output is in ACTION units, so the real motion is  amp * ACTION_SCALE  radians."""

    def __init__(self, amp=1.0, hz=0.25):
        self.amp, self.hz, self.t0 = amp, hz, time.perf_counter()

    def act(self):
        t = time.perf_counter() - self.t0
        ph = np.arange(N) * 0.6
        return self.amp * np.sin(2 * math.pi * self.hz * t + ph)


def ramp_to_default(robot, secs):
    """Slow, bounded move to the default pose. Warns if a joint starts outside its limits."""
    q0 = robot.read_q()
    for j, q in zip(JOINTS, q0):
        deg = j.sign * math.degrees(q) + j.offset_deg
        if not (j.lo_deg <= deg <= j.hi_deg):
            print(f"NOTE: {j.name} (ID {j.sid}) starts at {deg:+.0f} deg, outside its limits "
                  f"[{j.lo_deg:g}, {j.hi_deg:g}]; it will move to the nearest limit first.")
    secs = max(secs, float(np.max(np.abs(DEFAULT_Q - q0))) / RAMP_MAX_RAD_S)
    steps = int(secs * CONTROL_HZ)
    for k in range(1, steps + 1):
        robot.send_q(q0 + (DEFAULT_Q - q0) * k / steps, slow=True)
        time.sleep(1.0 / CONTROL_HZ)


def _stop_signal(signum, frame):
    raise KeyboardInterrupt      # lets the normal clean-up (torque release) run


def main():
    # SSH drop (SIGHUP) or `kill` (SIGTERM) now stop the robot cleanly, like Ctrl+C
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _stop_signal)
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="ONNX policy file (not needed with --dummy)")
    ap.add_argument("--dummy", action="store_true",
                    help="bench test: slow sine-wave actions instead of an ONNX policy")
    ap.add_argument("--dummy-amp", type=float, default=1.0, help="dummy action amplitude (action units)")
    ap.add_argument("--dummy-hz", type=float, default=0.25, help="dummy sine frequency")
    ap.add_argument("--scale", type=float, help="override ACTION_SCALE for all joints (rad per action unit)")
    ap.add_argument("--only-ids", help="use only these servo IDs from the joint table, e.g. 3  or  1,2,3")
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=1_000_000)
    ap.add_argument("--i2c-bus", type=int, default=4)
    ap.add_argument("--fake-imu", action="store_true")
    ap.add_argument("--run", action="store_true", help="actually drive the servos")
    args = ap.parse_args()

    global JOINTS, N, DEFAULT_Q, ACTION_SCALE
    if args.only_ids:
        keep = {int(x) for x in args.only_ids.split(",")}
        JOINTS = [j for j in JOINTS if j.sid in keep]
        if not JOINTS:
            sys.exit(f"--only-ids {sorted(keep)} matches no servo in JOINTS")
        N = len(JOINTS)
        DEFAULT_Q = np.array([j.default_rad for j in JOINTS])
        ACTION_SCALE = ACTION_SCALE[:N]
    if args.scale is not None:
        ACTION_SCALE = np.full(N, args.scale)
    if args.dummy:
        sess, in_name, dummy = None, None, DummyPolicy(args.dummy_amp, args.dummy_hz)
        print(f"DUMMY policy: sine, amp {args.dummy_amp} x scale {ACTION_SCALE[0]} rad, {args.dummy_hz} Hz")
    else:
        if not args.model:
            sys.exit("give --model policy.onnx, or use --dummy for a bench test")
        sess, in_name = load_policy(args.model)
        dummy = None
    imu = FakeIMU() if args.fake_imu else MPU6050(args.i2c_bus)
    imu.calibrate()
    imu.start()

    robot = Robot(args.port, args.baud)
    robot.check_present()
    q = robot.read_q()
    print("Current joint angles (rad):", np.round(q, 3))

    obs0 = build_obs(*[np.zeros(3), np.array([0, 0, -1.0]), q, np.zeros(N), np.zeros(N)])
    exp = sess.get_inputs()[0].shape[-1] if sess else None
    if isinstance(exp, int) and exp != obs0.shape[1]:
        sys.exit(f"Observation size mismatch: model wants {exp}, build_obs gives {obs0.shape[1]}")

    try:
        if args.run:
            robot.hold_current()
            time.sleep(0.05)
            robot.torque(True)
            print(f"Ramping to default pose over {RAMP_S}s ...")
            ramp_to_default(robot, RAMP_S)
            input("Default pose reached. Press Enter to START the policy (Ctrl+C = stop) ")
        else:
            print("DRY RUN: servos are NOT commanded. Move the robot by hand and watch the actions.")

        period = 1.0 / CONTROL_HZ
        robot.read_q()                       # fresh pose (after the ramp, if any)
        last_action = np.zeros(N)
        prev_target = DEFAULT_Q.copy() if args.run else robot.last_q.copy()
        prev_q = robot.last_q.copy()
        qd = np.zeros(N)
        nxt = time.perf_counter()
        n, overruns, t_report, worst = 0, 0, time.time(), 0.0

        while True:
            t0 = time.perf_counter()
            q = robot.read_q()
            qd = 0.5 * qd + 0.5 * (q - prev_q) / period    # light smoothing
            prev_q = q
            g, w = imu.get()

            if robot.fails >= MAX_FAILED_READS:
                print("!! servo read failures, stopping")
                break
            if -g[2] < MIN_UPRIGHT:
                print("!! robot tilted too far, stopping")
                break
            if n % 25 == 0 and not robot.health_ok():
                break

            if dummy:
                act = dummy.act()
            else:
                act = sess.run(None, {in_name: build_obs(w, g, q, qd, last_action)})[0][0]
            act = np.clip(act, -ACTION_CLIP, ACTION_CLIP)
            last_action = act

            target = DEFAULT_Q + act * ACTION_SCALE
            if ACTION_LOWPASS > 0:
                target = (1 - ACTION_LOWPASS) * target + ACTION_LOWPASS * prev_target
            target = prev_target + np.clip(target - prev_target, -MAX_STEP_RAD, MAX_STEP_RAD)
            prev_target = target

            if args.run:
                robot.send_q(target)

            n += 1
            used = time.perf_counter() - t0
            worst = max(worst, used)
            nxt += period
            slack = nxt - time.perf_counter()
            if slack > 0:
                time.sleep(slack)
            else:
                overruns += 1
                nxt = time.perf_counter()
            if time.time() - t_report > 1.0:
                print(f"loop {used*1000:5.1f} ms (worst {worst*1000:5.1f}), overruns {overruns}, "
                      f"tilt {-g[2]:+.2f}, |act| max {np.abs(act).max():.2f}")
                t_report, worst = time.time(), 0.0
    except KeyboardInterrupt:
        print()
    finally:
        robot.close(release_torque=args.run)
        print("Torque released." if args.run else "Dry run finished (servo torque untouched).")


if __name__ == "__main__":
    main()

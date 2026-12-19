#!/usr/bin/env python3
"""Run the phase-walk ONNX policy on the real Microduck.

    python3 harness.py check                 # preflight (UARTs, console, IMU bus), then no torque, no motion:
                                             #   bus read time, then angles + IMU at 5 Hz
    python3 harness.py check --setup         # guided (~10 min): IMU mount, reference pose (zeros),
                                             #   direction check (signs), feet-flat check -> robot_map.json
    python3 harness.py calibrate             # robot IN THE AIR: sine sweeps + steps per leg joint
    python3 harness.py stand                 # policy = the "onnx" named in policy_constants.json (--onnx to override)
    python3 harness.py walk                  # up/down (or w/s) 0.05 m/s, space = stop, q = quit

Runtime needs only Python 3 + numpy + onnxruntime (+ pyserial / smbus2 and the robot's
own st3215.py / scs0009.py for the hardware adapter, robot_io_hw.py). No mujoco, no
torch, no repo imports: the training constants come from policy_constants.json
(made by make_constants.py on the Mac) and the robot wiring from robot_map.json.

The observation, action and gait-clock rules mirror scripts/infer_policy.py
(PolicyInference with new_cmd_obs=True, phase_obs=True, use_projected_gravity=True):

    obs (63) = [gyro_body(3) rad/s, projected_gravity_body(3), q - HOME (14), qdot (14),
                last_action (14), twist (3), head_pose (4) = 0, body_pose (6) = 0,
                sin 2*pi*phase, cos 2*pi*phase]   ([0, 0] while max|twist| <= 1e-3)
    phase    = frac(k * 0.02 / 0.35), k = policy tick since the policy started
    target   = HOME + 1.0 * action  (then clamped to the trained joint range)

Stops (hold the pose, then ramp to HOME or release torque on your confirm) on: tilt > 35
deg, the file /tmp/harness_stop, Ctrl+C, a servo over 60 C (read twice), or 5
failed reads in a row of the same servo.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONSTANTS_PATH = os.path.join(HERE, "policy_constants.json")
MAP_PATH = os.path.join(HERE, "robot_map.json")
STOP_FILE = "/tmp/harness_stop"
HEAD_SERVO = "scs0009"
G = 9.81


# =============================================================================
# configuration
# =============================================================================
def load_json(path):
    with open(path) as f:
        return json.load(f)


class MapError(RuntimeError):
    pass


class JointMap:
    """Raw servo steps <-> policy joint angles (rad, CAD zero), per joint.

        q = sign * (steps - zero_steps) * rad_per_step
    """

    def __init__(self, robot_map: dict, constants: dict, use_head: bool = True):
        names = [j["name"] for j in robot_map["joints"]]
        if names != constants["joint_names"]:
            raise MapError(f"robot_map.json joint order {names} != policy order {constants['joint_names']}")
        self.names = names
        self.n = len(names)
        self.joints = robot_map["joints"]
        self.types = robot_map["servo_types"]
        self.servo = [j["servo"] for j in self.joints]
        if self.servo != constants["servo_model"]:
            raise MapError(f"servo types {self.servo} != trained model {constants['servo_model']}")

        def arr(key):
            return np.array([np.nan if j[key] is None else float(j[key]) for j in self.joints])

        self.ids = [j["id"] for j in self.joints]
        self.sign = arr("sign")
        self.zero = arr("zero_steps")
        # two separate facts: the servo ID is right (photos / wiring) vs sign + zero measured by 'check --setup'
        self.id_confirmed = np.array([bool(j.get("id_confirmed")) for j in self.joints])
        self.confirmed = np.array([bool(j.get("sign_zero_confirmed", j.get("confirmed"))) for j in self.joints])
        self.rad_per_step = np.array([self._rps(s) for s in self.servo])
        self.steps_per_rev = np.array([self.types[s]["steps_per_rev"] or np.nan for s in self.servo], float)
        self.use_head = use_head
        # joints read + written; without the head the 3 SCS0009 joints are held at HOME in the obs
        self.active = np.array([use_head or s != HEAD_SERVO for s in self.servo])

    def _rps(self, servo):
        t = self.types[servo]
        if t.get("steps_per_rev") is None or t.get("range_deg") is None:
            return np.nan
        return math.radians(float(t["range_deg"])) / float(t["steps_per_rev"])

    def problems(self, mask=None, need_confirmed=True) -> list:
        mask = self.active if mask is None else mask
        out = []
        for i in np.flatnonzero(mask):
            j, miss = self.joints[i], []
            for key in ("id", "sign", "zero_steps"):
                if j[key] is None:
                    miss.append(key)
            if j["sign"] not in (None, 1, -1):
                miss.append("sign must be +1 or -1")
            if np.isnan(self.rad_per_step[i]):
                miss.append(f"servo_types.{self.servo[i]} steps_per_rev/range_deg")
            if need_confirmed and not j.get("id_confirmed"):
                miss.append("id_confirmed=false")
            if need_confirmed and not j.get("sign_zero_confirmed", j.get("confirmed")):
                miss.append("sign_zero_confirmed=false")
            if miss:
                out.append(f"{self.names[i]}: " + ", ".join(miss))
        return out

    def steps_to_rad(self, steps):
        return self.sign * (np.asarray(steps, float) - self.zero) * self.rad_per_step

    def rad_to_steps(self, q):
        return self.zero + self.sign * np.asarray(q, float) / self.rad_per_step

    def vel_steps_to_rad(self, v):
        return self.sign * np.asarray(v, float) * self.rad_per_step


# =============================================================================
# wiring: two UARTs + one I2C bus (Radxa ZERO 3W), and the preflight before opening anything
# =============================================================================
# ST3215 legs+neck: UART3_M0 (pin 3 RX, 5 TX, GND 25)  -> /dev/ttyS3
# SCS0009 head:     UART5_M1 (pin 32 TX, 33 RX, GND 34) -> /dev/ttyS5 (needs the UART5 overlay)
# MPU6050:          I2C4_M0  (pin 27 SDA, 28 SCL)       -> /dev/i2c-N (N depends on the image), address 0x68
# UART2 (pins 8/10) is the debug console: never opened.
DEBUG_CONSOLE_TTYS = ("ttyS2",)
MPU6050_WHO_AM_I_REG, MPU6050_WHO_AM_I = 0x75, 0x68
OVERLAY_HINT = {"ttyS3": "uart3-m0", "ttyS5": "uart5-m1", "i2c": "i2c4-m0"}
BUS_LABEL = {"st3215": "ST3215 legs+neck", HEAD_SERVO: "SCS0009 head"}
WIRING_REMINDER = ("REMINDER (wiring): both servo driver boards must use 3.3 V logic on the Radxa side (its UART "
                   "pins are not 5 V tolerant), and all grounds must be common: servo supply, both driver boards and "
                   "the Radxa (GND pins 25 and 34). UART2 (pins 8/10) is the debug console and is never used.")


def overlay_fix(what):
    """How to make a missing /dev node appear on Radxa OS."""
    return (f"enable the {what} overlay: 'sudo rsetup' -> Overlays -> Manage overlays -> enable {what} "
            f"(the exact name varies by image, e.g. 'Enable {what.upper()}' or rk3568-{what}), or add it to the overlay "
            "list by hand (e.g. fdtoverlays in /boot/extlinux/extlinux.conf; the file varies by image), then reboot")


def bus_ports(rmap, use_head=True):
    """{servo type: serial device} from robot_map.json 'ports' + each joint's 'bus'.

    Every joint names its bus ('st' or 'scs'); all joints of one servo type must share one bus,
    and the ST3215 (STS protocol) and SCS0009 (SCS protocol) must be on two different buses."""
    ports = rmap.get("ports")
    if not isinstance(ports, dict):
        raise MapError('robot_map.json has no "ports" section, e.g. {"st": "/dev/ttyS3", "scs": "/dev/ttyS5"}')
    keys = sorted(k for k in ports if not k.startswith("_"))
    bus_of = {}
    for j in rmap["joints"]:
        b = j.get("bus")
        if b not in keys:
            raise MapError(f"joint {j['name']}: bus {b!r} is not one of the ports {keys}")
        bus_of.setdefault(j["servo"], set()).add(b)
    for servo, bs in bus_of.items():
        if len(bs) > 1:
            raise MapError(f"all {servo} joints must be on one bus, robot_map.json has {sorted(bs)}")
    key = {s: next(iter(bs)) for s, bs in bus_of.items()}
    if key.get("st3215") is not None and key.get("st3215") == key.get(HEAD_SERVO):
        raise MapError(f"ST3215 and SCS0009 joints are both on bus {key['st3215']!r}: they are on two UARTs "
                       "(ST3215 legs+neck: UART3 /dev/ttyS3, SCS0009 head: UART5 /dev/ttyS5)")
    out = {s: (ports[k] or None) for s, k in key.items()}
    if not out.get("st3215"):
        raise MapError(f"ports.{key.get('st3215', 'st')} (ST3215 legs+neck) is not set (UART3-M0, usually /dev/ttyS3)")
    if use_head and HEAD_SERVO in out:
        if not out[HEAD_SERVO]:
            raise MapError(f"ports.{key[HEAD_SERVO]} (SCS0009 head) is not set. The head is on its own UART "
                           "(UART5-M1, pins 32 TX / 33 RX, usually /dev/ttyS5): set it in robot_map.json or pass "
                           "--scs-port. Use --no-head only if the head servos are really absent.")
        if out[HEAD_SERVO] == out["st3215"]:
            raise MapError(f"ports: ST3215 and SCS0009 both on {out['st3215']}: they are two UARTs (ttyS3 / ttyS5)")
    return out


def apply_overrides(rmap, args):
    """--st-port / --scs-port / --i2c-bus over robot_map.json (for this run only; never written)."""
    ports = rmap.setdefault("ports", {})
    if getattr(args, "st_port", None):
        ports["st"] = args.st_port
    if getattr(args, "scs_port", None):
        ports["scs"] = args.scs_port
    if getattr(args, "i2c_bus", None) is not None:
        rmap["imu"]["i2c_bus"] = int(args.i2c_bus)
    return rmap


class SysView:
    """What the preflight looks at (the tests swap in a fake). Opens no serial port."""

    def exists(self, path):
        return os.path.exists(path)

    def access(self, path):
        return os.access(path, os.R_OK | os.W_OK)

    def realpath(self, path):
        return os.path.realpath(path)

    def cmdline(self):
        try:
            with open("/proc/cmdline") as f:
                return f.read()
        except OSError:
            return ""

    def i2c_buses(self):
        import glob

        out = []
        for p in glob.glob("/dev/i2c-*"):
            try:
                out.append(int(p.rsplit("-", 1)[1]))
            except ValueError:
                pass
        return sorted(out)

    def who_am_i(self, bus, addr):
        """-> (WHO_AM_I byte, None) or (None, error text). A register READ only, nothing written."""
        try:
            import smbus2
        except ImportError:
            return None, "smbus2 not installed (pip install smbus2)"
        try:
            with smbus2.SMBus(bus) as b:
                return b.read_byte_data(addr, MPU6050_WHO_AM_I_REG), None
        except OSError as e:
            return None, f"no answer ({e.strerror or e})"


def console_ttys(cmdline):
    """tty names the kernel uses as console (console=ttyS2,1500000n8 -> ttyS2), plus UART2 (always refused)."""
    out = set(DEBUG_CONSOLE_TTYS)
    for tok in cmdline.split():
        if tok.startswith("console="):
            name = tok.split("=", 1)[1].split(",", 1)[0]
            if name:
                out.add(os.path.basename(name))
    return out


def preflight(rmap, use_head=True, sysview=None, say=print):
    """Before anything is opened: both servo UARTs exist, are not the console and are not the same device;
    an MPU6050 answers WHO_AM_I 0x68 on the configured I2C bus. Prints what it finds and the likely fix.
    -> list of problems (empty = OK)."""
    sv = sysview or SysView()
    problems = []
    say("Preflight (nothing opened yet):")
    try:
        ports = bus_ports(rmap, use_head)
    except MapError as e:
        say(f"  {e}")
        return [str(e)]
    cons = console_ttys(sv.cmdline())
    seen = {}
    for servo in ("st3215", HEAD_SERVO):
        dev = ports.get(servo)
        label = BUS_LABEL[servo]
        if servo == HEAD_SERVO and not use_head:
            say(f"  {label:18s} not used (--no-head)")
            continue
        if not dev:
            continue
        name = os.path.basename(sv.realpath(dev)) if sv.exists(dev) else os.path.basename(dev)
        if name in cons or os.path.basename(dev) in cons:
            msg = (f"{label}: {dev} is the kernel/debug console ({name}; UART2 = pins 8/10): refusing to open it. "
                   "Set ports in robot_map.json (ST3215 /dev/ttyS3, SCS0009 /dev/ttyS5) or pass --st-port/--scs-port.")
            say(f"  {msg}")
            problems.append(msg)
            continue
        if not sv.exists(dev):
            hint = OVERLAY_HINT.get(os.path.basename(dev))
            fix = overlay_fix(hint) if hint else "check the port name (ls /dev/ttyS*) and the UART overlay"
            msg = f"{label}: {dev} does not exist. Likely fix: {fix}."
            say(f"  {msg}")
            problems.append(msg)
            continue
        if name in seen:
            msg = f"{label}: {dev} is the same device as the {seen[name]} bus: the two servo buses are two UARTs."
            say(f"  {msg}")
            problems.append(msg)
            continue
        seen[name] = label
        if not sv.access(dev):
            msg = (f"{label}: {dev} exists but is not readable/writable by this user. Fix: sudo usermod -aG dialout "
                   "$USER (then log out and in), or run with sudo.")
            say(f"  {msg}")
            problems.append(msg)
            continue
        say(f"  {label:18s} {dev:12s} OK")
    say(f"  console (never opened): {', '.join(sorted(cons))}")
    imu = rmap["imu"]
    want_bus, addr = int(imu.get("i2c_bus", 4)), int(imu.get("address", 0x68))
    found, notes = [], []
    buses = sv.i2c_buses()
    for b in buses:
        v, err = sv.who_am_i(b, addr)
        if v == MPU6050_WHO_AM_I:
            found.append(b)
            notes.append(f"/dev/i2c-{b}: MPU6050 (WHO_AM_I 0x{v:02x})")
        elif v is not None:
            notes.append(f"/dev/i2c-{b}: 0x{addr:02x} answers WHO_AM_I 0x{v:02x} (not an MPU6050)")
        else:
            notes.append(f"/dev/i2c-{b}: {err}")
    for n_ in notes:
        say(f"  I2C {n_}")
    if not buses:
        msg = f"IMU: no /dev/i2c-* at all. Likely fix: {overlay_fix(OVERLAY_HINT['i2c'])}."
        say(f"  {msg}")
        problems.append(msg)
    elif want_bus in found:
        say(f"  IMU MPU6050 at 0x{addr:02x} on /dev/i2c-{want_bus} (imu.i2c_bus) OK")
    elif found:
        msg = (f"IMU: robot_map.json imu.i2c_bus = {want_bus}, but the MPU6050 answers on /dev/i2c-{found[0]}"
               + (f" (also {found[1:]})" if len(found) > 1 else "") + f": pass --i2c-bus {found[0]} or set imu.i2c_bus.")
        say(f"  {msg}")
        problems.append(msg)
    else:
        msg = (f"IMU: no MPU6050 (WHO_AM_I 0x68 at 0x{addr:02x}) on any I2C bus {buses}. Likely fix: "
               f"{overlay_fix(OVERLAY_HINT['i2c'])}; check SDA pin 27 / SCL pin 28, 3.3 V and GND.")
        say(f"  {msg}")
        problems.append(msg)
    return problems


def level_rotation(a_body):
    """Smallest rotation taking the accel direction a_body (read with the robot level) onto +z.

    'Level' = HOME with both soles flat on a level table: the sim's trunk is level there, so the
    policy expects projected gravity (0, 0, -1). Fixes a board mounted a few degrees off flat
    (training's IMU randomisation is zero-mean and cannot learn a fixed mount error)."""
    a = np.asarray(a_body, float)
    a = a / np.linalg.norm(a)
    z = np.array([0.0, 0.0, 1.0])
    v, c = np.cross(a, z), float(a @ z)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


class ImuFrame:
    """Sensor -> body rotation from the 'up' and 'fwd' vectors (sensor frame).

    Body frame = the trunk frame the policy was trained in: x forward, y left, z up.
    """

    def __init__(self, up, fwd, level_accel=None):
        if up is None or fwd is None:
            raise MapError("imu.up / imu.fwd are not set in robot_map.json")
        z = np.asarray(up, float)
        z = z / np.linalg.norm(z)
        x = np.asarray(fwd, float)
        x = x - z * (x @ z)
        if np.linalg.norm(x) < 0.5:
            raise MapError("imu.fwd is (nearly) parallel to imu.up")
        x = x / np.linalg.norm(x)
        y = np.cross(z, x)
        self.R = np.stack([x, y, z])  # rows: body axes in sensor coords -> v_body = R @ v_sensor
        if level_accel is not None:  # mount trim: rotate the measured 'level' reading onto body +z
            self.R = level_rotation(self.R @ np.asarray(level_accel, float)) @ self.R

    def to_body(self, v):
        return self.R @ np.asarray(v, float)


class GravityEstimator:
    """Gravity direction in the body frame (the policy's projected_gravity).

    mode "accel": -accel / |accel| (exact for a still robot; this is what the equivalence
    test uses). mode "filter" (default on the robot): complementary filter, the gyro
    rotates the estimate every tick and the accelerometer pulls it back with time
    constant tau (walking accelerations otherwise tilt the reading by several degrees;
    training saw the true orientation + 0.6 deg-class noise).
    """

    def __init__(self, mode="filter", tau=1.0):
        assert mode in ("filter", "accel")
        self.mode, self.tau = mode, tau
        self.g = None

    def reset(self, accel_b):
        self.g = self._from_accel(accel_b)
        if self.g is None:
            self.g = np.array([0.0, 0.0, -1.0])

    @staticmethod
    def _from_accel(a):
        a = np.asarray(a, float)
        n = np.linalg.norm(a)
        return None if n < 0.2 else -a / n  # accel in g; a still robot reads +1 g "up"

    def update(self, accel_b, gyro_b, dt):
        ga = self._from_accel(accel_b)
        if self.mode == "accel" or self.g is None:
            self.g = ga if ga is not None else (self.g if self.g is not None else np.array([0.0, 0.0, -1.0]))
            return self.g.copy()
        g = self.g - np.cross(np.asarray(gyro_b, float), self.g) * dt  # world-fixed vector seen from a rotating body
        if ga is not None:
            w = dt / (self.tau + dt)
            # trust the accelerometer less when it is far from 1 g (impacts, pushes)
            w *= max(0.0, 1.0 - 2.0 * abs(np.linalg.norm(accel_b) - 1.0))
            g = (1 - w) * g + w * ga
        self.g = g / np.linalg.norm(g)
        return self.g.copy()


def tilt_deg(g_body):
    return math.degrees(math.acos(max(-1.0, min(1.0, -float(g_body[2])))))


def pitch_roll_deg(g_body):
    """pitch > 0 = leaning FORWARD (nose down), roll > 0 = leaning to the robot's LEFT."""
    gx, gy, gz = (float(v) for v in g_body)
    return math.degrees(math.atan2(gx, -gz)), math.degrees(math.atan2(gy, -gz))


# =============================================================================
# policy contract
# =============================================================================
class ObsBuilder:
    def __init__(self, c: dict):
        self.home = np.asarray(c["home_rad"], float)
        self.dt = float(c["control_dt_s"])
        self.period = float(c["gait_period_s"])
        self.eps = float(c["zero_command_eps"])
        self.dim = int(c["obs_dim"])
        assert sum(n for _, n in c["obs_layout"]) == self.dim

    def phase(self, tick, phase0=0.0):
        return (phase0 + tick * self.dt / self.period) % 1.0

    def phase_obs(self, twist, tick):
        if np.max(np.abs(twist)) <= self.eps:
            return np.zeros(2)
        ph = self.phase(tick)
        return np.array([math.sin(2 * math.pi * ph), math.cos(2 * math.pi * ph)])

    def build(self, gyro_b, grav_b, q, qd, last_action, twist, tick, head_cmd=None, body_cmd=None):
        twist = np.asarray(twist, float)
        obs = np.concatenate([
            gyro_b, grav_b, np.asarray(q, float) - self.home, qd, last_action, twist,
            np.zeros(4) if head_cmd is None else head_cmd,
            np.zeros(6) if body_cmd is None else body_cmd,
            self.phase_obs(twist, tick),
        ]).astype(np.float32)
        assert obs.shape == (self.dim,)
        return obs


class Policy:
    def __init__(self, path: str, c: dict):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
        inp, out = self.sess.get_inputs()[0], self.sess.get_outputs()[0]
        self.inp, self.out = inp.name, out.name
        if inp.shape[-1] != c["obs_dim"] or out.shape[-1] != c["action_dim"]:
            raise MapError(f"ONNX wants {inp.shape} -> {out.shape}, constants say {c['obs_dim']} -> {c['action_dim']}")
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.meta = meta
        problems = []
        if "joint_names" in meta and meta["joint_names"].split(",") != c["joint_names"]:
            problems.append("joint_names")
        if "default_joint_pos" in meta:
            d = np.array([float(x) for x in meta["default_joint_pos"].split(",")])
            if np.max(np.abs(d - np.asarray(c["home_rad"]))) > 2e-3:
                problems.append("default_joint_pos (HOME)")
        if "action_scale" in meta and abs(float(meta["action_scale"]) - c["action_scale"]) > 1e-9:
            problems.append("action_scale")
        if "observation_names" in meta and not meta["observation_names"].endswith("gait_phase"):
            problems.append("observation_names (not a phase-walk policy)")
        if problems:
            raise MapError("ONNX metadata disagrees with policy_constants.json: " + ", ".join(problems))

    def __call__(self, obs):
        return self.sess.run([self.out], {self.inp: obs.reshape(1, -1).astype(np.float32)})[0][0].astype(np.float32)


class CommandRamp:
    """Forward-speed command, moved toward the target by at most `step` every `interval_ticks`.

    Default 0.05 m/s every 10 ticks (0.2 s), capped at 0.2 m/s: the stop schedule that
    never fell in the sim (an instant stop from >= 0.25 m/s can topple the policy).
    """

    def __init__(self, step=0.05, interval_ticks=10, cap=0.2):
        self.step, self.interval, self.cap = step, max(1, int(interval_ticks)), cap
        self.target = 0.0
        self.current = 0.0
        self._k = 0

    def set_target(self, v):
        self.target = float(min(max(v, 0.0), self.cap))  # trained forward-only: 0 .. 0.25

    def bump(self, dv):
        self.set_target(round(self.target + dv, 3))

    def tick(self):
        if self._k % self.interval == 0 and self.current != self.target:
            d = self.target - self.current
            self.current = round(self.current + max(-self.step, min(self.step, d)), 6)
        self._k += 1
        return self.current


# =============================================================================
# robot I/O interface
# =============================================================================
class RobotIO:
    """What the harness needs from a robot. Arrays are 14 long, in policy joint order.

    Implementations: robot_io_hw.HardwareRobotIO (the real robot), sim_robot_io.SimRobotIO
    (MuJoCo, Mac only), and fakes in the tests.
    """

    def now(self) -> float:
        return time.monotonic()

    def sleep(self, dt: float):
        if dt > 0:
            time.sleep(dt)

    def read_steps(self, mask) -> np.ndarray:
        """Raw servo positions in steps (float). NaN where the read failed or not in mask."""
        raise NotImplementedError

    def read_vel_steps(self, mask):
        """Joint speed in steps/s, or None (the harness then differentiates positions)."""
        return None

    def bus_timing(self, mask, n=100):
        """{method: (mean_ms, max_ms)} of the joint reads over n ticks, or None (no real bus)."""
        return None

    has_head_driver = True  # False: no SCS0009 driver -> head joints are held at HOME

    def servo_types(self) -> dict:
        """servo_types facts the driver knows (e.g. SCS0009 steps_per_rev / range_deg)."""
        return {}

    def bind(self, jm: "JointMap"):
        """Called once the joint map is final (IDs / servo types per joint)."""
        self.jm = jm

    def write_steps(self, steps, mask, slow=False):
        """Goal positions (steps) for the joints in mask, ideally in ONE bus packet.
        slow=True: bring-up speed/acceleration caps (torque on, ramps)."""
        raise NotImplementedError

    def torque(self, on: bool, mask):
        raise NotImplementedError

    def hold_current(self, mask):
        """Write each servo's present position as its goal (before torque on)."""
        s = self.read_steps(mask)
        ok = mask & ~np.isnan(s)
        if ok.any():
            self.write_steps(s, ok, slow=True)

    def read_imu(self):
        """(accel in g, gyro in rad/s), both in the CHIP's axes, gyro bias removed."""
        raise NotImplementedError

    def calibrate_imu(self, seconds=1.0):
        """Measure the gyro bias (robot still)."""

    def read_status(self, j: int):
        """dict with at least 'temp' (C), optionally pos/speed/load/volt, or None."""
        return None

    def read_register(self, j: int, addr: int, n: int):
        return None

    def write_register(self, j: int, addr: int, data) -> bool:
        return False

    def ping(self, j: int) -> bool:
        return True

    # raw access by servo ID (check --setup; IDs need not be in the map)
    def scan(self, ids) -> list:
        return []

    def scan_buses(self, ids):
        """{servo type: IDs answering on that servo's own bus}, or None (one bus / unknown: setup sorts by ID)."""
        return None

    def read_raw(self, servo: str, sid: int):
        return None

    def read_raw_many(self, servo: str, ids) -> dict:
        """{id: steps or None}; the hardware does this with ONE sync-read packet for the ST3215s."""
        return {sid: self.read_raw(servo, sid) for sid in ids}

    def torque_ids(self, servo: str, ids, on: bool):
        pass

    def close(self):
        pass


# =============================================================================
# terminal helpers
# =============================================================================
class Keyboard:
    """Non-blocking single keys from stdin (cbreak). Arrow up/down map to 'up'/'down'."""

    def __init__(self):
        self.fd = None
        self.old = None

    def __enter__(self):
        if sys.stdin.isatty():
            import termios
            import tty

            self.fd = sys.stdin.fileno()
            self.old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
        return self

    def __exit__(self, *exc):
        if self.old is not None:
            import termios

            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    def keys(self):
        if self.fd is None:
            return []
        import select

        out, buf = [], ""
        while select.select([sys.stdin], [], [], 0)[0]:
            ch = os.read(self.fd, 1).decode(errors="ignore")
            if not ch:
                break
            buf += ch
        i = 0
        while i < len(buf):
            if buf[i] == "\x1b" and buf[i + 1:i + 3] in ("[A", "[B"):
                out.append("up" if buf[i + 2] == "A" else "down")
                i += 3
                continue
            out.append(buf[i])
            i += 1
        return out


class ConsoleUI:
    def __init__(self, yes=False):
        self.yes = yes

    def say(self, msg=""):
        print(msg, flush=True)

    def ask(self, msg, default=""):
        if self.yes:
            print(f"{msg} [auto: {default!r}]", flush=True)
            return default
        try:
            return input(msg + " ").strip().lower()
        except EOFError:
            return default


# =============================================================================
# the harness
# =============================================================================
class Fault(Exception):
    pass


class Harness:
    def __init__(self, io: RobotIO, jmap: JointMap, constants: dict, robot_map: dict,
                 policy: Policy | None = None, ui=None, log_path: str | None = None,
                 gravity_mode="filter", gravity_tau=1.0, ramp: CommandRamp | None = None,
                 stop_file=STOP_FILE, verbose=True):
        self.io, self.jm, self.c, self.policy = io, jmap, constants, policy
        self.ui = ui or ConsoleUI()
        self.verbose = verbose
        self.ob = ObsBuilder(constants)
        self.home = self.ob.home.copy()
        self.dt = self.ob.dt
        rng = np.asarray(constants["joint_range_rad"], float)
        self.lo, self.hi = rng[:, 0], rng[:, 1]
        imu = robot_map["imu"]
        self.imu_frame = ImuFrame(imu["up"], imu["fwd"], imu.get("level_accel")) if imu.get("up") is not None and imu.get("fwd") is not None else None
        self.grav = GravityEstimator(gravity_mode, gravity_tau)
        s = robot_map.get("safety", {})
        self.max_temp = float(s.get("max_temp_c", 60))
        self._last_temp, self._hot = {}, {}
        self.max_tilt = float(s.get("max_tilt_deg", 35))
        self.start_max_tilt = float(s.get("start_max_tilt_deg", 20))
        self.max_fail = int(s.get("max_consecutive_read_failures", 5))
        self.stop_file = stop_file
        self.ramp = ramp or CommandRamp()
        self.mask = jmap.active.copy()
        self.q = self.home.copy()
        self.q_prev = None
        self.t_prev = None
        self.fail = np.zeros(jmap.n, int)
        self.last_action = np.zeros(jmap.n, np.float32)
        self.tick = 0
        self._temp_i = 0
        self.late = 0
        self.worst_ms = 0.0
        self.clamped = 0
        self.log_path = log_path
        self._log = None
        self._log_f = None
        self.gyro_b = np.zeros(3)
        self.accel_b = np.array([0.0, 0.0, 1.0])
        self.g_b = np.array([0.0, 0.0, -1.0])

    # ---------------------------------------------------------------- sensing
    def read_joints(self):
        steps = self.io.read_steps(self.mask)
        q_new = self.jm.steps_to_rad(steps)
        ok = self.mask & ~np.isnan(q_new)
        bad = self.mask & ~ok
        self.fail[ok] = 0
        self.fail[bad] += 1
        q = self.q.copy()
        q[ok] = q_new[ok]
        q[~self.mask] = self.home[~self.mask]  # absent head: HOME in the obs
        if np.any(self.fail >= self.max_fail):
            bad_names = [self.jm.names[i] for i in np.flatnonzero(self.fail >= self.max_fail)]
            raise Fault(f"{self.max_fail} failed reads in a row: {bad_names}")
        t = self.io.now()
        vs = self.io.read_vel_steps(self.mask)
        if vs is not None:
            qd = self.jm.vel_steps_to_rad(vs)
            qd[~self.mask] = 0.0
            qd = np.nan_to_num(qd)
        elif self.q_prev is None:
            qd = np.zeros(self.jm.n)
        else:
            dt = min(max(t - self.t_prev, 0.5 * self.dt), 2.0 * self.dt)
            qd = (q - self.q_prev) / dt
        self.q_prev, self.t_prev = q.copy(), t
        self.q = q
        self.qd = qd
        return q, qd

    def read_imu(self, dt=None, reset=False):
        if self.imu_frame is None:  # calibrate runs without it; stand/walk refuse earlier
            return self.gyro_b, self.g_b
        a, w = self.io.read_imu()
        self.accel_b = self.imu_frame.to_body(a)
        self.gyro_b = self.imu_frame.to_body(w)
        if reset or self.grav.g is None:
            self.grav.reset(self.accel_b)
        self.g_b = self.grav.update(self.accel_b, self.gyro_b, self.dt if dt is None else dt)
        return self.gyro_b, self.g_b

    # ---------------------------------------------------------------- acting
    def send(self, q_target, slow=False):
        q_target = np.asarray(q_target, float)
        q_c = np.clip(q_target, self.lo, self.hi)
        n_clamp = int(np.sum(np.abs(q_c - q_target) > 1e-9))
        self.clamped += n_clamp
        self.io.write_steps(self.jm.rad_to_steps(q_c), self.mask, slow=slow)
        return q_c, n_clamp

    def check_faults(self, tilt_check=True):
        if self.stop_file and os.path.exists(self.stop_file):
            raise Fault(f"stop file {self.stop_file} found")
        if tilt_check:
            t = tilt_deg(self.g_b)
            if t > self.max_tilt:
                raise Fault(f"tilt {t:.0f} deg > {self.max_tilt:.0f}")
        idx = np.flatnonzero(self.mask)
        j = int(idx[self._temp_i % len(idx)])  # one servo per tick, round robin
        self._temp_i += 1
        st = self.io.read_status(j)
        temp = None if st is None else st.get("temp")
        if temp is None:
            return
        last = self._last_temp.get(j)
        if last is not None and abs(temp - last) > 15:  # a servo cannot heat 15 C between two checks:
            return                                      # a garbled/misaligned reply (seen: 36 -> 78, 101 C)
        self._last_temp[j] = temp
        self._hot[j] = self._hot.get(j, 0) + 1 if temp > self.max_temp else 0
        if self._hot[j] >= 3:  # three separate checks in a row (one per pass over the servos)
            raise Fault(f"{self.jm.names[j]} at {temp} C > {self.max_temp:.0f}")

    def check_gains(self, set_kp=False):
        """Warn if a servo's P gain register differs from the sim's firmware kp
        (docs/robot_settings.md 4: ST3215 16, SCS0009 15; ST3215 factory value is 32).
        set_kp=True writes the sim value (RAM; it reverts at power-up, so do it every run)."""
        msgs = []
        for i in np.flatnonzero(self.mask):
            servo = self.jm.servo[i]
            addr = self.jm.types[servo].get("p_gain_register")
            want = self.c["servo_kp_fw"][servo]
            if addr is None:
                msgs.append(f"{self.jm.names[i]}: P register address unknown for {servo}; cannot check kp (sim uses {want:g})")
                continue
            r = self.io.read_register(i, int(addr), 1)
            if r is not None and float(r[0]) != want and set_kp:
                self.io.write_register(i, int(addr), [int(want)])
                r = self.io.read_register(i, int(addr), 1)
            if r is None:
                msgs.append(f"{self.jm.names[i]}: could not read the P gain register")
            elif float(r[0]) != want:
                msgs.append(f"{self.jm.names[i]}: P gain {r[0]} but the sim was trained with {want:g}  <-- MISMATCH "
                            "(run with --set-kp, or tell the sim)")
        for m in msgs:
            self.ui.say("WARNING kp: " + m)
        return msgs

    # ---------------------------------------------------------------- logging
    def open_log(self, header):
        if not self.log_path:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
        self._log_f = open(self.log_path, "w", newline="")
        self._log = csv.writer(self._log_f)
        self._log.writerow(header)

    def log(self, row):
        if self._log is not None:
            self._log.writerow([f"{x:.6g}" if isinstance(x, (float, np.floating)) else x for x in row])

    def close_log(self):
        if self._log_f is not None:
            self._log_f.close()
            self._log_f = None
            self._log = None

    def policy_header(self):
        n = self.jm.names
        return (["t", "tick", "vx_target", "vx_cmd", "phase", "loop_ms", "late", "n_clamped"]
                + [f"obs{i}" for i in range(self.ob.dim)] + [f"act_{x}" for x in n]
                + [f"tgt_{x}" for x in n] + [f"q_{x}" for x in n] + [f"qd_{x}" for x in n]
                + ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z", "g_x", "g_y", "g_z", "tilt_deg"])

    # ---------------------------------------------------------------- phases
    def startup(self, ping=True):
        if ping:
            missing = [self.jm.names[i] for i in np.flatnonzero(self.mask) if not self.io.ping(i)]
            if missing:
                raise Fault(f"servos not answering: {missing}")
        self.read_joints()
        self.read_imu(reset=True)

    def torque_on(self):
        self.io.hold_current(self.mask)
        self.io.sleep(0.05)
        self.io.torque(True, self.mask)

    def ramp_to(self, q_goal, seconds=2.0, max_speed=0.5, tilt_check=False):
        """Linear move from the measured pose to q_goal at 50 Hz (>= seconds, <= max_speed rad/s)."""
        q0, _ = self.read_joints()
        q_goal = np.asarray(q_goal, float)
        dist = float(np.max(np.abs(q_goal - q0)[self.mask])) if self.mask.any() else 0.0
        T = max(seconds, dist / max_speed)
        n = max(1, int(round(T / self.dt)))
        t_next = self.io.now()
        for k in range(1, n + 1):
            self.send(q0 + (q_goal - q0) * k / n, slow=True)
            t_next += self.dt
            self.io.sleep(t_next - self.io.now())
            self.read_joints()
            self.read_imu()
            self.check_faults(tilt_check=tilt_check)
        return self.q

    def settle(self, seconds=0.3):
        """Keep holding the last targets for a moment, then start the gravity estimate from
        the mean accelerometer reading (the robot was just put down; one sample can be an impact)."""
        acc = []
        t_next = self.io.now()
        for _ in range(max(1, int(round(seconds / self.dt)))):
            t_next += self.dt
            self.io.sleep(t_next - self.io.now())
            self.read_joints()
            if self.imu_frame is not None:
                a, _ = self.io.read_imu()
                acc.append(self.imu_frame.to_body(a))
        if acc:
            self.grav.reset(np.mean(acc, axis=0))
            self.g_b = self.grav.g.copy()
        return self.g_b

    def policy_step(self, twist, write=True):
        """One 50 Hz tick: sense -> obs -> ONNX -> targets. Returns a dict for logging/tests."""
        q, qd = self.read_joints()
        gyro, grav = self.read_imu()
        obs = self.ob.build(gyro, grav, q, qd, self.last_action, twist, self.tick)
        act = self.policy(obs)
        tgt = self.home + self.c["action_scale"] * act.astype(float)
        out = dict(obs=obs, action=act, phase=self.ob.phase(self.tick), q=q, qd=qd)
        self.last_action = act.copy()
        self.tick += 1
        if write:
            out["target"], out["n_clamped"] = self.send(tgt)
        else:
            out["target"], out["n_clamped"] = tgt, 0
        return out

    def run_policy(self, duration=None, command_fn=None, keyboard=None, max_ticks=None, on_tick=None):
        """Policy loop. command_fn(t) -> target vx (sim/tests); keyboard for 'walk'.
        Returns (reason, stats). Raises Fault on a safety stop."""
        self.tick = 0
        self.last_action = np.zeros(self.jm.n, np.float32)
        self.ramp.current = self.ramp.target = 0.0
        self.ramp._k = 0
        t0 = self.io.now()
        t_next = t0
        last_report = t0
        quit_req = False
        zero_since = None
        reason = "duration"
        while True:
            t_start = self.io.now()
            t = t_start - t0
            if duration is not None and t >= duration:
                break
            if max_ticks is not None and self.tick >= max_ticks:
                break
            if command_fn is not None:
                self.ramp.set_target(command_fn(t))
            if keyboard is not None:
                for k in keyboard.keys():
                    if k in ("up", "w"):
                        self.ramp.bump(+0.05)
                    elif k in ("down", "s"):
                        self.ramp.bump(-0.05)
                    elif k == " ":
                        self.ramp.set_target(0.0)
                    elif k == "q":
                        self.ramp.set_target(0.0)
                        quit_req = True
                        self.ui.say("quit: ramping the speed to 0, then stopping")
            vx = self.ramp.tick()
            if quit_req:
                if vx == 0.0:
                    zero_since = t if zero_since is None else zero_since
                    if t - zero_since >= 1.0:
                        reason = "quit"
                        break
            twist = np.array([vx, 0.0, 0.0])
            r = self.policy_step(twist)
            self.check_faults(tilt_check=True)
            work_ms = 1000 * (self.io.now() - t_start)
            late = int(t_start - t_next > 0.005 or work_ms > 1000 * self.dt)
            self.late += late
            self.worst_ms = max(self.worst_ms, work_ms)
            a, w, g = self.accel_b, self.gyro_b, self.g_b
            self.log([t, self.tick - 1, self.ramp.target, vx, r["phase"], work_ms, late, r["n_clamped"],
                      *r["obs"], *r["action"], *r["target"], *r["q"], *r["qd"], *a, *w, *g, tilt_deg(g)])
            if on_tick is not None:
                on_tick(self, r)
            if self.verbose and t_start - last_report >= 2.0:
                p, rl = pitch_roll_deg(g)
                self.ui.say(f"t {t:6.1f}s  vx target {self.ramp.target:.2f} cmd {vx:.2f}  pitch {p:+5.1f} roll {rl:+5.1f}  "
                            f"late loops {self.late}  worst {self.worst_ms:.1f} ms  clamped {self.clamped}")
                last_report = t_start
            t_next += self.dt
            slack = t_next - self.io.now()
            if slack > 0:
                self.io.sleep(slack)
            else:
                t_next = self.io.now()  # fell behind: do not try to catch up with a burst
        return reason, dict(ticks=self.tick, late=self.late, worst_ms=self.worst_ms, clamped=self.clamped)

    def stop_sequence(self, reason, choice=None):
        """Hold the current pose, then ramp to HOME or release torque on confirm."""
        self.ui.say(f"\n*** STOP: {reason}")
        try:
            q = self.q.copy()
            self.send(q)
        except Exception as e:  # noqa: BLE001
            self.ui.say(f"could not hold the pose ({e}); releasing torque")
            choice = "r"
        if choice is None:
            choice = self.ui.ask("Robot is HOLDING its pose. [h] ramp to HOME first, [Enter] release torque:", "r")
        if choice == "h":
            try:
                self.ramp_to(self.home, seconds=2.0)
            except Fault as e:
                self.ui.say(f"stopped the ramp: {e}")
            if self.ui.ask("At HOME. Hold the robot, then press Enter to release torque:", "r") == "k":
                return
        self.io.torque(False, self.mask)
        self.ui.say("torque released")


# =============================================================================
# modes
# =============================================================================
def _need(jm: JointMap, mask=None):
    probs = jm.problems(mask)
    if probs:
        msg = "robot_map.json is not complete, refusing to move:\n  " + "\n  ".join(probs)
        raise MapError(msg)


def mode_check(io: RobotIO, jm: JointMap, c: dict, rmap: dict, args, ui):
    """No torque change, no motion: angles vs HOME / reference pose and IMU at ~5 Hz."""
    if args.setup:
        return check_setup(io, jm, c, rmap, args, ui)
    known = jm.active & np.array([i is not None for i in jm.ids])
    timing = io.bus_timing(known, 100)
    if timing:
        ui.say(f"Servo read time per tick over 100 ticks (the policy step is {1000 * c['control_dt_s']:.0f} ms):")
        for k, (mean_ms, max_ms) in timing.items():
            ui.say(f"  {k:44s} mean {mean_ms:5.2f} ms   max {max_ms:5.2f} ms")
        ui.say("  (the policy tick also writes one sync-move packet, reads the IMU and one servo's temperature and runs "
               "the network: keep the reads under ~10 ms)")
    frame = ImuFrame(rmap["imu"]["up"], rmap["imu"]["fwd"], rmap["imu"].get("level_accel")) if rmap["imu"].get("up") and rmap["imu"].get("fwd") else None
    est = GravityEstimator("accel")
    home = np.asarray(c["home_rad"])
    ref = np.asarray(c["ref_pose"]["q_rad"])
    n = 0
    t_next = io.now()
    try:
        while args.max_ticks is None or n < args.max_ticks:
            steps = io.read_steps(known)
            q = jm.steps_to_rad(steps)
            a, w = io.read_imu()
            lines = ["", f"{'joint':16s} {'id':>4s} {'steps':>7s} {'deg vs HOME':>12s} {'deg vs REF':>11s}"]
            for i, name in enumerate(jm.names):
                s = steps[i]
                rel = "?" if np.isnan(q[i]) else f"{math.degrees(q[i] - home[i]):+8.1f}"
                rr = "?" if np.isnan(q[i]) else f"{math.degrees(q[i] - ref[i]):+8.1f}"
                st = "-" if np.isnan(s) else f"{s:7.0f}"
                flag = "" if jm.confirmed[i] else "  (unconfirmed)"
                lines.append(f"{name:16s} {str(jm.ids[i]):>4s} {st:>7s} {rel:>12s} {rr:>11s}{flag}")
            if frame is not None:
                ab, wb = frame.to_body(a), frame.to_body(w)
                g = est.update(ab, wb, 0.2)
                p, r = pitch_roll_deg(g)
                lines.append(f"gravity (body) {np.round(g, 3)}  pitch {p:+.1f} deg (+ = leaning FORWARD)  "
                             f"roll {r:+.1f} deg (+ = leaning LEFT)  gyro {np.round(np.degrees(wb), 1)} deg/s"
                             + ("" if rmap["imu"].get("confirmed") else "  (IMU axes unconfirmed)"))
            else:
                lines.append(f"IMU (chip axes): accel {np.round(a, 3)} g  gyro {np.round(np.degrees(w), 1)} deg/s")
            ui.say("\n".join(lines))
            n += 1
            t_next += 0.2
            io.sleep(t_next - io.now())
    except KeyboardInterrupt:
        pass
    return 0


# ----------------------------------------------------------------------------- guided setup
FLAT_BOARD_OPTIONS = [
    (up_s, fwd, f"board {'face up' if up_s > 0 else 'UPSIDE DOWN'}, chip {lab} points forward")
    for up_s in (1, -1)
    for fwd, lab in (((1, 0, 0), "+x"), ((0, 1, 0), "+y"), ((-1, 0, 0), "-x"), ((0, -1, 0), "-y"))
]


def _imu_samples(io, seconds, rate=100.0):
    acc, gyr, ts = [], [], []
    t_next = io.now()
    for _ in range(max(1, int(seconds * rate))):
        a, w = io.read_imu()
        acc.append(a)
        gyr.append(w)
        ts.append(io.now())
        t_next += 1.0 / rate
        io.sleep(t_next - io.now())
    return np.array(acc), np.array(gyr), np.array(ts)


def solve_imu_mount(a_up, a_tilt, gyro_rot):
    """Upright accel (chip axes), accel after a forward tilt, integrated gyro during the tilt
    -> (up, fwd, label, report). Snaps to the 8 flat-board mounts."""
    up_m = a_up / np.linalg.norm(a_up)  # a still accelerometer reads +1 g along physical UP
    at = a_tilt / np.linalg.norm(a_tilt)
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(at @ up_m)))))
    d = at - up_m * float(at @ up_m)
    fwd_m = -d / max(np.linalg.norm(d), 1e-9)  # leaning forward: the reading gains a BACKWARD component
    best = max(FLAT_BOARD_OPTIONS, key=lambda o: up_m @ np.array([0, 0, o[0]]) + fwd_m @ np.array(o[1]))
    up = np.array([0.0, 0.0, float(best[0])])
    fwd = np.array(best[1], float)
    y = np.cross(up, fwd)  # body +y (left); a forward (nose-down) tilt is + rotation about it
    rep = dict(
        tilt_deg=tilt,
        up_err_deg=math.degrees(math.acos(max(-1.0, min(1.0, float(up_m @ up))))),
        fwd_err_deg=math.degrees(math.acos(max(-1.0, min(1.0, float(fwd_m @ fwd))))),
        gyro_pitch_deg=math.degrees(float(gyro_rot @ y)),
    )
    rep["ok"] = (15 <= tilt <= 70 and rep["up_err_deg"] < 15 and rep["fwd_err_deg"] < 30
                 and rep["gyro_pitch_deg"] > 0.4 * tilt)
    return up, fwd, best[2], rep


def setup_imu(io, ui):
    ui.say("\n== IMU. Stand the robot UPRIGHT on the table and keep it still.")
    ui.ask("   Press Enter, then do not touch it for 2 s:")
    io.calibrate_imu(1.0)
    a, _, _ = _imu_samples(io, 1.0)
    a_up = a.mean(0)
    ui.ask("   Press Enter, then within 2 s TILT IT FORWARD (nose down) by about 30 deg and HOLD it still:")
    a, w, ts = _imu_samples(io, 5.0)
    rot = (w[1:] * np.diff(ts)[:, None]).sum(0)
    a_tilt = a[-50:].mean(0)
    up, fwd, label, rep = solve_imu_mount(a_up, a_tilt, rot)
    ui.say(f"   found: {label}  (tilt {rep['tilt_deg']:.0f} deg; mount off flat by {rep['up_err_deg']:.1f} deg; "
           f"forward off by {rep['fwd_err_deg']:.0f} deg; gyro saw {rep['gyro_pitch_deg']:+.0f} deg of forward pitch)")
    if rep["up_err_deg"] > 5:
        ui.say("   NOTE: the board is not flat to within 5 deg (or the table is not level). The sim assumes a flat board.")
    if not rep["ok"]:
        ui.say("   IMU check FAILED (tilt too small/large, mount not one of the 8 flat options, or the gyro "
               "disagrees with the accelerometer). Not saved; repeat this step.")
        return None
    return {"up": up.tolist(), "fwd": fwd.tolist(), "confirmed": True, "_found": label}


# ----------------------------------------------------------------------------- feet-flat check: kinematics
def quat_mat(q):
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def axis_rot(axis, a):
    k = np.asarray(axis, float)
    k = k / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * (K @ K)


def trunk_pitch_roll(up):
    """Trunk pitch / roll (rad) for a world-UP vector seen in the trunk frame (same signs as
    pitch_roll_deg: pitch > 0 = leaning forward, roll > 0 = leaning to the robot's left)."""
    u = np.asarray(up, float)
    return np.array([math.atan2(-u[0], u[2]), math.atan2(-u[1], u[2])])


class LegKinematics:
    """Trunk frame -> sole frame of each foot, from policy_constants.json feet_kinematics (numpy only)."""

    def __init__(self, c: dict):
        fk = c["feet_kinematics"]
        self.legs = {}
        for side, leg in fk["legs"].items():
            bodies = [(np.array(b["pos"], float), quat_mat(b["quat"]), int(b["joint_index"]), np.array(b["axis"], float),
                       np.array(b["joint_pos"], float), b["joint"]) for b in leg["bodies"]]
            self.legs[side] = (bodies, np.array(leg["site_pos"], float), quat_mat(leg["site_quat"]))
        self.joint_idx = [b[2] for side in ("left", "right") for b in self.legs[side][0]]

    def sole(self, side, q):
        bodies, sp, sR = self.legs[side]
        R, p = np.eye(3), np.zeros(3)
        for pos, Rb, ji, ax, jp, _ in bodies:
            p = p + R @ pos
            R = R @ Rb
            Rj = axis_rot(ax, float(q[ji]))
            p = p + R @ (jp - Rj @ jp)
            R = R @ Rj
        return R @ sR, p + R @ sp

    def joint_axes(self, q):
        """{joint index: hinge axis in the trunk frame} at pose q."""
        out = {}
        for side in ("left", "right"):
            R = np.eye(3)
            for _, Rb, ji, ax, _, _ in self.legs[side][0]:
                R = R @ Rb
                out[ji] = R @ (ax / np.linalg.norm(ax))
                R = R @ axis_rot(ax, float(q[ji]))
        return out

    def metrics(self, q, up_meas=None):
        """Feet-flat numbers for one pose: trunk pitch/roll predicted from each sole (rad; a flat
        sole's normal IS world up), the IMU's, left-minus-right sole height along the sole normal (m)
        and the left-vs-right sole tilt mismatch (pitch, roll; rad)."""
        RL, pL = self.sole("left", q)
        RR, pR = self.sole("right", q)
        nL, nR = RL[:, 2], RR[:, 2]
        n = (nL + nR) / np.linalg.norm(nL + nR)
        out = dict(left=trunk_pitch_roll(nL), right=trunk_pitch_roll(nR), dz=float((pL - pR) @ n))
        out["mismatch"] = out["left"] - out["right"]
        if up_meas is not None:
            out["imu"] = trunk_pitch_roll(up_meas)
        return out


# ----------------------------------------------------------------------------- guided setup helpers
def _still_average(io, read, deg_per_unit, seconds=2.0, rate=25.0, tol_deg=0.5):
    """Average read() (1-D array, NaN = no reading) and the accelerometer over `seconds`.
    -> (mean, moved_deg per entry (peak to peak), accel mean in chip axes, ok)."""
    vals, acc = [], []
    t_next = io.now()
    for _ in range(max(2, int(round(seconds * rate)))):
        vals.append(np.asarray(read(), float))
        acc.append(np.asarray(io.read_imu()[0], float))
        t_next += 1.0 / rate
        io.sleep(t_next - io.now())
    v = np.array(vals)
    seen = ~np.all(np.isnan(v), axis=0)
    mean = np.full(v.shape[1], np.nan)
    moved = np.zeros(v.shape[1])
    if seen.any():
        mean[seen] = np.nanmean(v[:, seen], axis=0)
        moved[seen] = (np.nanmax(v[:, seen], axis=0) - np.nanmin(v[:, seen], axis=0)) * np.asarray(deg_per_unit, float)[seen]
    tol = np.maximum(tol_deg, 2.0 * np.asarray(deg_per_unit, float) + 1e-9)  # SCS0009: 1 step = 0.29 deg
    return mean, moved, np.mean(acc, axis=0), bool(np.all(moved <= tol))


def _hold_still(io, ui, read, deg_per_unit, labels, what, seconds=2.0, tries=3):
    """Ask for a pose, average ~2 s, reject if anything moved more than 0.5 deg. -> (mean, accel) or None."""
    for k in range(tries):
        ui.ask(f"   Hold it there and press Enter, then keep it STILL for {seconds:.0f} s:")
        mean, moved, acc, ok = _still_average(io, read, deg_per_unit, seconds)
        if ok:
            ui.say(f"   {what}: ok (largest motion during the {seconds:.0f} s: {np.max(moved):.2f} deg)")
            return mean, acc
        bad = ", ".join(f"{labels[i]} {moved[i]:.1f}" for i in np.argsort(-moved)[:3] if moved[i] > 0.5)
        ui.say(f"   MOVED during the reading ({bad} deg; limit 0.5 deg). Rest your elbows on the table and try again"
               + (f" ({tries - k - 1} tries left)." if k < tries - 1 else "."))
    return None


def _raw_reader(io, servo, ids):
    ids = list(ids)

    def read():
        r = io.read_raw_many(servo, ids)
        return np.array([np.nan if r.get(i) is None else float(r[i]) for i in ids])
    return read


def _wait_motion(io, servo, ids, base, min_steps, ui, timeout=25.0, settle_s=0.6, rate=20.0):
    """Wait until one servo moved >= min_steps from base and holds still; -> (sid, delta, moved_others)."""
    t0 = io.now()
    hist = []
    while io.now() - t0 < timeout:
        cur = io.read_raw_many(servo, ids)
        dl = {sid: cur[sid] - base[sid] for sid in ids if cur.get(sid) is not None and base.get(sid) is not None}
        if dl:
            sid = max(dl, key=lambda k: abs(dl[k]))
            hist.append((io.now(), sid, dl[sid]))
            if abs(dl[sid]) >= min_steps:
                recent = [h for h in hist if h[0] >= io.now() - settle_s]
                if (recent and hist[0][0] <= io.now() - settle_s and all(h[1] == sid for h in recent)
                        and max(h[2] for h in recent) - min(h[2] for h in recent) <= 0.15 * min_steps):
                    others = {k: round(v) for k, v in dl.items() if k != sid and abs(v) > 0.3 * min_steps}
                    return sid, dl[sid], others
        io.sleep(1.0 / rate)
    return None


def _wait_back(io, servo, sid, base_val, tol_steps, timeout=20.0):
    t0 = io.now()
    while io.now() - t0 < timeout:
        v = io.read_raw(servo, sid)
        if v is not None and abs(v - base_val) <= tol_steps:
            return True
        io.sleep(0.05)
    return False


def feet_flat_check(io, jm, c, ui, frame, tol_deg=1.0):
    """Feet-flat consistency CHECK (verification after zeroing, no correction): the robot stands on a
    flat table with both soles flat. Forward kinematics from the measured leg angles predicts the trunk
    pitch/roll relative to each sole (a flat sole's normal is world up); the IMU measures it. The residual
    is the leg-chain zero error (hip_pitch+knee+ankle sum for pitch, hip_roll for roll) plus any IMU tilt.
    Also prints the left-right sole height difference and sole tilt mismatch. -> metrics dict or None."""
    kin = LegKinematics(c)
    legs = np.zeros(jm.n, bool)
    legs[kin.joint_idx] = True
    probs = jm.problems(legs, need_confirmed=False)
    if probs:
        ui.say("   feet-flat check skipped: leg sign/zero not known yet (" + "; ".join(probs) + ")")
        return None
    ui.say("   Stand the robot on the table, BOTH FEET FLAT (press down lightly so each whole sole touches), legs about "
           "straight, trunk upright.")
    got = _hold_still(io, ui, lambda: io.read_steps(legs), np.degrees(jm.rad_per_step), jm.names, "feet-flat pose")
    if got is None:
        ui.say("   feet-flat check skipped (no still reading)")
        return None
    steps, acc = got
    q = np.asarray(c["home_rad"], float).copy()
    q[legs] = jm.steps_to_rad(steps)[legs]
    a = frame.to_body(acc)
    mt = kin.metrics(q, a / np.linalg.norm(a))
    D = np.degrees
    rl, rr = D(mt["left"] - mt["imu"]), D(mt["right"] - mt["imu"])
    mm = D(mt["mismatch"])
    ui.say(f"   trunk pitch/roll (deg) from the left sole {D(mt['left'][0]):+5.2f} {D(mt['left'][1]):+5.2f}, right sole "
           f"{D(mt['right'][0]):+5.2f} {D(mt['right'][1]):+5.2f}, IMU {D(mt['imu'][0]):+5.2f} {D(mt['imu'][1]):+5.2f}")
    ui.say(f"   residual (sole - IMU): left pitch {rl[0]:+5.2f} roll {rl[1]:+5.2f}, right pitch {rr[0]:+5.2f} roll {rr[1]:+5.2f} deg")
    ui.say(f"   left-right: sole height {1000 * mt['dz']:+5.2f} mm, sole tilt mismatch pitch {mm[0]:+5.2f} roll {mm[1]:+5.2f} deg")
    bad = [lab for lab, v in (("left pitch", rl[0]), ("left roll", rl[1]), ("right pitch", rr[0]), ("right roll", rr[1]),
                              ("left-right pitch", mm[0]), ("left-right roll", mm[1])) if abs(v) > tol_deg]
    mt.update(residual_left_deg=rl, residual_right_deg=rr, mismatch_deg=mm, warn=bad)
    if bad:
        ui.say(f"   WARNING: over {tol_deg:g} deg: {bad}. Pitch = the hip_pitch+knee+ankle zeros of that leg (or the IMU's "
               "pitch); roll = that hip_roll zero (or the IMU's roll); left-right = the legs disagree with each other. "
               "Check the feet were flat, then redo the reference pose.")
    else:
        ui.say(f"   feet-flat check OK (all within {tol_deg:g} deg)")
    return mt


def check_setup(io, jm, c, rmap, args, ui):
    """Guided setup: bus scan -> IMU mount -> reference pose (zeros, ~2 s still average) -> direction
    check (signs) -> feet-flat check (verifies the zeros) -> write on 'y'."""
    rp = c["ref_pose"]
    ref = np.asarray(rp["q_rad"])
    dirs = c["joint_directions"]
    ui.say("Guided setup (about 10 minutes). Nothing moves by itself; you move the robot by hand. Ctrl+C aborts; "
           "nothing is written until the end.")
    st_known = {jm.ids[i] for i in range(jm.n) if jm.servo[i] == "st3215" and jm.ids[i] is not None}
    by_bus = io.scan_buses(range(0, args.scan_max + 1))
    if by_bus is not None:  # two UARTs: the bus says which servo type an ID is
        st_ids = sorted(by_bus.get("st3215", []))
        head_ids = sorted(by_bus.get(HEAD_SERVO, []))
        found = sorted(set(st_ids) | set(head_ids))
        ui.say(f"servos answering:\n  ST3215 bus (legs/neck): {st_ids}\n"
               f"  SCS0009 bus (expected: 3 head servos + jaw): {head_ids}")
    else:
        found = io.scan(range(0, args.scan_max + 1))
        st_ids = sorted(i for i in found if i in st_known or 1 <= i <= 11)
        head_ids = sorted(i for i in found if i not in st_ids)
        ui.say(f"servos answering: {found}\n  leg/neck (ST3215): {st_ids}\n  others (expected: 3 head SCS0009 + jaw): {head_ids}")
    missing = sorted(st_known - set(found))
    if missing:
        ui.say(f"  WARNING: mapped ST3215 IDs not answering: {missing}")
    head_ok = getattr(io, "has_head_driver", False)
    if not head_ok:
        ui.say("  NOTE: no scs0009.py driver found next to harness.py: the head joints are skipped here and will be "
               "held at HOME (the policy was trained WITH a moving head).")
    if ui.ask("Turn torque OFF on all these servos now (hold the robot)? [Y/n]", "y") != "n":
        io.torque_ids("st3215", st_ids, False)
        if head_ok:
            io.torque_ids("scs0009", head_ids, False)

    imu_fix = None
    if args.only in (None, "imu"):
        imu_fix = setup_imu(io, ui)
    fixes = {}
    if args.only in (None, "joints"):
        ui.say(f"\n== REFERENCE POSE '{rp['name']}' ({rp['picture']}): sets every servo's zero.\n   {rp['instructions']}")
        all_ids = [("st3215", sid) for sid in st_ids] + ([("scs0009", sid) for sid in head_ids] if head_ok else [])
        sc_dps = math.degrees(jm._rps(HEAD_SERVO)) if head_ok else 1.0

        def read_all():
            a = _raw_reader(io, "st3215", st_ids)()
            b = _raw_reader(io, "scs0009", head_ids)() if head_ok and head_ids else np.zeros(0)
            return np.concatenate([a, b])

        dps = np.array([360.0 / 4096 if s == "st3215" else sc_dps for s, _ in all_ids])
        got = _hold_still(io, ui, read_all, dps, [f"ID {sid}" for _, sid in all_ids], "reference pose")
        if got is None:
            ui.say("Could not get a still reading of the reference pose: nothing written. Rest the robot against "
                   "something solid and run again.")
            return 1
        mean = got[0]
        ref_st = {sid: (None if np.isnan(mean[k]) else float(mean[k])) for k, (s, sid) in enumerate(all_ids) if s == "st3215"}
        ref_head = {sid: (None if np.isnan(mean[k]) else float(mean[k])) for k, (s, sid) in enumerate(all_ids) if s != "st3215"}

        ui.say("\n== DIRECTION CHECK (about 2 minutes): the only way to learn which way each servo counts.\n"
               "   For each joint: from the reference pose move ONLY that joint 20-30 deg the way it says, hold it a "
               "second, then put it back.")
        names = [n for n in jm.names if (args.joints is None or n in args.joints)]
        for name in names:
            i = jm.names.index(name)
            servo = jm.servo[i]
            if servo == HEAD_SERVO and not head_ok:
                continue
            ids, base_ref = (st_ids, ref_st) if servo == "st3215" else (head_ids, ref_head)
            rps = jm.rad_per_step[i]
            if np.isnan(rps):
                ui.say(f"{name}: servo_types.{servo} unknown, skipped")
                continue
            want = jm.ids[i]
            preset = jm.joints[i].get("sign")
            if getattr(args, "keep_signs", False) and preset in (1, -1) and want is not None:
                if base_ref.get(want) is None:
                    ui.say(f"\n-- {name} (servo ID {want}): no reading in the reference pose; skipped")
                    continue
                zero = base_ref[want] - preset * ref[i] / rps
                fixes[name] = {"sign": int(preset), "zero_steps": round(float(zero), 1), "sign_zero_confirmed": True}
                ui.say(f"\n-- {name} (servo ID {want}): sign {preset:+d} from robot_map.json (--keep-signs), "
                       f"zero_steps {zero:.1f}; no move needed")
                continue
            if getattr(args, "motor_dirs", False) and want is not None:
                words = dirs[name]["positive_moves"]
                probe = {"head_front": "front of the head", "head_left": "LEFT side of the head (robot's left)"}.get(
                    dirs[name]["probe"], dirs[name]["probe"])
                if base_ref.get(want) is None or io.read_raw(servo, want) is None:
                    ui.say(f"\n== {name} (servo ID {want}): no reading; skipped")
                    continue
                cur = float(io.read_raw(servo, want))
                amp = math.radians(15) / rps
                m1 = np.zeros(len(jm.names), bool)
                m1[i] = True
                tgt = np.full(len(jm.names), np.nan)
                ui.say(f"\n== {name} (servo ID {want}): it will turn BY ITSELF about 15 deg, hold 2 s, then go back. "
                       f"Watch the {probe}.")
                ui.ask("   Robot hanging, hands clear of this joint? Press Enter to move it:")
                moved = None
                try:
                    tgt[i] = cur
                    io.write_steps(tgt, m1, slow=True)
                    io.torque(True, m1)
                    tgt[i] = cur + amp
                    io.write_steps(tgt, m1, slow=True)
                    io.sleep(2.0)
                    moved = io.read_raw(servo, want)
                    tgt[i] = cur
                    io.write_steps(tgt, m1, slow=True)
                    io.sleep(1.0)
                finally:
                    io.torque(False, m1)
                if moved is None or abs(moved - cur) < 0.3 * amp:
                    ui.say(f"   the servo did not turn (read {moved}); skipped")
                    continue
                ans = ui.ask(f"   Did the {probe} move {words}? [y] yes, [n] no, the other way, [Enter] not sure (skip):", "")
                if ans not in ("y", "n"):
                    ui.say("   skipped")
                    continue
                sign = 1 if ans == "y" else -1  # it was driven to MORE steps
                zero = base_ref[want] - sign * ref[i] / rps
                fixes[name] = {"sign": sign, "zero_steps": round(float(zero), 1), "sign_zero_confirmed": True,
                               "id_confirmed": True}  # this ID turned and the user saw this joint move
                ui.say(f"   ID {want}: sign {sign:+d}, zero_steps {zero:.1f}")
                continue
            while True:
                base = io.read_raw_many(servo, ids)  # joint still in the reference pose
                words = dirs[name]["positive_moves"]
                if name.endswith("_knee"):  # the stored hint was worked out at HOME; from straight legs:
                    words = words.split(" (")[0] + (" (the knee bends BACKWARD, bird-style)" if words.startswith("FORWARD")
                                                    else " (the knee bends FORWARD, human-style)")
                sid_txt = f"servo ID {want}" if want is not None else "servo ID unknown"
                ui.say(f"\n== {name} ({sid_txt}): move it so that the {dirs[name]['probe']} moves {words}, and hold it.")
                ui.ask("   Get your hands on that joint, press Enter, then move it 20-30 deg and hold it still (60 s):")
                res = _wait_motion(io, servo, ids, base, math.radians(10) / rps, ui, timeout=60.0)
                if res is None:
                    ui.say("   no clear single-joint motion seen; skipped (run again with --only joints --joints " + name + ")")
                    break
                sid, d, others = res
                min_st = math.radians(10) / rps
                if want is not None and sid != want and abs(others.get(want, 0)) >= min_st:
                    # the expected servo moved clearly too (e.g. a leg bumped while turning the head): use it
                    ui.say(f"   NOTE: ID {sid} moved most, but ID {want} ({name}) moved {others[want]:+d} steps too: using ID {want}")
                    others = {k: v for k, v in others.items() if k != want}
                    others[sid] = round(d)
                    sid, d = want, float(res[2][want])
                if others:
                    ui.say(f"   NOTE: other servos moved too: {others} (move only one joint)")
                if want is not None and sid != want and jm.id_confirmed[i]:
                    ui.say(f"   STOP: you moved {name}, but servo ID {sid} moved, not ID {want} as robot_map.json says "
                           "(id_confirmed from the photos).\n   Either a different joint was moved, or the wiring and "
                           "the photo disagree. IDs are NOT rewritten automatically.")
                    ui.say("   now put it back to the reference pose")
                    _wait_back(io, servo, sid, base[sid], math.radians(4) / rps)
                    if ui.ask(f"   [r] retry {name}, [Enter] stop setup (nothing written):", "") == "r":
                        continue
                    ui.say("Setup stopped, nothing written. Check which servo sits in that joint; if the photo was "
                           f"wrong, set {name}'s id in robot_map.json by hand and run setup again.")
                    return 4
                break
            if res is None:
                continue
            sign = 1 if d > 0 else -1
            if base_ref.get(sid) is None:
                ui.say(f"   ID {sid} had no reading in the reference pose; skipped")
                continue
            zero = base_ref[sid] - sign * ref[i] / rps
            fixes[name] = {"sign": sign, "zero_steps": round(float(zero), 1), "sign_zero_confirmed": True}
            if want != sid:  # head joints (no ID in the map yet) or an unconfirmed ID
                fixes[name].update(id=sid, id_confirmed=True)
                ui.say(f"   new ID for {name}: {want} -> {sid}")
            old = {k: jm.joints[i][k] for k in ("sign", "zero_steps")}
            chg = {k: (old[k], fixes[name][k]) for k in old if old[k] != fixes[name][k]}
            ui.say(f"   ID {sid} OK, moved {d:+.0f} steps -> sign {sign:+d}, zero_steps {zero:.1f}"
                   + (f"   (was {chg})" if chg else "   (matches robot_map.json)"))
            ui.say("   now put it back to the reference pose")
            _wait_back(io, servo, sid, base[sid], math.radians(4) / rps)
        used = {}
        for name, f in fixes.items():
            i = jm.names.index(name)
            used.setdefault((jm.servo[i], f.get("id", jm.ids[i])), []).append(name)
        for (servo, sid), ns in used.items():
            if len(ns) > 1:
                ui.say(f"ERROR: ID {sid} was found for {ns}: not confirmed, redo these joints")
                for n_ in ns:
                    fixes[n_]["sign_zero_confirmed"] = False

    if args.only in (None, "flat"):
        m_new = _map_with(rmap, fixes, imu_fix)
        imu_m = m_new["imu"]
        ui.say("\n== FEET-FLAT CHECK (verifies the zeros; corrects nothing)")
        if imu_m.get("up") is None or not (imu_m.get("confirmed") or imu_fix):
            ui.say("   skipped: the IMU mount is not confirmed (run the IMU step).")
        else:
            jm_new = JointMap(m_new, c, use_head=jm.use_head)
            io.bind(jm_new)
            try:
                feet_flat_check(io, jm_new, c, ui, ImuFrame(imu_m["up"], imu_m["fwd"]), tol_deg=args.flat_tol_deg)
            finally:
                io.bind(jm)

    if not fixes and imu_fix is None:
        ui.say("nothing to write")
        return 0
    ui.say("\nProposed robot_map.json changes:")
    for n_, f in fixes.items():
        ui.say(f"  {n_:16s} {f}")
    if imu_fix:
        ui.say(f"  imu: up {imu_fix['up']} fwd {imu_fix['fwd']}  ({imu_fix['_found']})")
    if ui.ask("Write them to robot_map.json? [y/N]", "n") == "y":
        _write_map(args.map, fixes, imu_fix)
        ui.say("Now run 'python3 harness.py check' with the robot in the reference pose: every joint should read "
               "within ~1 deg of 0 in the 'deg vs REF' column.")
    return 0


def _map_with(rmap, fixes, imu_fix=None):
    import copy

    m = copy.deepcopy(rmap)
    for j in m["joints"]:
        if j["name"] in fixes:
            j.update(fixes[j["name"]])
    if imu_fix:
        m["imu"].update({k: v for k, v in imu_fix.items() if not k.startswith("_")})
    return m


def _write_map(path, fixes, imu_fix=None):
    m = _map_with(load_json(path), fixes, imu_fix)
    with open(path, "w") as f:
        json.dump(m, f, indent=1)
        f.write("\n")
    print("updated", path)


def mode_calibrate(io, jm, c, rmap, args, ui, h: Harness):
    """Robot in the air: per joint, sine sweeps then steps around HOME; log cmd vs measured."""
    legs = [n for n, s in zip(jm.names, jm.servo) if s == "st3215" and n != "neck_pitch"]
    joints = args.joints or legs
    swept = np.array([n in joints for n in jm.names])
    body = np.array([s != HEAD_SERVO for s in jm.servo])  # the other legs/neck hold HOME
    h.mask = (swept if args.only_swept else (swept | body)) & jm.active
    _need(jm, h.mask)
    ui.ask("Robot HELD IN THE AIR (feet free)? Press Enter to turn torque on and move slowly to HOME:")
    h.startup()
    h.check_gains(set_kp=args.set_kp)
    h.torque_on()
    h.ramp_to(h.home, seconds=3.0)
    amp = math.radians(args.amp_deg)
    freqs = [float(f) for f in args.freqs.split(",")]
    rate = args.rate
    h.open_log(["t", "joint", "segment", "cmd_rad", "meas_rad", "meas_steps", "speed", "load", "volt", "temp", "loop_ms"])
    t0 = io.now()
    hot = 0
    try:
        for name in joints:
            i = jm.names.index(name)
            segs = []
            for f in freqs:
                segs.append((f"sine_{f:g}Hz", max(3.0 / f, 2.0), lambda t, f=f: amp * math.sin(2 * math.pi * f * t)))
            for s in (+1, -1):
                segs.append((f"step_{'+' if s > 0 else '-'}", 1.0, lambda t, s=s: s * amp))
                segs.append(("step_0", 1.0, lambda t: 0.0))
            ui.say(f"{name}: {', '.join(s[0] for s in segs)}")
            for seg, T, fn in segs:
                ts = io.now()
                t_next = ts
                while True:
                    tl = io.now()
                    t = tl - ts
                    if t >= T:
                        break
                    tgt = h.home.copy()
                    tgt[i] += fn(t)
                    h.send(tgt)
                    st = io.read_status(i) or {}
                    pos = st.get("pos")
                    meas = float(jm.steps_to_rad(np.where(np.arange(jm.n) == i, pos if pos is not None else np.nan, np.nan))[i])
                    h.log([tl - t0, name, seg, tgt[i], meas, pos, st.get("speed"), st.get("load"), st.get("volt"),
                           st.get("temp"), 1000 * (io.now() - tl)])
                    hot = hot + 1 if (st.get("temp") is not None and st["temp"] > h.max_temp) else 0
                    if hot >= 3:  # 3 reads in a row: one garbled reply read 101 C on 2026-12-19
                        raise Fault(f"{name} at {st['temp']} C (3 reads in a row)")
                    if os.path.exists(h.stop_file):
                        raise Fault("stop file")
                    if rate > 0:
                        t_next += 1.0 / rate
                        io.sleep(t_next - io.now())
            h.ramp_to(h.home, seconds=0.5)
    finally:
        h.close_log()
    ui.say(f"log written to {h.log_path}")
    h.stop_sequence("calibration finished", choice=None if not ui.yes else "r")
    return 0


def mode_policy(io, jm, c, rmap, args, ui, h: Harness, walk: bool):
    _need(jm, h.mask)
    if h.imu_frame is None:
        raise MapError("set imu.up / imu.fwd in robot_map.json (and confirm them with 'check')")
    if not rmap["imu"].get("confirmed"):
        raise MapError("imu.confirmed is false in robot_map.json (confirm the gravity printout with 'check')")
    if not jm.use_head:
        ui.say("WARNING: running WITHOUT the head servos. The policy was trained WITH the head (its mass and "
               "motion); the head joints are fed as HOME in the observation and nothing is sent to them.")
    h.startup()
    h.check_gains(set_kp=args.set_kp)
    ui.ask("Hold the robot upright (feet just touching or in the air). Press Enter: torque on, 2 s ramp to HOME.")
    h.torque_on()
    h.ramp_to(h.home, seconds=2.0)
    ui.ask("At HOME. Put the robot down on its feet, keep a hand near it, press Enter to START the policy (Ctrl+C = stop).")
    h.settle(0.3)
    t = tilt_deg(h.g_b)
    if t > h.start_max_tilt:
        raise Fault(f"not upright: tilt {t:.0f} deg > {h.start_max_tilt:.0f}; refusing to start")
    ui.say("policy running" + ("; keys: up/w faster, down/s slower, space = stop walking, q = quit" if walk else "; q = quit"))
    h.open_log(h.policy_header())
    try:
        with Keyboard() as kb:
            reason, stats = h.run_policy(keyboard=kb, duration=args.seconds)
        ui.say(f"policy ended ({reason}); {stats}")
        h.stop_sequence(f"policy ended: {reason}")
    finally:
        h.close_log()
        ui.say(f"log: {h.log_path}")
    return 0


# =============================================================================
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("check", "calibrate", "stand", "walk"))
    ap.add_argument("--onnx", default=None, help="policy file (default: the constants' \"onnx\" next to harness.py)")
    ap.add_argument("--map", default=MAP_PATH)
    ap.add_argument("--constants", default=CONSTANTS_PATH)
    ap.add_argument("--no-head", action="store_true",
                    help="head servos (SCS0009) absent: hold head joints at HOME in the obs, send nothing to them")
    ap.add_argument("--max-speed", type=float, default=0.2, help="walk speed cap, m/s (trained 0..0.25)")
    ap.add_argument("--ramp-step", type=float, default=0.05, help="m/s per ramp step")
    ap.add_argument("--ramp-interval", type=float, default=0.2, help="s between ramp steps")
    ap.add_argument("--gravity", choices=("filter", "accel"), default="filter")
    ap.add_argument("--gravity-tau", type=float, default=1.0, help="complementary-filter time constant, s")
    ap.add_argument("--servo-speed", type=int, default=None,
                    help="ST3215 goal speed while the policy runs (default robot_map policy_write: 0 = no cap). "
                         "3000 for the first runs hanging in a harness")
    ap.add_argument("--set-kp", action="store_true", help="write the sim's P gain into each servo (RAM) before moving")
    ap.add_argument("--seconds", type=float, default=None, help="stop the policy after this long")
    ap.add_argument("--log-dir", default=os.path.join(HERE, "logs"))
    ap.add_argument("--yes", action="store_true", help="answer prompts with their defaults (tests / sim)")
    # wiring (this run only; robot_map.json is not changed)
    ap.add_argument("--st-port", default=None, help="ST3215 legs+neck UART (robot_map ports.st, default /dev/ttyS3)")
    ap.add_argument("--scs-port", default=None, help="SCS0009 head UART (robot_map ports.scs, default /dev/ttyS5)")
    ap.add_argument("--i2c-bus", type=int, default=None, help="MPU6050 I2C bus number N of /dev/i2c-N (robot_map imu.i2c_bus)")
    # check
    ap.add_argument("--setup", action="store_true",
                    help="check: guided setup (bus scan, IMU mount, reference pose, move each joint) -> robot_map.json")
    ap.add_argument("--only", choices=("imu", "joints", "flat"), default=None,
                    help="check --setup: only this part (imu; joints = reference pose + direction check; flat = feet-flat check)")
    ap.add_argument("--flat-tol-deg", type=float, default=3.0,
                    help="check --setup: feet-flat check warns above this residual (deg)")
    ap.add_argument("--scan-max", type=int, default=30, help="check --setup: ping IDs 0..N")
    ap.add_argument("--max-ticks", type=int, default=None)
    # calibrate
    ap.add_argument("--joints", nargs="+", default=None, help="joint names (calibrate / check --setup)")
    ap.add_argument("--motor-dirs", action="store_true",
                    help="check --setup: for joints without a preset sign the servo turns itself ~15 deg (robot "
                         "hanging) and you answer y/n, instead of moving it by hand")
    ap.add_argument("--keep-signs", action="store_true",
                    help="check --setup: joints whose sign is already set in robot_map.json skip the hand move; "
                         "only their zero is taken from the reference pose")
    ap.add_argument("--amp-deg", type=float, default=8.0)
    ap.add_argument("--freqs", default="0.5,1,2,3,4")
    ap.add_argument("--rate", type=float, default=200.0, help="calibrate loop rate, Hz (0 = as fast as the bus allows)")
    ap.add_argument("--only-swept", action="store_true", help="calibrate: torque only the swept joints")
    return ap


def main(argv=None, io: RobotIO | None = None):
    args = build_parser().parse_args(argv)
    c = load_json(args.constants)
    if args.onnx is None:
        args.onnx = os.path.join(HERE, c.get("onnx", "lightdr_749.onnx"))
    rmap = apply_overrides(load_json(args.map), args)
    ui = ConsoleUI(yes=args.yes)
    hip = c["home_rad"][c["joint_names"].index("left_hip_pitch")]
    ui.say(f"policy {os.path.basename(args.onnx)} ({c.get('task_id')}), constants {os.path.basename(args.constants)}, "
           f"HOME left hip pitch {hip:+.4f} rad ({math.degrees(hip):+.1f} deg)")
    if args.mode in ("stand", "walk"):
        _need(JointMap(rmap, c, use_head=not args.no_head))  # refuse BEFORE touching the bus
    if io is None:
        # before ANY port is opened: both UARTs exist and are not the console, the IMU answers
        problems = preflight(rmap, use_head=not args.no_head, say=ui.say)
        if args.mode == "check":
            ui.say(WIRING_REMINDER)
        if problems:
            raise MapError("preflight failed (nothing was opened):\n  " + "\n  ".join(problems))
        sys.path.insert(0, HERE)
        try:
            from robot_io_hw import HardwareRobotIO  # only on the robot
        except ImportError as e:
            raise MapError(f"robot hardware adapter unavailable ({e}). On the robot: pip install pyserial smbus2, "
                           "and put the robot's st3215.py (and scs0009.py if you have it) next to harness.py") from e
        try:
            io = HardwareRobotIO(rmap, use_head=not args.no_head)
        except ImportError as e:
            raise MapError(f"{e}: put the robot's st3215.py next to harness.py (or set bus.driver_dir)") from e
    # facts only the driver knows (SCS0009 resolution) fill nulls; a disagreement is an error
    for servo, vals in io.servo_types().items():
        for k, v in vals.items():
            cur = rmap["servo_types"][servo].get(k)
            if cur is None:
                rmap["servo_types"][servo][k] = v
            elif float(cur) != float(v):
                raise MapError(f"servo_types.{servo}.{k} = {cur} in robot_map.json but the driver says {v}")
    use_head = not args.no_head
    if use_head and not io.has_head_driver:
        use_head = False
        ui.say("WARNING: no SCS0009 driver (scs0009.py) found: the head servos are NOT driven. Head joints are "
               "held at HOME in the observation. The policy was trained WITH a moving head.")
        if args.mode in ("stand", "walk") and ui.ask("Continue without the head? [y/N]", "y" if args.yes else "n") != "y":
            return 1
    jm = JointMap(rmap, c, use_head=use_head)
    io.bind(jm)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(args.log_dir, f"{args.mode}_{stamp}.csv")
    policy = Policy(args.onnx, c) if args.mode in ("stand", "walk") else None
    if args.servo_speed is not None:
        rmap["policy_write"]["st3215_speed"] = args.servo_speed
        if hasattr(io, "speeds"):
            io.speeds["st3215_speed"] = args.servo_speed
    ramp = CommandRamp(step=args.ramp_step, interval_ticks=round(args.ramp_interval / c["control_dt_s"]),
                       cap=min(args.max_speed, float(c["train_cmd_vx_range"][1])) if args.mode == "walk" else 0.0)
    h = Harness(io, jm, c, rmap, policy=policy, ui=ui, log_path=log_path, gravity_mode=args.gravity,
                gravity_tau=args.gravity_tau, ramp=ramp)
    try:
        if args.mode == "check":
            return mode_check(io, jm, c, rmap, args, ui)
        if args.mode == "calibrate":
            return mode_calibrate(io, jm, c, rmap, args, ui, h)
        return mode_policy(io, jm, c, rmap, args, ui, h, walk=args.mode == "walk")
    except (Fault, KeyboardInterrupt) as e:
        if args.mode == "check":
            ui.say("aborted; nothing written")
            return 130
        h.stop_sequence(str(e) or "Ctrl+C", choice="r" if args.yes else None)
        return 2 if isinstance(e, Fault) else 130
    except Exception as e:  # noqa: BLE001  unexpected: do not leave a robot stiff and unattended
        if args.mode != "check":
            ui.say(f"unexpected error: {e!r}")
            try:
                h.stop_sequence(f"error {e!r}", choice="r" if args.yes else None)
            except Exception:  # noqa: BLE001
                io.torque(False, jm.active)
        raise
    finally:
        h.close_log()
        io.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except MapError as e:
        print(f"REFUSING: {e}")
        sys.exit(3)

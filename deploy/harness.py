#!/usr/bin/env python3
"""Run the phase-walk ONNX policy on the real Microduck.

    python3 harness.py check                 # preflight (UARTs, console, IMU bus), then no torque, no motion:
                                             #   bus read time, then angles + IMU at 5 Hz
    python3 harness.py check --setup         # guided (~10 min): IMU mount, reference pose (zeros),
                                             #   direction check (signs), feet-flat check -> robot_map.json
    python3 harness.py calibrate             # self-calibration (selfcal.py): stops, references, level, held stand
    python3 harness.py hold                  # HOME (pose G) held by the servos, no policy; then sit
    python3 harness.py char --char-parts P   # characterisation parts (charrun.py): sit -> G -> part -> sit
    python3 harness.py stand                 # policy = the "onnx" named in policy_constants.json (--onnx to override)
    python3 harness.py walk                  # up/down (or w/s) 0.05 m/s, space = stop, q = quit

Runtime needs only Python 3 + numpy + onnxruntime (+ pyserial / smbus2 and the robot's
own st3215.py / scs0009.py for the hardware adapter, robot_io_hw.py). No mujoco, no
torch, no repo imports: the training constants come from policy_constants.json
(made by make_constants.py on the Mac) and the robot wiring from robot_map.json.

The observation, action and gait-clock rules mirror scripts/infer_policy.py
(PolicyInference with new_cmd_obs=True, phase_obs=True, use_projected_gravity=True):

    obs = the constants' obs_layout, in order (ObsBuilder.PARTS). Three layouts exist:
      63 (new-servos policies): [gyro_body(3) rad/s, projected_gravity_body(3), q - HOME (14),
                qdot (14), last_action (14), twist (3), head_pose (4) = 0, body_pose (6) = 0,
                sin 2*pi*phase, cos 2*pi*phase]   ([0, 0] while max|twist| <= 1e-3)
      51 / 53 (one-robot, 519a0d0c): the same without head_pose and body_pose; 53 keeps the
                gait phase, 51 has none.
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

import runlog

HERE = os.path.dirname(os.path.abspath(__file__))
CONSTANTS_PATH = os.path.join(HERE, "policy_constants.json")
MAP_PATH = os.path.join(HERE, "robot_map.json")
SAY_FILE = "/tmp/harness_say"   # write a WAV path into it: the robot says it (the harness deletes the file)
STOP_FILE = "/tmp/harness_stop"
CUT_FILE = "/tmp/harness_cut"     # cut_now.py (the STOP buttons): torque off at once, no motion
HEAD_SERVO = "scs0009"
G = 9.81


# =============================================================================
# configuration
# =============================================================================
def load_json(path):
    with open(path) as f:
        return json.load(f)


#: Per-tick timing columns of the policy log (ms): joint read, IMU read, obs + ONNX, target write,
#: and read start -> write end (the harness's share of the command delay).
TIMING_COLS = ["read_joints_ms", "read_imu_ms", "infer_ms", "write_ms", "read_to_write_ms"]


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

    def holders(self, path):
        """[(pid, command line)] of OTHER processes that have `path` open (Linux /proc; [] elsewhere)."""
        real = os.path.realpath(path)
        out = []
        try:
            pids = [p for p in os.listdir("/proc") if p.isdigit()]
        except OSError:
            return out
        me = os.getpid()
        for pid in pids:
            if int(pid) == me:
                continue
            fd = f"/proc/{pid}/fd"
            try:
                hit = any(os.path.realpath(os.path.join(fd, f)) == real for f in os.listdir(fd))
            except OSError:
                continue
            if hit:
                try:
                    with open(f"/proc/{pid}/cmdline", "rb") as f:
                        cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()
                except OSError:
                    cmd = "?"
                out.append((int(pid), cmd))
        return out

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
        held = getattr(sv, "holders", lambda _p: [])(dev)
        if held:
            who = "; ".join(f"pid {pid}: {cmd or '?'}" for pid, cmd in held)
            msg = (f"{label}: {dev} is already open by another program ({who}). Only ONE program may drive the servo "
                   "buses (talk.py too): stop it first, e.g. kill " + " ".join(str(p) for p, _ in held) + ".")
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


# SIT (2026-12-21): the rest crouch the robot glides to before torque goes off, on every exit path.
# Sim f11db929 (all collisions, torque off = no servo torque, gear friction kept):
#   power cut from the friend's pose: falls on its face, head 72 N;  from G: 40 N;  from this crouch: 25 N
#   (37 N with a 3 s torque fade). No pose of this robot stays up unpowered robustly: the deep crouch leaned
#   24 deg back does (drop 11 mm, no impact) but only inside a 2-3 deg window (1 deg more or a 20 g heavier head
#   -> falls on its back), so the crouch is level and the fade is done with a hand on the robot.
# Left-leg angles (deg); the right leg mirrors them (right = friend right - (left - friend left)).
SIT_LEFT_DEG = {"hip_pitch": 70.9, "knee": 119.7, "ankle": 52.0}
FRIEND_LEFT_DEG = {"hip_pitch": 36.93, "knee": 54.68, "ankle": 20.99}
FRIEND_RIGHT_DEG = {"hip_pitch": -39.04, "knee": -55.75, "ankle": -20.97}
SIT_NECK_DEG = 20.0
# Timed moves, all in one place (user rule 2026-12-21: smooth is mandatory, slow is not a goal; a duration comes from a
# speed sweep and stays slow only where a measurement needs it). Override any with --move-s key=value,... Every
# move uses the minimum-jerk profile (speed and acceleration start and end at zero; peak speed 1.875 x mean).
#   home_s        torque-on ramp to HOME / a held pose back to HOME (stop menu [h])
#   home_max_dps  peak joint speed cap of that ramp
#   sit_s         stance -> sit crouch (stop sequence, show start); sit_max_dps its peak speed cap
#   sit_hold_s    hold in the crouch before the fade / keep question
#   prop_abort_s  show.py only (parked): prop not felt -> back to the level crouch
#   torque_fade_s torque limit to zero, hand on the robot
#   show_glide_s  show mode transitions: sit <-> stance <-> rest / prop
# 2026-12-22 (user: slow caution picks are wrong): sit and show transitions 6 -> 3 s minimum jerk. Support: the robot
# squats at 1.5 s (char_20261220_151135) and rises from the sit at 6 s within 2 deg; the sim sits safely at 1-6 s and,
# with the load-friction refit, stands at 1.5-6 s. User 2026-12-22 ("just keep one"): one 3 s stand-up and one 3 s sit
# everywhere, so home_s (the torque-on ramp, i.e. sit -> G before hold/walk) is 3 s too.
# sit_max_dps 60: the friend -> sit knee travel (65 deg) at 3 s peaks at 41 deg/s (servo ~400 deg/s).
MOVE_S = dict(home_s=3.0, home_max_dps=53.7, sit_s=3.0, sit_max_dps=60.0, sit_hold_s=2.0,
              prop_abort_s=0.5, torque_fade_s=2.0, show_glide_s=3.0)


def minjerk(u):
    """Minimum-jerk position fraction for u in [0, 1]."""
    u = min(1.0, max(0.0, u))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def parse_move_s(text):
    """'sit_s=3,show_glide_s=2.5' -> applied to MOVE_S; unknown keys are refused."""
    out = {}
    for part in [x for x in (text or "").split(",") if x.strip()]:
        k, _, v = part.partition("=")
        k = k.strip()
        if k not in MOVE_S:
            raise ValueError(f"--move-s: unknown key {k!r}; known: {', '.join(MOVE_S)}")
        out[k] = float(v)
    MOVE_S.update(out)
    return out
# Kept only for show.py (parked by the user, 2026-12-22); the harness itself no longer leans onto a prop.
# With a REAR PROP: a soft block 12-14 cm tall, its front face 5.5-7.5 cm behind the heels (aim 6.5). The robot leans
# back onto it (sim: trunk pitch -31 deg, 1-3 N on the block) and then rests there unpowered: drop 9-11 mm at
# <= 80 mm/s, no fall, for lean 60..72 deg hip, trunk CoM +-10 mm, head +20 g, block +-1 cm / 12-14 cm (sim f11db929,
# pose_study/sit_sim.py PROP). Without the block that lean falls on its back, so the lean stops if the IMU passes
# PROP_ABORT_PITCH_DEG (no block felt) and glides back to the level crouch.
SIT_PROP_LEFT_DEG = {"hip_pitch": 99.9, "knee": 123.7, "ankle": 54.0}
PROP_ABORT_PITCH_DEG = -38.0
SIT_MAX_TILT_DEG = 25.0      # only sit from (near) upright; a fallen robot is not stood back up by this
ST_TORQUE_LIMIT_ADDR = 48    # ST3215 RAM torque_limit (2 bytes, 0..1000, little-endian)


def sit_pose(names, base, prop=False):
    """The rest crouch over `base` (rad): legs' hip/knee/ankle pitch and the neck set, everything else kept.
    prop=True: the lean-back crouch that rests on a rear prop."""
    q = np.array(base, float).copy()
    for j, v in (SIT_PROP_LEFT_DEG if prop else SIT_LEFT_DEG).items():
        if f"left_{j}" in names:
            q[names.index(f"left_{j}")] = math.radians(v)
        if f"right_{j}" in names:
            q[names.index(f"right_{j}")] = math.radians(FRIEND_RIGHT_DEG[j] - (v - FRIEND_LEFT_DEG[j]))
    if "neck_pitch" in names:
        q[names.index("neck_pitch")] = math.radians(SIT_NECK_DEG)
    return q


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
    """Observation from c["obs_layout"] (name, size) in order. Zero-fed command slots
    (head_pose_command, body_pose_command) are only present in the 63-D layout."""

    PARTS = ("base_ang_vel", "projected_gravity", "joint_pos_rel_home", "joint_vel", "last_action",
             "twist_command", "head_pose_command", "body_pose_command", "gait_phase_sin_cos")
    SIZES = {"base_ang_vel": 3, "projected_gravity": 3, "joint_pos_rel_home": 14, "joint_vel": 14,
             "last_action": 14, "twist_command": 3, "head_pose_command": 4, "body_pose_command": 6,
             "gait_phase_sin_cos": 2}

    def __init__(self, c: dict):
        self.home = np.asarray(c["home_rad"], float)
        self.dt = float(c["control_dt_s"])
        self.period = float(c["gait_period_s"])
        self.eps = float(c["zero_command_eps"])
        self.dim = int(c["obs_dim"])
        self.layout = [(str(n), int(k)) for n, k in c["obs_layout"]]
        assert sum(n for _, n in self.layout) == self.dim
        for n, k in self.layout:
            if n not in self.SIZES or self.SIZES[n] != k:
                raise MapError(f"obs_layout entry {n}({k}) is not one the harness knows: {self.SIZES}")
        names = [n for n, _ in self.layout]
        if names != [n for n in self.PARTS if n in names]:
            raise MapError(f"obs_layout order {names} differs from {list(self.PARTS)}")
        self.has_phase = "gait_phase_sin_cos" in names
        self.offset = {}
        o = 0
        for n, k in self.layout:
            self.offset[n] = (o, o + k)
            o += k

    def phase(self, tick, phase0=0.0):
        return (phase0 + tick * self.dt / self.period) % 1.0

    def phase_obs(self, twist, tick):
        if np.max(np.abs(twist)) <= self.eps:
            return np.zeros(2)
        ph = self.phase(tick)
        return np.array([math.sin(2 * math.pi * ph), math.cos(2 * math.pi * ph)])

    def build(self, gyro_b, grav_b, q, qd, last_action, twist, tick, head_cmd=None, body_cmd=None):
        twist = np.asarray(twist, float)
        part = {
            "base_ang_vel": gyro_b, "projected_gravity": grav_b,
            "joint_pos_rel_home": np.asarray(q, float) - self.home, "joint_vel": qd,
            "last_action": last_action, "twist_command": twist,
            "head_pose_command": np.zeros(4) if head_cmd is None else head_cmd,
            "body_pose_command": np.zeros(6) if body_cmd is None else body_cmd,
        }
        if self.has_phase:
            part["gait_phase_sin_cos"] = self.phase_obs(twist, tick)
        obs = np.concatenate([np.asarray(part[n], float).reshape(-1) for n, _ in self.layout]).astype(np.float32)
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
        want_phase = any(n == "gait_phase_sin_cos" for n, _ in c["obs_layout"])
        if "observation_names" in meta and meta["observation_names"].endswith("gait_phase") != want_phase:
            problems.append("observation_names (gait phase " + ("missing" if want_phase else "present") + ")")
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

    last_read_ms = None   # duration of the last read_steps / write_steps (hardware sets them)
    last_write_ms = None

    def status_snapshot(self) -> dict:
        """{joint: status dict (steps/pos, speed, load, current, volt, temp, status, moving, age)} from
        the last read_steps, without bus traffic; {} where the IO has none."""
        return {}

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

    jaw_goal = None   # SCS0009 steps for the jaw (ID 11, not a policy joint); sent with the next head write

    def set_jaw(self, steps):
        self.jaw_goal = None if steps is None else int(steps)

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
            ans = input(msg + " ").strip().lower()
        except EOFError:
            return default
        # a bare Enter is the prompt's default (2026-12-21: the stop menu says "[Enter] sit down", but an empty
        # answer fell through to torque off and the robot dropped from standing)
        return ans if ans else default


# =============================================================================
# the harness
# =============================================================================
# No step motions on the robot (user rule, 2026-12-21): every commanded move is ramped. A scripted
# write may move a target at most MAX_SCRIPT_STEP_DEG from BOTH the last command and the measured
# pose (a hold at the measured pose is never a jump); anything more is refused before it is sent.
# Policy targets are not refused (the policy owns the robot) but every 20 ms change above
# --jerk-deg is counted, logged as an event and shown, so a jerky policy is visible.
MAX_SCRIPT_STEP_DEG = 4.0   # 200 deg/s at 50 Hz: above the 6 deg 5 Hz chirp peak (3.8 deg/tick)
POLICY_JERK_DEG = 5.0


class Fault(Exception):
    pass


class StepRefused(Fault):
    """A scripted move tried to jump a target (a step). Raised before anything is written;
    handled like any Fault (hold the measured pose, then HOME or release)."""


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
        self._last_temp, self._hot, self._raw_temp = {}, {}, {}
        self.max_tilt = float(s.get("max_tilt_deg", 35))
        self.start_max_tilt = float(s.get("start_max_tilt_deg", 20))
        self.max_fail = int(s.get("max_consecutive_read_failures", 5))
        self.stop_file = stop_file
        # loop health: a tick that takes longer than 1.25 dt is an overrun (event + counter); a policy loop whose
        # median rate over the last 5 s falls below min_hz is a Fault (-> stop_sequence -> sit)
        import collections
        import syswatch
        self.cpu = syswatch.CpuWatch()
        self.cpu_every_s = 1.0
        self._cpu_next = None
        self.cpu_last = {}
        self.overruns = 0
        self.overrun_worst_ms = 0.0
        self.min_hz = 45.0
        self._gaps = collections.deque(maxlen=250)
        self._last_rj = None
        # speech (jaw.py): --say clips start with the policy; a file holding a WAV path starts one at any time
        self.talker = None
        self.say_queue = []
        self.say_file = SAY_FILE
        self.say_latency = 0.06
        self.say_play = True
        self._say_poll = 0
        self._jaw_on = False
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
        self.full = None      # runlog.FullLog of this run (main() opens it for every powered mode)
        self.label = ""       # what the run is doing now (mode/phase/step), copied into each full-log row
        self._fl_tick = None
        self._fl_cmd = None
        self.last_cmd = None            # last targets written (rad); None until the first write
        self.max_step_deg = MAX_SCRIPT_STEP_DEG
        self.jerk_deg = POLICY_JERK_DEG
        self.jerk_ticks = 0             # policy ticks with a target change > jerk_deg
        self.jerk_worst_deg = 0.0
        self.last_jump_deg = 0.0

    # ---------------------------------------------------------------- full log
    def _fl_imu(self, a_chip, w_chip, ms):
        if self._fl_tick is not None:
            self._fl_tick.update(acc=np.asarray(a_chip, float).copy(), gyr=np.asarray(w_chip, float).copy(),
                                 g_body=np.asarray(self.g_b, float).copy(), imu_ms=ms)

    def close_full(self, outcome, extra_meta=None):
        if self.full is None:
            return None
        self.full.row(self._fl_tick)
        self._fl_tick = None
        loop = self.full.close(outcome, extra_meta)
        return loop

    # ---------------------------------------------------------------- sensing
    def _loop_health(self):
        now = self.io.now()
        if self._last_rj is not None:
            gap = now - self._last_rj
            if gap < 0.25:  # longer gaps are prompts / waits, not ticks
                self._gaps.append(gap)
                if gap > 1.25 * self.dt:
                    self.overruns += 1
                    self.overrun_worst_ms = max(self.overrun_worst_ms, 1000 * gap)
                    if self.overruns <= 5 or self.overruns % 50 == 0:
                        msg = (f"OVERRUN #{self.overruns}: tick took {1000 * gap:.1f} ms (> {1250 * self.dt:.0f}) in "
                               f"'{self.label}'; cpu {json.dumps(self.cpu_last)}")
                        if self.full is not None:
                            self.full.event("overrun", msg)
                        if self.verbose or self.overruns <= 5 or gap > 2.0 * self.dt:
                            self.ui.say(msg)
                if self.label == "policy" and len(self._gaps) == self._gaps.maxlen:
                    hz = 1.0 / float(np.median(self._gaps))
                    if hz < self.min_hz:
                        self._gaps.clear()
                        raise Fault(f"loop too slow: {hz:.1f} Hz median over the last 5 s (< {self.min_hz:g}); "
                                    f"a 50 Hz policy is not safe there; cpu {json.dumps(self.cpu_last)}")
        self._last_rj = now
        if self._cpu_next is None or now >= self._cpu_next:
            self._cpu_next = now + self.cpu_every_s
            try:
                self.cpu_last = self.cpu.sample()
            except Exception as e:  # noqa: BLE001
                self.cpu_last = {"error": repr(e)}
            if self.full is not None and self.cpu_last:
                self.full.event("cpu", json.dumps(self.cpu_last))

    def read_joints(self):
        self._loop_health()
        if self.full is not None:
            self.full.row(self._fl_tick)  # the previous tick is complete
            t_rd, c_rd = self.full.now(), self.io.now()
        steps = self.io.read_steps(self.mask)
        if self.full is not None:
            st = self.io.status_snapshot() or {}
            for j, d in st.items():
                d.setdefault("steps", d.get("pos"))
            self._fl_tick = dict(t_read=t_rd, label=self.label,
                                 read_ms=self.io.last_read_ms if self.io.last_read_ms is not None else 1000 * (self.io.now() - c_rd),
                                 q_deg=np.degrees(self.jm.steps_to_rad(steps)), status=st,
                                 n_missing=int(np.sum(self.mask & np.isnan(steps))),
                                 cmd_deg=self._fl_cmd, t_write=None, write_ms=None)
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
        c_im = self.io.now()
        a, w = self.io.read_imu()
        ms = 1000 * (self.io.now() - c_im)
        self.accel_b = self.imu_frame.to_body(a)
        self.gyro_b = self.imu_frame.to_body(w)
        if reset or self.grav.g is None:
            self.grav.reset(self.accel_b)
        self.g_b = self.grav.update(self.accel_b, self.gyro_b, self.dt if dt is None else dt)
        self._fl_imu(a, w, ms)
        return self.gyro_b, self.g_b

    # ---------------------------------------------------------------- acting
    def jump_deg(self, q_c, policy=False):
        """Per-joint jump (deg) of a new target, driven joints only. Scripted: from the last command
        AND from the measured pose, whichever is smaller (holding where the joint is cannot jerk it).
        Policy: the change of the target from the previous tick (the measured pose before the first)."""
        m = self.mask
        if not m.any():
            return np.zeros(0)
        d_meas = np.abs(q_c - self.q)[m]
        d_meas = np.where(np.isnan(d_meas), np.inf, d_meas)
        if self.last_cmd is None:
            return np.degrees(d_meas)
        d_cmd = np.abs(q_c - self.last_cmd)[m]
        return np.degrees(d_cmd if policy else np.minimum(d_cmd, d_meas))

    def send(self, q_target, slow=False, policy=False, bounds=None):
        """Write targets. Scripted writes (policy=False) that jump more than max_step_deg are REFUSED
        (StepRefused, nothing sent). Policy writes are sent and a jump > jerk_deg is flagged."""
        q_target = np.asarray(q_target, float)
        lo, hi = (self.lo, self.hi) if bounds is None else bounds
        q_c = np.clip(q_target, lo, hi)
        jd = self.jump_deg(q_c, policy)
        worst = float(np.max(jd)) if jd.size else 0.0
        self.last_jump_deg = worst
        if not policy and worst > self.max_step_deg + 1e-9:
            j = self.jm.names[int(np.flatnonzero(self.mask)[int(np.argmax(jd))])]
            msg = f"step refused: {j} target would jump {worst:.1f} deg in one write (limit {self.max_step_deg:g}; ramp it)"
            if self.full is not None:
                self.full.event("step_refused", msg)
            raise StepRefused(msg)
        if policy and worst > self.jerk_deg:
            self.jerk_ticks += 1
            self.jerk_worst_deg = max(self.jerk_worst_deg, worst)
            j = self.jm.names[int(np.flatnonzero(self.mask)[int(np.argmax(jd))])]
            if self.full is not None:
                self.full.event("policy_jerk", f"tick {self.tick}: {j} target changed {worst:.1f} deg in one tick "
                                               f"(flag above {self.jerk_deg:g})")
            if self.verbose and (self.jerk_ticks <= 5 or self.jerk_ticks % 50 == 0):
                self.ui.say(f"JERK: policy moved {j} {worst:.1f} deg in one tick (#{self.jerk_ticks}, flag above {self.jerk_deg:g})")
        n_clamp = int(np.sum(np.abs(q_c - q_target) > 1e-9))
        self.clamped += n_clamp
        self._jaw_tick()
        t_wr, c_wr = (self.full.now(), self.io.now()) if self.full is not None else (None, None)
        self.io.write_steps(self.jm.rad_to_steps(q_c), self.mask, slow=slow)
        self.last_cmd = q_c.copy()
        if self.full is not None:
            self._fl_cmd = np.where(self.mask, np.degrees(q_c), np.nan)
            if self._fl_tick is not None:
                self._fl_tick.update(cmd_deg=self._fl_cmd, t_write=t_wr,
                                     write_ms=self.io.last_write_ms if self.io.last_write_ms is not None
                                     else 1000 * (self.io.now() - c_wr))
        return q_c, n_clamp

    def start_say(self, path):
        """Play a WAV and move the jaw from its loudness (jaw.py), alongside whatever the robot is doing."""
        import jaw
        if self.talker is not None:
            self.talker.stop()
        try:
            t = jaw.Talker(path, latency_s=self.say_latency, play=self.say_play)
            if not self._jaw_on and getattr(self.io, "has_head_driver", True):
                self.io.torque_ids("scs0009", [jaw.JAW_ID], True)
                self._jaw_on = True
            t.start(self.io.now())
        except Exception as e:  # noqa: BLE001  speech must never stop the motion
            self.ui.say(f"say {path}: {e}")
            if self.full is not None:
                self.full.event("say_error", f"{path}: {e!r}")
            self.talker = None
            return False
        self.talker = t
        if self.full is not None:
            self.full.event("say", f"{path}: {t.duration_s:.2f} s, latency {t.latency_s:g} s, player {t.player}, "
                                   f"jaw t0 {t.t0:.3f} (io clock), {len(t.env)} windows of {jaw.WIN_S * 1000:.0f} ms")
        return True

    def stop_say(self):
        if self.talker is not None:
            self.talker.stop()
            self.talker = None
            import jaw
            self.io.set_jaw(jaw.JAW_CLOSED)

    def _jaw_tick(self):
        self._say_poll += 1
        if self.say_file and self._say_poll % 10 == 0 and os.path.exists(self.say_file):
            try:
                with open(self.say_file) as f:
                    path = f.read().strip()
                os.remove(self.say_file)
            except OSError:
                path = ""
            if path:
                self.start_say(path)
        if self.talker is None:
            return
        g = self.talker.goal(self.io.now())
        if g is not None:
            self.io.set_jaw(g)
        if self.talker.done:
            self.talker = None
            if self.say_queue:
                self.start_say(self.say_queue.pop(0))

    def cut_if_asked(self):
        if os.path.exists(CUT_FILE):
            self.io.torque(False, self.jm.active)
            open(CUT_FILE + "_done", "w").close()       # tells cut_now.py: motors are off, let me close the log
            self.ui.say("*** STOP button: motors cut at once")
            raise SystemExit(4)

    def check_faults(self, tilt_check=True):
        self.cut_if_asked()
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
        # Judged by the median of the last 7 raw replies (about 2 s). Single garbled ones (seen: 36 -> 78, 101, 150 C) cannot move it, and
        # none of them can become a reference that then rejects the true ones (26 Dec: stuck at 64 with the knee at 39).
        raw = self._raw_temp[j] = (self._raw_temp.get(j, []) + [temp])[-7:]
        if len(raw) < 5:
            return
        temp = sorted(raw)[len(raw) // 2]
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
                + ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z", "g_x", "g_y", "g_z", "tilt_deg"]
                + ["max_tgt_jump_deg"] + TIMING_COLS)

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

    def ramp_to(self, q_goal, seconds=None, max_speed=None, tilt_check=False):
        """Minimum-jerk move from the measured pose to q_goal at 50 Hz: >= seconds (default MOVE_S home_s) and a peak
        joint speed <= max_speed rad/s (default MOVE_S home_max_dps). Speed starts and ends at zero (no jolt)."""
        seconds = MOVE_S["home_s"] if seconds is None else seconds
        max_speed = math.radians(MOVE_S["home_max_dps"]) if max_speed is None else max_speed
        self.label = "ramp"
        self._last_rj = None  # a new loop: the gap since the last read is not a tick
        q0, _ = self.read_joints()
        q_goal = np.clip(np.asarray(q_goal, float), self.lo, self.hi)
        dist = float(np.max(np.abs(q_goal - q0)[self.mask])) if self.mask.any() else 0.0
        T = max(seconds, 1.875 * dist / max_speed)
        n = max(1, int(round(T / self.dt)))
        # A joint that starts OUTSIDE the trained range (a limp leg hanging past it: left ankle 66 deg vs
        # 55.2 on 2026-12-21) is ramped in from where it is: the range is widened to its start for this
        # move only, so the clamp cannot snap it (the step guard refused that snap).
        q0n = np.where(np.isnan(q0), q_goal, q0)
        bounds = (np.minimum(self.lo, q0n), np.maximum(self.hi, q0n))
        t_next = self.io.now()
        for k in range(1, n + 1):
            self.send(q0n + (q_goal - q0n) * minjerk(k / n), slow=True, bounds=bounds)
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
        self.label = "settle"
        t_next = self.io.now()
        for _ in range(max(1, int(round(seconds / self.dt)))):
            t_next += self.dt
            self.io.sleep(t_next - self.io.now())
            self.read_joints()
            if self.imu_frame is not None:
                c_im = self.io.now()
                a, w = self.io.read_imu()
                self._fl_imu(a, w, 1000 * (self.io.now() - c_im))
                acc.append(self.imu_frame.to_body(a))
        if acc:
            self.grav.reset(np.mean(acc, axis=0))
            self.g_b = self.grav.g.copy()
        return self.g_b

    def policy_step(self, twist, write=True):
        """One 50 Hz tick: sense -> obs -> ONNX -> targets. Returns a dict for logging/tests."""
        now = self.io.now
        t0 = now()
        q, qd = self.read_joints()
        t1 = now()
        gyro, grav = self.read_imu()
        t2 = now()
        obs = self.ob.build(gyro, grav, q, qd, self.last_action, twist, self.tick)
        act = self.policy(obs)
        t3 = now()
        tgt = self.home + self.c["action_scale"] * act.astype(float)
        out = dict(obs=obs, action=act, phase=self.ob.phase(self.tick), q=q, qd=qd)
        self.last_action = act.copy()
        self.tick += 1
        if write:
            out["target"], out["n_clamped"] = self.send(tgt, policy=True)
            out["jump_deg"] = self.last_jump_deg
        else:
            out["target"], out["n_clamped"] = tgt, 0
            out["jump_deg"] = 0.0
        t4 = now()
        # Harness share of the command delay, measured every tick: the joints are sampled during
        # the read, the targets leave at the end of the write. read_to_write = t4 - t0 (upper bound).
        out["timing_ms"] = [1000 * (t1 - t0), 1000 * (t2 - t1), 1000 * (t3 - t2), 1000 * (t4 - t3), 1000 * (t4 - t0)]
        return out

    def run_policy(self, duration=None, command_fn=None, keyboard=None, max_ticks=None, on_tick=None):
        """Policy loop. command_fn(t) -> target vx (sim/tests); keyboard for 'walk'.
        Returns (reason, stats). Raises Fault on a safety stop."""
        self.tick = 0
        self.label = "policy"
        self._last_rj = None
        self._gaps.clear()
        self.r2w_ms = []
        self.last_action = np.zeros(self.jm.n, np.float32)
        self.ramp.current = self.ramp.target = 0.0
        self.ramp._k = 0
        t0 = self.io.now()
        t_next = t0
        last_report = t0
        quit_req = False
        zero_since = None
        reason = "duration"
        if self.say_queue and self.talker is None:
            self.start_say(self.say_queue.pop(0))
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
            self.r2w_ms.append(r["timing_ms"][-1])
            a, w, g = self.accel_b, self.gyro_b, self.g_b
            self.log([t, self.tick - 1, self.ramp.target, vx, r["phase"], work_ms, late, r["n_clamped"],
                      *r["obs"], *r["action"], *r["target"], *r["q"], *r["qd"], *a, *w, *g, tilt_deg(g),
                      r.get("jump_deg", 0.0), *r["timing_ms"]])
            if on_tick is not None:
                on_tick(self, r)
            if self.verbose and t_start - last_report >= 2.0:
                p, rl = pitch_roll_deg(g)
                self.ui.say(f"t {t:6.1f}s  vx target {self.ramp.target:.2f} cmd {vx:.2f}  pitch {p:+5.1f} roll {rl:+5.1f}  "
                            f"late loops {self.late}  worst {self.worst_ms:.1f} ms  clamped {self.clamped}  "
                            f"jerk ticks {self.jerk_ticks}  "
                            f"read->write median {np.median(self.r2w_ms[-100:]):.1f} ms")
                last_report = t_start
            t_next += self.dt
            slack = t_next - self.io.now()
            if slack > 0:
                self.io.sleep(slack)
            else:
                t_next = self.io.now()  # fell behind: do not try to catch up with a burst
        if self.overruns:
            self.ui.say(f"LOOP OVERRUNS: {self.overruns} ticks took longer than {1250 * self.dt:.0f} ms "
                        f"(worst {self.overrun_worst_ms:.0f} ms)")
        if self.jerk_ticks:
            self.ui.say(f"POLICY JERK: {self.jerk_ticks} of {self.tick} ticks moved a target more than {self.jerk_deg:g} deg "
                        f"(worst {self.jerk_worst_deg:.1f} deg)")
        return reason, dict(ticks=self.tick, late=self.late, overruns=self.overruns, worst_ms=self.worst_ms, clamped=self.clamped,
                            jerk_ticks=self.jerk_ticks, jerk_worst_deg=self.jerk_worst_deg, jerk_limit_deg=self.jerk_deg,
                            read_to_write_ms_median=float(np.median(self.r2w_ms)) if self.r2w_ms else None,
                            read_to_write_ms_p95=float(np.percentile(self.r2w_ms, 95)) if self.r2w_ms else None)

    def sit(self, seconds=None, release=None):
        """Glide to the rest crouch (SIT_LEFT_DEG), hold 2 s. release: True = fade the torque off (hand on the robot),
        False = keep holding (torque stays on after the program ends), None = ask (default: fade; --yes: keep)."""
        self.label = "sit"
        q_sit = sit_pose(list(self.jm.names), self.home)
        self.ui.say("heads-up: sitting down (slow crouch)")
        if self.full is not None:
            self.full.event("sit", "glide to the rest crouch")
        self.ramp_to(q_sit, seconds=MOVE_S["sit_s"] if seconds is None else seconds,
                     max_speed=math.radians(MOVE_S["sit_max_dps"]))
        t_end = self.io.now() + MOVE_S["sit_hold_s"]
        while self.io.now() < t_end:
            self.send(q_sit)
            self.io.sleep(self.dt)
            self.read_joints()
        if release is None:
            yes = getattr(self.ui, "yes", False)
            k = self.ui.ask("Robot SITTING, still powered. Hand on it, then Enter = fade the torque off; "
                            "[k] keep holding (stays powered after exit):", "k" if yes else "f")
            release = k != "k"
        if release:
            self.torque_fade()
        else:
            self.ui.say("still holding the sit pose; torque stays ON after exit (power off with a hand on it)")
            if self.full is not None:
                self.full.event("sit", "holding, torque on")

    def torque_fade(self, seconds=None, steps=10):
        """Lower the ST3215 torque limit to 0 over `seconds`, then torque off and restore the limit (RAM)."""
        seconds = MOVE_S["torque_fade_s"] if seconds is None else seconds
        st = [int(j) for j in np.flatnonzero(self.mask) if self.jm.servo[j] == "st3215"]
        orig = {}
        for j in st:
            r = self.io.read_register(j, ST_TORQUE_LIMIT_ADDR, 2)
            if r is not None and len(r) == 2:
                orig[j] = int(r[0]) | (int(r[1]) << 8)
        if self.full is not None:
            self.full.event("torque_fade", f"{seconds:g} s over {len(orig)} ST3215 (torque_limit {sorted(set(orig.values()))})")
        if orig:
            for k in range(1, steps + 1):
                for j, v in orig.items():
                    lim = int(round(v * (1.0 - k / steps)))
                    self.io.write_register(j, ST_TORQUE_LIMIT_ADDR, [lim & 0xFF, lim >> 8])
                self.io.sleep(seconds / steps)
                try:
                    self.read_joints()
                except Exception:  # noqa: BLE001
                    pass
        self.io.torque(False, self.mask)
        for j, v in orig.items():  # torque is off: restoring the limit does not move anything
            self.io.write_register(j, ST_TORQUE_LIMIT_ADDR, [v & 0xFF, v >> 8])
        self.ui.say("torque faded and released")

    def stop_sequence(self, reason, choice=None):
        """Hold the current pose, then (default) sit down: glide to the rest crouch and fade the torque off with a
        hand on the robot (or keep holding). [h] = ramp to HOME first, [r] = release torque now."""
        self.cut_if_asked()
        self.ui.say(f"\n*** STOP: {reason}")
        self.label = "stop"
        self.say_queue = []
        self.stop_say()
        try:
            q = self.q.copy()
            self.send(q, bounds=(np.fmin(self.lo, q), np.fmax(self.hi, q)))  # hold where it is, even past the range
        except Exception as e:  # noqa: BLE001
            self.ui.say(f"could not hold the pose ({e}); releasing torque")
            choice = "r"
        if choice is None:
            choice = self.ui.ask("Robot is HOLDING its pose. [Enter] sit down, [h] ramp to HOME first, "
                                 "[r] release torque now:", "s")
        # Rule (2026-12-21, after a bare Enter dropped the robot from standing): torque goes off only on a typed 'r'
        # (or a caller's explicit "r"); empty or unknown answers sit.
        if choice not in ("s", "h", "r"):
            choice = "s"
        if choice == "s":
            t = tilt_deg(self.g_b) if self.g_b is not None else 0.0
            q_sit = sit_pose(list(self.jm.names), self.home)
            fits = bool(np.all(q_sit[self.mask] >= self.lo[self.mask] - 1e-9) and np.all(q_sit[self.mask] <= self.hi[self.mask] + 1e-9))
            if not fits:
                # constants of the old forward-knee model (knee range ends at 89 deg): the crouch does not exist there
                self.ui.say("the sit crouch is outside these constants' joint range (not the backward-knee robot): not sitting")
                if not self._release_typed():
                    return
            elif t > SIT_MAX_TILT_DEG:
                # fallen (not standing): releasing is the safe default here, so Enter releases
                self.ui.say(f"tilted {t:.0f} deg: not sitting from here")
                if self.ui.ask("Robot is DOWN. Enter = release torque, [k] keep holding:", "r") == "k":
                    return
            else:
                try:
                    self.sit()
                    return
                except Exception as e:  # noqa: BLE001
                    self.ui.say(f"sit stopped ({e}); holding where it is")
                    try:
                        q = self.q.copy()
                        self.send(q, bounds=(np.fmin(self.lo, q), np.fmax(self.hi, q)))
                    except Exception:  # noqa: BLE001
                        pass
                    if not self._release_typed():
                        return
        if choice == "h":
            try:
                self.ramp_to(self.home)
            except Fault as e:
                self.ui.say(f"stopped the ramp: {e}")
            if not self._release_typed("At HOME."):
                return
        self.io.torque(False, self.mask)
        self.ui.say("torque released")

    def _release_typed(self, lead=""):
        """True only if the user TYPES r: Enter, anything else and --yes keep holding (torque stays on)."""
        ans = self.ui.ask(f"{lead + ' ' if lead else ''}Hold the robot, then type r + Enter to release torque; "
                          "Enter = keep holding (torque stays on):", "k")
        if ans == "r":
            return True
        self.ui.say("keeping the pose; torque stays ON (power off with a hand on it)")
        return False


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
                ui.say(f"\n== {name} (servo ID {want}): it will turn BY ITSELF about 15 deg (1 s glide), hold 1 s, then glide back. "
                       f"Watch the {probe}.")
                ui.ask("   Robot hanging, hands clear of this joint? Press Enter to move it:")
                moved = None
                try:
                    tgt[i] = cur
                    io.write_steps(tgt, m1, slow=True)
                    io.torque(True, m1)
                    _glide_raw(io, tgt, i, cur, cur + amp, 1.0)  # no steps (2026-12-21): 1 s eased glide
                    io.sleep(1.0)
                    moved = io.read_raw(servo, want)
                    _glide_raw(io, tgt, i, cur + amp, cur, 1.0)
                    io.sleep(0.5)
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


def _ease(x):
    """0 -> 1 cosine ease over x in [0, 1] (zero speed at both ends)."""
    x = min(1.0, max(0.0, x))
    return 0.5 - 0.5 * math.cos(math.pi * x)


def _glide_raw(io, tgt, i, frm, to, secs=1.0, dt=0.02):
    """Single-joint raw-steps glide (eased) for the bring-up modes that bypass Harness.send."""
    n = max(1, int(round(secs / dt)))
    for k in range(1, n + 1):
        tgt[i] = frm + (to - frm) * _ease(k / n)
        m1 = np.zeros(len(tgt), bool)
        m1[i] = True
        io.write_steps(tgt, m1, slow=True)
        io.sleep(dt)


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
    ui.ask("Hold the robot upright (feet just touching or in the air). Press Enter: torque on, 3 s ramp to HOME.")
    h.torque_on()
    h.ramp_to(h.home)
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


def mode_hold(io, jm, c, rmap, args, ui, h: Harness, seconds=10.0, abort_tilt_deg=15.0):
    """Servos only, no policy: glide to HOME, user sets the robot down, then (hands off) log
    IMU pitch/roll and every leg servo's position and load for `seconds`. Rung 1 of the stand ladder."""
    _need(jm, h.mask)
    if h.imu_frame is None:
        raise MapError("set imu.up / imu.fwd in robot_map.json (and confirm them with 'check')")
    if not rmap["imu"].get("confirmed"):
        raise MapError("imu.confirmed is false in robot_map.json (confirm the gravity printout with 'check')")
    h.startup()
    h.check_gains(set_kp=args.set_kp)
    ui.ask("Hold the robot upright (feet just touching or in the air). Press Enter: torque on, 3 s ramp to HOME.")
    h.torque_on()
    h.ramp_to(h.home)
    ui.ask("At HOME, servos holding (no policy). Put it down on its feet. Are both soles flat? "
           "Then hands OFF (keep a hand near) and press Enter: logs %.0f s." % seconds)
    h.settle(0.3)
    st_all = [i for i in np.flatnonzero(h.mask) if jm.servo[i] == "st3215"]
    names = [jm.names[i] for i in st_all]
    h.open_log(["t", "pitch_deg", "roll_deg", "acc_pitch_deg", "acc_roll_deg"]
               + [f"q_{n}" for n in jm.names] + [f"load_{n}" for n in names] + [f"volt_{n}" for n in names])
    rows, t0, t_next, reason = [], h.io.now(), h.io.now(), "duration"
    try:
        while h.io.now() - t0 < seconds:
            t_next += h.dt
            h.io.sleep(t_next - h.io.now())
            q, _ = h.read_joints()
            h.read_imu()
            p, r = pitch_roll_deg(h.g_b)
            ap, ar = pitch_roll_deg(-h.accel_b / max(1e-6, float(np.linalg.norm(h.accel_b))))
            st = (h.io.read_status_many(st_all) if hasattr(h.io, "read_status_many")
                  else {i: h.io.read_status(i) for i in st_all})
            ld = [np.nan if (st.get(i) or {}).get("load") is None else st[i]["load"] / 10.0 for i in st_all]
            vt = [np.nan if (st.get(i) or {}).get("volt") is None else st[i]["volt"] for i in st_all]
            row = [h.io.now() - t0, p, r, ap, ar] + [math.degrees(x) for x in q] + ld + vt
            rows.append(row)
            h.log(row)
            if h.stop_file and os.path.exists(h.stop_file):
                reason = "stop file"
                break
            if tilt_deg(h.g_b) > abort_tilt_deg:
                reason = f"tilt > {abort_tilt_deg:.0f} deg (did not stand hands-off)"
                break
    except KeyboardInterrupt:
        reason = "Ctrl+C"
    finally:
        h.close_log()
    A = np.array(rows) if rows else np.zeros((0, 5))
    if len(A):
        def tm(x):
            x = np.sort(x[~np.isnan(x)]); k = len(x) // 10
            return float(np.mean(x[k:len(x) - k])) if len(x) > 2 * k else float("nan")
        ui.say(f"hold ended ({reason}) after {A[-1, 0]:.1f} s, {len(A)} ticks")
        ui.say(f"  IMU pitch mean {np.nanmean(A[:, 1]):+.2f} trimmed {tm(A[:, 1]):+.2f} | roll mean {np.nanmean(A[:, 2]):+.2f} "
               f"trimmed {tm(A[:, 2]):+.2f} | raw-accel pitch {tm(A[:, 3]):+.2f} roll {tm(A[:, 4]):+.2f} deg")
        nq = len(jm.names)
        for k, i in enumerate(st_all):
            ui.say(f"  {jm.names[i]:16s} q {tm(A[:, 5 + i]):+7.2f} deg (HOME {math.degrees(h.home[i]):+7.2f})  "
                   f"load {tm(A[:, 5 + nq + k]):+6.1f} %  volt {tm(A[:, 5 + nq + len(st_all) + k]):.1f}")
    h.stop_sequence(f"hold ended: {reason}")
    ui.say(f"log: {h.log_path}")
    return 0


# =============================================================================
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("check", "calibrate", "stand", "walk", "hold", "char", "show", "play"))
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
    ap.add_argument("--cmd-port", type=int, default=5010, help="show: UDP port for the coordinator's cmd (protocol v1)")
    ap.add_argument("--cmd-bind", default="127.0.0.1", help="show: address to listen on (0.0.0.0 = the network too)")
    ap.add_argument("--state-to", default="127.0.0.1:5011", help="show: where the state messages go (host:port)")
    ap.add_argument("--allow-walk", action="store_true", help="show: let mode 'walk' send vx (needs a walk policy)")
    ap.add_argument("--audio-dir", default="~/audio", help="show: say.wav names are files in this folder")
    ap.add_argument("--lost-sit-s", type=float, default=2.0, help="show: no cmd for this long -> sit")
    ap.add_argument("--move-s", default="", metavar="K=V,...",
                    help="timed-move durations / speed caps, e.g. sit_s=3,show_glide_s=2.5 (keys: " + ", ".join(MOVE_S) + ")")
    ap.add_argument("--no-rt", action="store_true", help="do not pin to cores 0-2 / ask for SCHED_FIFO")
    ap.add_argument("--rt-cores", default="0,1,2", help="cores for the control loop (vision goes on the others)")
    ap.add_argument("--min-hz", type=float, default=45.0,
                    help="a policy loop slower than this (median over 5 s) is a Fault -> sit")
    ap.add_argument("--say", action="append", default=[], metavar="WAV",
                    help="speak this WAV (jaw from its loudness) when the policy starts; repeat to queue clips. "
                         f"Any time during a run: echo /path/clip.wav > {SAY_FILE}")
    ap.add_argument("--say-latency", type=float, default=0.06,
                    help="speaker latency in s the jaw waits for (0.06 wired, about 0.3 Bluetooth)")
    ap.add_argument("--char-parts", default="still_table",
                    help="char: parts in order (still_table, necktip, weighlean; weighair in the air)")
    ap.add_argument("--char-kp", type=int, default=32, help="char: ST3215 P gain for the run (32 = sim servo model)")
    ap.add_argument("--play-opts", default="", metavar="K=V,...",
                    help="play: options of deploy/play.py (hz, parts=a+b+c, rise_s, sit_s, balance, kp); run play.py instead")
    ap.add_argument("--purpose", default="", help="one line for logs/index.tsv: why this run")
    ap.add_argument("--no-full-log", action="store_true", help="skip the full per-servo run log (not recommended)")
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
    ap.add_argument("--jerk-deg", type=float, default=POLICY_JERK_DEG,
                    help="policy: flag (log + count) any target change above this per 20 ms tick")
    # calibrate
    ap.add_argument("--joints", nargs="+", default=None, help="joint names (calibrate / check --setup)")
    ap.add_argument("--motor-dirs", action="store_true",
                    help="check --setup: for joints without a preset sign the servo turns itself ~15 deg (robot "
                         "hanging) and you answer y/n, instead of moving it by hand")
    ap.add_argument("--keep-signs", action="store_true",
                    help="check --setup: joints whose sign is already set in robot_map.json skip the hand move; "
                         "only their zero is taken from the reference pose")
    ap.add_argument("--facts", default=os.path.join(os.path.dirname(HERE), "src", "mjlab_microduck", "robot",
                                                     "robot_facts_nobatt.json"),
                    help="calibrate: write the measured stop limits into this facts file ('' = don't)")
    return ap


def main(argv=None, io: RobotIO | None = None):
    args = build_parser().parse_args(argv)
    try:
        parse_move_s(args.move_s)
    except ValueError as e:
        print(e)
        return 2
    c = load_json(args.constants)
    if args.onnx is None:
        name = c.get("onnx", "lightdr_749.onnx")
        if name is None:  # constants with no ONNX paired yet (one-robot / pose G files): servo-only modes still run
            if args.mode in ("stand", "walk"):
                raise SystemExit(f"{os.path.basename(args.constants)} has no ONNX paired: pass --onnx or use a paired file")
            args.onnx = "(no policy)"
        else:
            args.onnx = os.path.join(HERE, name)
    rmap = apply_overrides(load_json(args.map), args)
    ui = ConsoleUI(yes=args.yes)
    hip = c["home_rad"][c["joint_names"].index("left_hip_pitch")]
    ui.say(f"policy {os.path.basename(args.onnx)} ({c.get('task_id')}), constants {os.path.basename(args.constants)}, "
           f"HOME left hip pitch {hip:+.4f} rad ({math.degrees(hip):+.1f} deg)")
    if args.mode in ("stand", "walk", "hold", "char", "show", "play"):
        _need(JointMap(rmap, c, use_head=not args.no_head))  # refuse BEFORE touching the bus
    rt = "not requested (--no-rt)" if args.no_rt else "fake IO: not pinned"
    if io is None and args.mode != "check" and not args.no_rt:
        import syswatch  # before the bus threads start: they inherit the cores and the priority
        ok, rt = syswatch.pin_realtime(tuple(int(x) for x in args.rt_cores.split(",")))
        print(("realtime: " if ok else "WARNING realtime: ") + rt, flush=True)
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
    for w in args.say:
        if not os.path.exists(w):
            raise MapError(f"--say {w}: no such file")
    policy = Policy(args.onnx, c) if args.mode in ("stand", "walk") else None
    if args.servo_speed is not None:
        rmap["policy_write"]["st3215_speed"] = args.servo_speed
        if hasattr(io, "speeds"):
            io.speeds["st3215_speed"] = args.servo_speed
    ramp = CommandRamp(step=args.ramp_step, interval_ticks=round(args.ramp_interval / c["control_dt_s"]),
                       cap=min(args.max_speed, float(c["train_cmd_vx_range"][1])) if args.mode == "walk" else 0.0)
    h = Harness(io, jm, c, rmap, policy=policy, ui=ui, log_path=log_path, gravity_mode=args.gravity,
                gravity_tau=args.gravity_tau, ramp=ramp)
    h.jerk_deg = args.jerk_deg
    h.min_hz = args.min_hz
    h.rt_note = rt
    h.say_queue = list(args.say)
    h.say_latency = args.say_latency
    if args.mode != "check" and not args.no_full_log:
        ui = h.ui = open_full_log(h, io, jm, c, rmap, args, stamp, ui)
    outcome = "unknown"
    try:
        rc = _run_mode(io, jm, c, rmap, args, ui, h)
        outcome = f"ended rc={rc}"
        return rc
    except (Fault, KeyboardInterrupt) as e:
        outcome = f"stopped: {e or 'Ctrl+C'}"
        raise
    except Exception as e:  # noqa: BLE001
        outcome = f"error: {e!r}"
        raise
    finally:
        if h.full is not None:
            try:
                end = runlog.register_dump(io, jm, h.mask)
            except Exception as e:  # noqa: BLE001
                end = f"failed: {e!r}"
            loop = h.close_full(outcome, dict(registers_end=end, harness_log=os.path.basename(log_path)))
            if loop:
                d = loop["tick_dt_ms"] or {}
                print(f"full log: {h.full.paths['full']} ({loop['ticks']} ticks, median {loop['median_hz']} Hz, "
                      f"tick p95 {d.get('p95')} ms, max {d.get('max')} ms; read p50 "
                      f"{(loop['read_ms'] or {}).get('p50')} ms, log row p50 {(loop['log_row_ms'] or {}).get('p50')} ms)",
                      flush=True)
        io.close()


def open_full_log(h, io, jm, c, rmap, args, stamp, ui):
    """Header of the full log: everything needed to reproduce / interpret the run."""
    names = list(jm.names)
    code = {f: runlog.md5_of(os.path.join(HERE, f)) for f in ("harness.py", "robot_io_hw.py", "runlog.py", "selfcal.py",
                                                             "st3215.py", "scs0009.py")}
    ver = os.path.join(HERE, "BUNDLE_VERSION")
    meta = dict(argv=sys.argv, args=vars(args), host=os.uname().nodename if hasattr(os, "uname") else None,
                wall_time=time.strftime("%Y-%m-%d %H:%M:%S"), joints=names, servo=list(jm.servo), ids=list(jm.ids),
                active=[bool(x) for x in h.mask], map_path=os.path.abspath(args.map), map_md5=runlog.md5_of(args.map),
                robot_map=rmap, constants_path=os.path.abspath(args.constants), constants_md5=runlog.md5_of(args.constants),
                constants=c, onnx=args.onnx, onnx_md5=runlog.md5_of(args.onnx), code_md5=code,
                bundle_version=open(ver).read().strip() if os.path.exists(ver) else None,
                control_dt_s=h.dt, policy_write=rmap.get("policy_write"), bus=rmap.get("bus"),
                realtime=getattr(h, "rt_note", None), cpu_start=h.cpu.sample())
    try:
        meta["registers_start"] = runlog.register_dump(io, jm, h.mask)
    except Exception as e:  # noqa: BLE001
        meta["registers_start"] = f"failed: {e!r}"
    h.full = runlog.FullLog(args.log_dir, args.mode, stamp, names, purpose=args.purpose, meta=meta, clock=io.now)
    ui.say(f"full log: {h.full.paths['full']} (+ _events.csv, _meta.json, index.tsv)")
    return runlog.EventUI(ui, h.full)


def _run_mode(io, jm, c, rmap, args, ui, h):
    try:
        if args.mode == "check":
            return mode_check(io, jm, c, rmap, args, ui)
        if args.mode == "calibrate":
            import selfcal  # the whole map from the robot: stops, hand references, top-plate level, held stand
            return selfcal.mode_selfcal(io, jm, c, rmap, args, ui, h)
        if args.mode == "hold":
            return mode_hold(io, jm, c, rmap, args, ui, h, seconds=args.seconds or 10.0)
        if args.mode == "show":
            import show
            return show.mode_show(io, jm, c, rmap, args, ui, h)
        if args.mode == "char":
            import charrun
            return charrun.mode_char(io, jm, c, rmap, args, ui, h)
        if args.mode == "play":
            import play  # the hand-scripted routine (2026-12-23)
            return play.mode_play(io, jm, c, rmap, args, ui, h)
        return mode_policy(io, jm, c, rmap, args, ui, h, walk=args.mode == "walk")
    except (Fault, KeyboardInterrupt) as e:
        if args.mode == "check":
            ui.say("aborted; nothing written")
            return 130
        h.stop_sequence(str(e) or "Ctrl+C", choice="s" if args.yes else None)
        return 2 if isinstance(e, Fault) else 130
    except Exception as e:  # noqa: BLE001  unexpected: do not leave a robot stiff and unattended
        if args.mode != "check":
            ui.say(f"unexpected error: {e!r}")
            try:
                h.stop_sequence(f"error {e!r}", choice="s" if args.yes else None)
            except Exception:  # noqa: BLE001
                io.torque(False, jm.active)
        raise
    finally:
        h.close_log()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except MapError as e:
        print(f"REFUSING: {e}")
        sys.exit(3)

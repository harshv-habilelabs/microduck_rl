"""`harness.py show`: the booth mode. The coordinator (showface/PROTOCOL.md v1) sends `cmd` on UDP 5010 at ~15 Hz;
the harness answers `state` at 10 Hz. The harness stays the only program on the servo buses and its limits win.

First pass (no head-look/walk policy yet): standing = a HELD stance (pose G, servo hold, no policy); "look" glides the
head joints under the step guard; "walk" and yaw_rate are refused (reported in notes). Every motion is a glide.

Safety, in order of precedence (each forces the robot to sit, torque on):
  operator STOP   the file /tmp/harness_stop exists (touch it from a phone page / ssh / a key); clears when removed
  fallen          tilt > 35 deg while up -> torque off (nothing to save), state pose "fallen"
  thermal rest    any motor >= 55 C (two passes) -> sit; resume when every motor <= 45 C; 60 C stays a Fault
  lost link       no cmd for ttl (0.3 s) -> velocities 0, head held; none for lost_sit_s (2 s) -> sit
At start (auto-start at power-on) the robot is powered from where it is and glides into the sit crouch if upright;
if it is not upright the torque stays off and the state says "fallen".
"""
from __future__ import annotations

import json
import math
import os
import socket
import time

import numpy as np

from harness import (FRIEND_LEFT_DEG, FRIEND_RIGHT_DEG, PROP_ABORT_PITCH_DEG, Fault, SIT_MAX_TILT_DEG,
                     pitch_roll_deg, sit_pose, tilt_deg)

MODES = ("stand", "look", "walk", "sit")
LIMITS = dict(head_yaw=0.8, head_pitch=(-0.35, 0.5), head_slew=2.0, yaw_rate=0.5, vx=0.10)
REST_C, RESUME_C = 55.0, 45.0
# Radxa SoC temperature (provisional until a 30-min soak; 2026-12-21 it rose 63 -> 80 C in 5 min, unthrottled):
# >= 75 C a note for the operator, >= 85 C thermal rest + "pause detection" for the coordinator, resume below 75 C.
SOC_WARN_C, SOC_REST_C, SOC_RESUME_C = 75.0, 85.0, 75.0
# Head smoothing (per axis, at 50 Hz): a dead-band on the incoming target, then a critically damped
# second-order follower with speed and acceleration caps. Velocity is continuous (no speed step) and the
# acceleration is bounded, so a jumping target becomes an S-curve.
HEAD_DEADBAND = math.radians(2.5)   # a new target inside 2.5 deg of the held one is ignored (detection noise)
HEAD_WN = 2 * math.pi * 1.5         # follower natural frequency, rad/s (critically damped, 1.5 Hz)
HEAD_ACC = 8.0                      # rad/s^2 cap: the speed changes by at most 0.16 rad/s per tick


class HeadFilter:
    """Dead-band + critically damped 2nd-order follower with |v| <= v_max, |a| <= a_max and a braking curve
    (|v| <= sqrt(2 a_max |error|) toward the goal, so the acceleration cap never makes it overshoot)."""

    def __init__(self, x0, dt, v_max=LIMITS["head_slew"], a_max=HEAD_ACC, wn=HEAD_WN, deadband=HEAD_DEADBAND):
        self.x = np.array(x0, float)
        self.v = np.zeros_like(self.x)
        self.goal = self.x.copy()
        self.dt, self.v_max, self.a_max, self.wn, self.db = dt, v_max, a_max, wn, deadband

    def reset(self, x0):
        self.x = np.array(x0, float)
        self.v[:] = 0.0
        self.goal = self.x.copy()

    def set_goal(self, g, deadband=True):
        g = np.asarray(g, float)
        if not deadband or float(np.max(np.abs(g - self.goal))) > self.db:
            self.goal = g.copy()

    def step(self):
        e = self.goal - self.x
        a = self.wn ** 2 * e - 2.0 * self.wn * self.v
        a = np.clip(a, -self.a_max, self.a_max)
        v = self.v + a * self.dt
        brake = np.sqrt(2.0 * self.a_max * np.abs(e))
        toward = np.sign(v) == np.sign(e)
        v = np.where(toward, np.clip(v, -brake, brake), v)
        v = np.clip(v, -self.v_max, self.v_max)
        # the braking and speed clips may only take away at most a_max*dt from the current speed
        v = np.clip(v, self.v - self.a_max * self.dt * 1.0001, self.v + self.a_max * self.dt * 1.0001)
        self.v = v
        self.x = self.x + v * self.dt
        return self.x
TTL_MIN, TTL_MAX = 0.1, 1.0


def sanitize(msg, walk_allowed=False, audio_dir="~/audio"):
    """A protocol-v1 cmd dict -> the harness's own clamped command (or None if it is not a v1 cmd)."""
    if not isinstance(msg, dict) or msg.get("type") != "cmd" or msg.get("v") != 1:
        return None

    def f(k, d=0.0):
        try:
            v = float(msg.get(k, d))
        except (TypeError, ValueError):
            return d
        return v if math.isfinite(v) else d
    mode = msg.get("mode") if msg.get("mode") in MODES else "stand"
    walk = mode == "walk" and walk_allowed
    out = dict(seq=int(f("seq", -1)), t=f("t"), ttl=min(max(f("ttl", 0.3), TTL_MIN), TTL_MAX), mode=mode,
               head_yaw=float(np.clip(f("head_yaw"), -LIMITS["head_yaw"], LIMITS["head_yaw"])),
               head_pitch=float(np.clip(f("head_pitch"), *LIMITS["head_pitch"])),
               vx=float(np.clip(f("vx"), 0.0, LIMITS["vx"])) if walk else 0.0, vy=0.0,
               # turning in place = mode walk with vx 0 (agreed 2026-12-21); look never carries yaw_rate
               yaw_rate=float(np.clip(f("yaw_rate"), -LIMITS["yaw_rate"], LIMITS["yaw_rate"])) if walk else 0.0,
               say=None, target_id=msg.get("target_id"))
    s = msg.get("say")
    if isinstance(s, dict) and isinstance(s.get("wav"), str):
        w = s["wav"]
        if w and "/" not in w and "\\" not in w and ".." not in w and w.lower().endswith(".wav"):
            try:
                out["say"] = dict(id=int(s.get("id")), wav=os.path.join(os.path.expanduser(audio_dir), w))
            except (TypeError, ValueError):
                pass
    return out


class CmdLink:
    """Non-blocking UDP: newest cmd in, state out."""

    def __init__(self, port=5010, state_to=("127.0.0.1", 5011), bind="0.0.0.0", clock=time.monotonic):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((bind, port))
        self.sock.setblocking(False)
        self.state_to, self.clock = state_to, clock
        self.last_seq, self.n_rx, self.n_bad = None, 0, 0

    def poll(self):
        """[(receive time, raw dict)] of the datagrams waiting, oldest first."""
        out = []
        while True:
            try:
                data, _ = self.sock.recvfrom(2048)
            except (BlockingIOError, InterruptedError):
                break
            except OSError:
                break
            try:
                out.append((self.clock(), json.loads(data.decode("utf-8"))))
            except (ValueError, UnicodeDecodeError):
                self.n_bad += 1
        return out

    def send(self, state):
        try:
            self.sock.sendto(json.dumps(state, separators=(",", ":")).encode(), self.state_to)
        except OSError:
            pass

    def close(self):
        self.sock.close()


class Show:
    def __init__(self, h, link, walk_allowed=False, audio_dir="~/audio", lost_sit_s=2.0, glide_s=None,
                 stop_file="/tmp/harness_stop", wall=time.time, stance=None):
        self.h, self.link, self.walk_allowed, self.audio_dir = h, link, walk_allowed, audio_dir
        from harness import MOVE_S
        glide_s = MOVE_S["show_glide_s"] if glide_s is None else glide_s
        self.lost_sit_s, self.glide_s, self.stop_file, self.wall = lost_sit_s, glide_s, stop_file, wall
        h.stop_file = None   # the show handles STOP itself (sit, not a stop_sequence that ends the program)
        names = list(h.jm.names)
        self.names = names
        self.stance = self._q_of(stance if stance is not None else self._pose_G()).astype(float)
        self.sit_q = sit_pose(names, h.home)
        # THERMAL REST pose. Sim holding torque, f11db929, torque on (pose_study/torque_probe.py, 2026-12-21),
        # largest joint, Nm: G 0.59 (hip pitch), level sit crouch 0.57 (hip pitch: no relief), friend's tall
        # pose 0.18 (knee), prop crouch 0.16 (neck) and 0 once faded. So rest = the friend's pose (powered),
        # or with --sit-prop the prop crouch with the torque faded off.
        self.rest_q = self.stance.copy()
        for j in ("hip_pitch", "knee", "ankle"):
            self.rest_q[names.index(f"left_{j}")] = math.radians(FRIEND_LEFT_DEG[j])
            self.rest_q[names.index(f"right_{j}")] = math.radians(FRIEND_RIGHT_DEG[j])
        self.prop = bool(getattr(h, "sit_prop", False))
        self.prop_q = sit_pose(names, h.home, prop=True)
        self.limp = False
        self.at, self.going = None, None         # pose key we are at / gliding to: sit, rest, prop, stance
        self.iy, self.ip = names.index("head_yaw"), names.index("head_pitch")
        self.head0 = np.array([self.stance[self.iy], self.stance[self.ip]])
        self.head = self.head0.copy()            # commanded head joints (yaw, pitch), smoothed
        self.hf = HeadFilter(self.head0, h.dt)
        self.cmd, self.rx_t, self.last_seq = None, None, None
        self.pose, self.mode = "unknown", "sit"
        self.traj = []                           # pending glide waypoints
        self.said_id, self.rest, self.estop = None, False, False
        self.soc_rest, self.motor_rest = False, False
        self.faults, self.notes, self.seq = [], [], 0
        self._next_state = None
        self.q_cmd = None
        self.t_head_wall = None

    @staticmethod
    def _pose_G():
        here = os.path.dirname(os.path.abspath(__file__))
        f = json.load(open(os.path.join(here, "pose_G.json")))
        return dict(zip(f["joint_names"], f["q_rad"]))

    # ------------------------------------------------------------------ helpers
    def _q_of(self, pose):
        if isinstance(pose, dict):
            return np.array([pose[n] for n in self.names], float)
        return pose

    def _glide(self, goal, secs):
        q0, goal = self.q_cmd.copy(), np.asarray(goal, float)
        n = max(1, int(round(secs / self.h.dt)))
        from harness import minjerk
        self.traj = [q0 + (goal - q0) * minjerk(k / n) for k in range(1, n + 1)]

    def soc_c(self):
        """Hottest SoC thermal zone, C (from the harness's 1 s CPU sample), or None if unknown."""
        tc = (getattr(self.h, "cpu_last", None) or {}).get("temp_c") or {}
        vals = [float(v) for v in tc.values() if v is not None]
        return max(vals) if vals else None

    def temps(self):
        return {self.names[j]: float(t) for j, t in self.h._last_temp.items()}

    def _receive(self, now):
        for t_rx, raw in self.link.poll():
            c = sanitize(raw, self.walk_allowed, self.audio_dir)
            if c is None:
                continue
            restarted = self.rx_t is None or now - self.rx_t > 1.0 or (
                self.last_seq is not None and c["seq"] <= self.last_seq - 1000)
            if not restarted and self.last_seq is not None and c["seq"] <= self.last_seq:
                continue   # older or repeated datagram (after >= 1 s of silence or a jump back by > 1000: a restart)
            if restarted and self.last_seq is not None and c["seq"] < self.last_seq:
                self.said_id = None   # a restarted coordinator counts its say ids from 1 again
            self.last_seq, self.cmd, self.rx_t = c["seq"], c, now

    def desired(self, now):
        """(mode to execute, [reasons it differs from the command])."""
        why = []
        self.estop = bool(self.stop_file and os.path.exists(self.stop_file))
        mx = max(self.temps().values(), default=0.0)
        if self.motor_rest and mx <= RESUME_C:
            self.motor_rest = False
        elif mx >= REST_C:
            self.motor_rest = True
        soc = self.soc_c()
        if soc is not None:
            if self.soc_rest and soc < SOC_RESUME_C:
                self.soc_rest = False
            elif soc >= SOC_REST_C:
                self.soc_rest = True
        self.rest = self.motor_rest or self.soc_rest
        if self.estop:
            why.append("estop")
        if self.motor_rest:
            why.append(f"thermal rest ({mx:.0f} C, resume at {RESUME_C:.0f})")
        if self.soc_rest:
            why.append(f"thermal rest (soc {soc:.0f} C, resume below {SOC_RESUME_C:.0f})")
            why.append(f"pause detection: soc {soc:.0f} C")
        elif soc is not None and soc >= SOC_WARN_C:
            why.append(f"soc hot {soc:.0f} C (rest at {SOC_REST_C:.0f})")
        if self.cmd is None:
            why.append("no cmd yet")
        else:
            age = now - self.rx_t
            if age > self.lost_sit_s:
                why.append(f"lost link {age:.1f} s")
        if why:
            return "sit", why
        m = self.cmd["mode"]
        if m == "walk":
            return "look", ["walk not available yet (no walk policy in show mode)"]
        if self.cmd["yaw_rate"] != 0.0:
            why.append("yaw_rate ignored (no walk policy in show mode)")
        if now - self.rx_t > self.cmd["ttl"]:
            why.append("cmd stale: head held")
        return m, why

    # ------------------------------------------------------------------ the loop
    def start(self):
        h = self.h
        h.startup()
        h.read_imu()
        t = tilt_deg(h.g_b)
        if t > SIT_MAX_TILT_DEG:
            self.pose, self.faults = "fallen", [f"not upright at start ({t:.0f} deg): torque stays off"]
            h.ui.say(self.faults[0])
            return False
        h.torque_on()
        h.ui.say("show: powered, gliding into the sit crouch")
        from harness import MOVE_S
        h.ramp_to(self.sit_q, seconds=MOVE_S["sit_s"], max_speed=math.radians(MOVE_S["sit_max_dps"]))
        self.q_cmd = self.sit_q.copy()
        self.pose, self.mode, self.at = "sitting", "sit", "sit"
        return True

    def _want(self, mode):
        if self.rest and not self.estop:
            return "prop" if self.prop and self.at in ("sit", "prop") else ("sit" if self.prop else "rest")
        return "sit" if mode == "sit" else "stance"

    def _target(self, key):
        return {"sit": self.sit_q, "rest": self.rest_q, "prop": self.prop_q, "stance": self.stance}[key]

    def step(self, now):
        h = self.h
        self._receive(now)
        if self.pose == "fallen":
            self.faults = ["fallen: torque off, needs a person"]
            return
        mode, why = self.desired(now)
        if self.loop_behind():
            self._ov_until = now + 1.0
        if now < getattr(self, "_ov_until", -1.0):
            why = why + ["overrun"]   # a warning for the coordinator (it lowers its detection rate), not a sit
        # faults = reasons the coordinator should treat as faults (it sits on any but "overrun");
        # notes = information (lost link, stale cmd, refused walk): never a reason for the coordinator to sit
        self.faults = [w for w in why if w == "overrun" or w.startswith("thermal rest")]
        self.notes = [w for w in why if w not in self.faults and w != "estop"]
        # leg/neck transitions
        if not self.traj:
            want = self._want(mode)
            if self.at == "prop" and want == "stance":
                want = "sit"                  # up from the lean-back via the level crouch
            if want != self.at:
                if self.at == "prop" and self.limp:
                    h.torque_on()             # from resting limp on the prop: hold where it is, then glide
                    self.limp = False
                    self.q_cmd = h.q.copy()
                self._glide(self._target(want), self.glide_s)
                self.going, self.at = want, None
                self.pose, self.mode = "unknown", ("sit" if want != "stance" else mode)
            elif self.at == "stance":
                self.mode = mode
        if self.traj:
            q = self.traj.pop(0)
            if self.going == "prop" and pitch_roll_deg(h.g_b)[0] < PROP_ABORT_PITCH_DEG:
                h.ui.say("show: PROP NOT FELT: back to the level crouch, prop rest off")
                self.prop, self.at, self.going = False, "prop", "sit"
                from harness import MOVE_S
                self._glide(self.sit_q, MOVE_S["prop_abort_s"])
                q = self.traj.pop(0)
            if not self.traj:
                self.at, self.going = self.going, None
                self.pose = "standing" if self.at in ("stance", "rest") else "sitting"
                if self.at == "stance":
                    self.head = self.head0.copy()
                    self.hf.reset(self.head0)
                if self.at == "prop" and self.rest:
                    h.send(q)
                    self.q_cmd = q
                    h.torque_fade()       # resting on the prop: no motor carries anything (2 s, loop paused)
                    self.limp = True
                    h.ui.say("show: thermal rest on the prop, torque off")
        elif self.limp:
            return
        else:
            q = self.q_cmd.copy()
        # head: only while standing still; look follows the (clamped, slewed) target, everything else centres
        if self.at == "stance" and not self.traj:
            if self.mode == "look" and self.cmd is not None and "cmd stale: head held" not in why:
                self.hf.set_goal([self.head0[0] + self.cmd["head_yaw"], self.head0[1] - self.cmd["head_pitch"]])
            elif self.mode == "look":
                pass                                  # stale: keep the held goal (no new target)
            else:
                self.hf.set_goal(self.head0, deadband=False)
            self.head = self.hf.step().copy()
            q[self.iy], q[self.ip] = self.head
        # speech
        c = self.cmd
        if c is not None and c["say"] is not None and c["say"]["id"] != self.said_id and not self.estop:
            self.said_id = c["say"]["id"]
            h.start_say(c["say"]["wav"])
        h.send(q)
        self.q_cmd = q
        h.q_cmd = q.copy()

    def loop_behind(self):
        """The loop is really falling behind (not one late wake-up): over the last 50 ticks (1 s) the rate is
        under 47 Hz."""
        g = list(self.h._gaps)[-50:]
        if len(g) < 10:
            return False
        return sum(g) / len(g) > self.h.dt / 0.94   # one lost tick alone is 49 Hz: logged, not flagged

    def state(self, now):
        h = self.h
        hy = float(h.q[self.iy] - self.head0[0])
        hp = float(self.head0[1] - h.q[self.ip])
        tp = self.temps()
        self.seq += 1
        try:
            yaw = float(getattr(h, "yaw", None)) if getattr(h, "yaw", None) is not None else None
        except (TypeError, ValueError):
            yaw = None
        st = {"v": 1, "type": "state", "seq": self.seq, "t": self.wall(), "pose": self.pose, "mode": self.mode,
                "head_yaw": round(hy, 4), "head_pitch": round(hp, 4), "t_read": self.t_head_wall, "head_t": self.t_head_wall,
                "soc_c": None if self.soc_c() is None else round(self.soc_c(), 1),
                "speaking": h.talker is not None, "said_id": self.said_id, "faults": list(self.faults),
                "temps_c": {"max": max(tp.values(), default=None), **{k: round(v, 1) for k, v in tp.items()}},
                "estop": self.estop, "loop_hz": round(1.0 / float(np.median(h._gaps)), 1) if h._gaps and float(np.median(h._gaps)) > 0 else None,
                "overruns": h.overruns, "cmd_seq": self.last_seq, "notes": list(self.notes)}
        if yaw is not None:
            st["yaw"] = yaw
        return st

    def run(self, duration=None):
        h = self.h
        self.start()
        if self.q_cmd is None:
            self.q_cmd = h.q.copy()
        t0 = h.io.now()
        t_next = t0
        h.label = "show"
        while duration is None or h.io.now() - t0 < duration:
            now = h.io.now()
            h.read_joints()
            self.t_head_wall = self.wall() - (h.dt if getattr(h.io, "head_async", False) else 0.0)
            h.read_imu()
            if self.pose != "fallen":
                try:
                    h.check_faults(tilt_check=self.pose == "standing" and not self.traj)
                except Fault as e:
                    t = tilt_deg(h.g_b)
                    if t > SIT_MAX_TILT_DEG:
                        h.io.torque(False, h.mask)
                        self.pose = "fallen"
                        h.ui.say(f"show: {e}: torque off")
                        if h.full is not None:
                            h.full.event("show_fallen", str(e))
                    else:
                        raise
                if self.pose != "fallen":
                    self.step(now)
            else:
                self._receive(now)
            if self._next_state is None or now >= self._next_state - 1e-6:
                self._next_state = max(now, (self._next_state or now) + 0.1) if self._next_state is not None and now - self._next_state < 0.1 else now + 0.1
                self.link.send(self.state(now))
            t_next += h.dt
            slack = t_next - h.io.now()
            if slack > 0:
                h.io.sleep(slack)
            else:
                t_next = h.io.now()


def mode_show(io, jm, c, rmap, args, ui, h):
    host, _, port = args.state_to.rpartition(":")
    link = CmdLink(args.cmd_port, (host or "127.0.0.1", int(port)), bind=args.cmd_bind, clock=io.now)
    if h.full is not None:
        h.full.event("show", f"cmd UDP :{args.cmd_port}, state -> {args.state_to}, walk allowed {args.allow_walk}")
    s = Show(h, link, walk_allowed=args.allow_walk, audio_dir=args.audio_dir, lost_sit_s=args.lost_sit_s)
    try:
        s.run(duration=args.seconds)
    finally:
        link.close()
    # the normal end (--seconds ran out) sits like every other exit path (Ctrl-C, faults, errors: main)
    h.stop_sequence("show ended (--seconds)", choice="s" if args.yes else None)
    return 0

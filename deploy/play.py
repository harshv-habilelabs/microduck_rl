"""One hand-scripted routine (2026-12-23): wake, stand up, sit, stand up, happy sway, foot lifts, small steps, sit.

    python3 play.py --purpose "first play run"            # on the robot: ONE Enter, then it runs by itself
    python3 play.py --parts wake,rise,sit --purpose "..."  # only some parts (always ends sitting)
    python3 play.py --hz 50 ...                            # the old 50 Hz command rate (A/B against 100)

It is a harness mode (`harness.py play`), so the bus, the map checks, the stop file, Ctrl+C -> sit and the full
per-motor log (robot_logs / logs: play_<stamp>_full.csv) are the harness's own. It builds on charrun.Char.

How it moves (every target is a smooth function of time; nothing steps):
  * targets are written at --hz (100 by default, the friend's proven walking rate; servo reads and the IMU stay at
    50 Hz on alternate write ticks, so the log has the same 50 Hz rows as every earlier run);
  * rise / sit: minimum jerk between the sit crouch and pose G (pose_G.json), under the rise pitch watch;
  * sway / lift / steps: the 1 s hip-roll waddle of src/mjlab_microduck/phase_walk/scripted_gait.py
    (gait_params_waddle_G_1s: both hip rolls 5 deg sine, 10 mm sin^2 foot lift over 40 % of the cycle, +-10 mm
    stride), each ingredient behind its own raised-cosine envelope: sway first, then lift, then stride
    (the friend's gait.py order: rock, step, walk);
  * neck and head move the whole time (nod, look, counter-roll), all slow sines.

Balance, on whenever it stands in G (the friend's stand loop, gait.py mode_stand, as the start):
  * ankles: kp 0.4 deg/deg x pitch error + kd 0.05 deg/(deg/s) x filtered pitch rate, dead zone 0.5 deg / 10 deg/s,
    leaning BACK pushed 1.5x harder (the robot tips back ~3 deg earlier than the sim), +-8 deg, slewed;
  * hip rolls (common): kr 0.3 x roll error + krd 0.02 x roll rate, against the roll the sway itself should
    give (0.70 x the commanded hip roll 60 ms earlier: fitted on robot log char_20261221_143440, 0.26 deg rms);
  * neck: leans against the pitch error (counterweight), +-12 deg.
Guard (charrun's pitch watch, extended): pitch more than +5 deg forward / -3.5 deg back of the standing value, roll
more than 5 deg from the expected roll, or a tip rate above 0.6 rad/s (pitch) / 1.2 rad/s (roll, beyond the sway's own)
for 3 senses -> glide back to G in 1.5 s, stand 1 s, and go on with the next part; a second trip in the same part or
three in all -> sit. It never freezes mid-move.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import charrun  # noqa: E402
from charrun import ABORT_S, RISE_WATCH_DEG, Char, Tipped  # noqa: E402

PARTS = ("wake", "rise", "sit", "sway", "lift", "steps")
DEFAULT_PARTS = "wake,rise,sit,rise,sway,lift,steps,sit"
D = math.radians

# ---- numbers, each with where it comes from --------------------------------------------------------------
# Rise / sit: 2 s minimum jerk. Logs: the 3 s rise moves the knees 3 encoder counts per 20 ms tick with 20 % of ticks
# stalled; the 5-6 s crouches of char_20261222_130057 (1.3 counts/tick) stall on 40 %: slower is grainier, not
# smoother. The robot squatted at 1.5 s (char_20261220_151135) and the sim stands at 1.5-6 s (harness.MOVE_S note).
RISE_S = SIT_S = 2.0
PERIOD_S = 1.0             # the robot's own ~1 s sway band (user; waddle_G_1s)
SWAY_DEG = 5.0             # both hip rolls, sine (gait_params_waddle_G_1s Ar 0.0873 rad; robot ran 6 deg at 1 s)
BOUNCE_M = 0.003           # the "little bounce": both legs 3 mm shorter twice per sway cycle
LIFT_M = 0.010             # IK foot lift (waddle_G_1s h); the friend's gait uses 12 mm
LIFT_DS = 0.4              # share of the cycle a foot is lifted (waddle_G_1s ds)
STRIDE_M = 0.020           # +-10 mm (waddle_G_1s S)
LIFT_PHASE = 0.0           # cycles the foot lift is shifted against the sway (set by the sim check below)
LIFT_PERIOD_S = 1.0
DIFF_M = 0.0
LIFT_SWAY_DEG = 6.0        # sway while lifting (robot's sway sweep amplitude; the friend's gait rolls 7)
CYCLES = dict(sway=8, lift=8, steps=10)
# balance (friend's gait.py mode_stand defaults unless noted)
KP_ANKLE, KD_ANKLE = 0.4, 0.05      # deg per deg, deg per deg/s (task brief start values; friend's walk 0.2 / 0.02)
BACK_GAIN = 1.5                     # leaning back: pushed harder (friend's --back-gain; robot tips back early)
DZ_ANGLE, DZ_RATE = 0.5, 10.0       # deg, deg/s: no reaction to a buzz
RATE_FILTER = 0.3                   # gyro low-pass per 20 ms sense
ANKLE_MAX, ANKLE_SLEW = 8.0, 80.0   # deg, deg/s
KR_ROLL, KRD_ROLL = 0.3, 0.02
ROLL_MAX, ROLL_SLEW = 4.0, 60.0
K_NECK, NECK_MAX, NECK_SLEW = 1.5, 12.0, 40.0   # neck deg per deg of pitch error (head back when leaning forward)
ROLL_PER_HIP, ROLL_LAG_S = 0.70, 0.06           # robot log char_20261221_143440, all four periods
# guard
WATCH_FWD, WATCH_BACK, WATCH_ROLL = 5.0, 3.5, 5.0
RATE_PITCH, RATE_ROLL, RATE_TICKS = 0.6, 1.2, 3  # rad/s (charrun 0.6); the 6 deg / 1 s sway itself reads 0.66 in roll
MAX_TRIPS = 3
STAND_S = 1.0
# neck / head character (deg); slow sines, added on top of everything
NECK_NOD, HEAD_YAW, HEAD_ROLL, HEAD_NOD = 5.0, 18.0, 8.0, 6.0


def mj(u):
    u = min(1.0, max(0.0, u))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def rc(u):
    """Raised cosine 0 -> 1 over u in [0, 1] (zero slope at both ends)."""
    u = min(1.0, max(0.0, u))
    return 0.5 - 0.5 * math.cos(math.pi * u)


def window(u, a, b, c, d):
    """0 before a, raised-cosine up a..b, 1 until c, raised-cosine down c..d."""
    if u <= a or u >= d:
        return 0.0
    return rc((u - a) / (b - a)) if u < b else (1.0 if u <= c else rc((d - u) / (d - c)))


def slew(x, want, step):
    return x + max(-step, min(step, want - x))


def dead(x, dz):
    return math.copysign(max(0.0, abs(x) - dz), x)


class Gait:
    """The leg part of scripted_gait.ScriptedGait (backward-knee 2-link IK about the standing pose), numpy only so it
    runs on the robot. Geometry from the constants' joint anchors (trunk frame, at the constants' home pose)."""

    def __init__(self, c, home, names):
        jd = c["joint_directions"]
        an = lambda n: np.array([jd[n]["anchor_m"][0], jd[n]["anchor_m"][2]], float)  # noqa: E731
        self.t1, self.t2 = an("left_knee") - an("left_hip_pitch"), an("left_ankle") - an("left_knee")
        self.l1, self.l2 = float(np.linalg.norm(self.t1)), float(np.linalg.norm(self.t2))
        psi = lambda v: math.atan2(v[0], -v[1])  # noqa: E731
        self.p10, self.p20 = psi(self.t1), psi(self.t2)
        self.bend0 = self.p20 - self.p10
        if self.bend0 <= 0:
            raise ValueError("the constants' home knee is not bent backward: this IK is the backward-knee branch")
        rng = dict(zip(c["joint_names"], c["joint_range_rad"]))
        knee_home = float(c["home_rad"][c["joint_names"].index("left_knee")])
        bend_max = float(rng["left_knee"][1]) - 0.05 - (knee_home - self.bend0)
        self.r_min = max(0.045, math.sqrt(self.l1 ** 2 + self.l2 ** 2 + 2 * self.l1 * self.l2 * math.cos(bend_max)))
        self.r_max = self.l1 + self.l2 - 2e-5
        self.home = np.asarray(home, float)
        self.ix = {s: [names.index(f"{s}_{j}") for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]
                   for s in ("left", "right")}

    def ik(self, dx, dz):
        p = self.t1 + self.t2 + np.array([dx, dz])
        r = float(np.linalg.norm(p))
        r2 = min(max(r, self.r_min), self.r_max)
        p = p * r2 / r
        g = math.acos(max(-1.0, min(1.0, (r2 * r2 - self.l1 ** 2 - self.l2 ** 2) / (2 * self.l1 * self.l2))))
        p1 = math.atan2(p[0], -p[1]) - math.atan2(self.l2 * math.sin(g), self.l1 + self.l2 * math.cos(g))
        return -(p1 - self.p10), -(p1 + g - self.p20)

    def legs(self, ph, roll=0.0, lift=0.0, stride=0.0, crouch=0.0, ds=LIFT_DS, lift_phase=0.0, diff=0.0):
        """Targets (rad, all joints; non-leg joints = home) at cycle phase ph: both hip rolls + roll*sin(2 pi ph);
        left foot lifted around ph 0.25, right around 0.75 (sin^2 bump, `lift` m); stride m; crouch m (both legs)."""
        out = self.home.copy()
        common = roll * math.sin(2 * math.pi * ph)
        for leg, side in enumerate(("left", "right")):
            sgn = 1.0 if leg == 0 else -1.0
            c0 = 0.25 if leg == 0 else 0.75
            u = ((ph - lift_phase - c0 + ds / 2) % 1.0) / ds
            b = math.sin(math.pi * u) ** 2 if u < 1 else 0.0
            x = -0.5 * math.cos(math.pi * u) if u < 1 else 0.5 - ((u - 1) * ds / (1 - ds))
            dal, dab = self.ik(stride * x, crouch + lift * b + sgn * diff * math.sin(2 * math.pi * (ph - lift_phase)))
            _, hr, hp, kn, ak = self.ix[side]
            out[hr] += common
            out[hp] += sgn * dal
            out[kn] += -sgn * (dab - dal)
            out[ak] += -sgn * dab
        return out


class Play(Char):
    def __init__(self, h, ui, hz=100.0, rise_s=RISE_S, sit_s=SIT_S, balance=True, on_tick=None):
        super().__init__(h, ui, rate_abort=RATE_PITCH, rate_ticks=RATE_TICKS)
        self.sub = max(1, int(round(hz * h.dt)))        # writes per 20 ms sense
        self.dt = h.dt / self.sub
        self.rise_s, self.sit_s = rise_s, sit_s
        self.balance_on = balance
        self.on_tick = on_tick                            # sim hook: on_tick(self) after every write tick
        n = self.names
        self.G, self.S = self.pose("G"), self._sit_q()
        self.gait = Gait(h.c, self.G, n)
        self.iAL, self.iAR = n.index("left_ankle"), n.index("right_ankle")
        self.iRL, self.iRR = n.index("left_hip_roll"), n.index("right_hip_roll")
        self.iN = n.index("neck_pitch")
        self.head = {k: n.index(k) for k in ("head_pitch", "head_yaw", "head_roll") if k in n and h.mask[n.index(k)]}
        self.k = 0
        self.t = 0.0                    # routine clock (s), drives the neck / head character
        self.q_base = h.q_cmd.copy()    # last scripted target without balance / character
        self.char = 0.0                 # character gain 0..1 (slewed)
        self.char_want = 0.0
        self.standing = False           # balance + guard armed
        self.ref_p = self.ref_r = 0.0
        self.u_ank = self.u_roll = self.u_neck = 0.0        # applied corrections (deg)
        self.w_ank = self.w_roll = self.w_neck = 0.0        # wanted corrections (deg)
        self.rate_p = self.rate_r = 0.0
        self.sway_hist = [0.0] * (int(round(ROLL_LAG_S / h.dt)) + 1)   # commanded common hip roll (deg), per sense
        self.sway_now = 0.0
        self.err_p = self.err_r = 0.0
        self._fp = self._fr = 0
        self.trips = 0
        self.lift_phase, self.lift_m, self.lift_sway, self.stride_m = LIFT_PHASE, LIFT_M, LIFT_SWAY_DEG, STRIDE_M
        self.lift_period, self.lift_ds, self.diff_m, self.watch_roll = LIFT_PERIOD_S, LIFT_DS, DIFF_M, WATCH_ROLL
        self.head_sway = 0.0            # the sway the head follows (slewed, so a guard trip cannot step it)
        self.peak = dict(fwd=0.0, back=0.0, roll=0.0)

    # ---- one write tick ---------------------------------------------------------------------------------
    def _wait(self):
        h = self.h
        if self._t_next is None:
            self._t_next = h.io.now()
        self._t_next += self.dt
        slack = self._t_next - h.io.now()
        if slack > 0:
            h.io.sleep(slack)
        else:
            self._t_next = h.io.now()

    def _overlay(self, q):
        """Scripted target + balance corrections + neck/head character."""
        q = q.copy()
        st = self.dt
        self.u_ank = slew(self.u_ank, self.w_ank, ANKLE_SLEW * st)
        self.u_roll = slew(self.u_roll, self.w_roll, ROLL_SLEW * st)
        self.u_neck = slew(self.u_neck, self.w_neck, NECK_SLEW * st)
        self.char = slew(self.char, self.char_want, 0.5 * st)        # 2 s fade in / out
        q[self.iAL] += D(self.u_ank)
        q[self.iAR] -= D(self.u_ank)
        q[self.iRL] -= D(self.u_roll)
        q[self.iRR] -= D(self.u_roll)
        t, g = self.t, self.char
        q[self.iN] += D(self.u_neck + g * NECK_NOD * math.sin(2 * math.pi * t / (2 * PERIOD_S)))
        self.head_sway = slew(self.head_sway, self.sway_now, 40.0 * st)
        sway = self.head_sway
        if "head_yaw" in self.head:
            q[self.head["head_yaw"]] += D(g * HEAD_YAW * math.sin(2 * math.pi * t / (4 * PERIOD_S)))
        if "head_roll" in self.head:        # head tips with the sway (playful) plus a slow tilt of its own
            q[self.head["head_roll"]] += D(g * (HEAD_ROLL * 0.6 * math.sin(2 * math.pi * t / (3 * PERIOD_S))
                                                + 0.8 * sway))
        if "head_pitch" in self.head:
            q[self.head["head_pitch"]] += D(g * HEAD_NOD * math.sin(2 * math.pi * t / (2 * PERIOD_S) + 1.3))
        return q

    def tick(self, q, tilt=True):
        h = self.h
        self.q_base = np.asarray(q, float)
        out = self._overlay(self.q_base)
        h.send(out)
        h.q_cmd = out.copy()
        self._wait()
        self.t += self.dt
        self.k += 1
        ph = self.k % self.sub
        if ph == 0:
            h.read_joints()
            h.check_faults(tilt_check=tilt)
        if ph == self.sub // 2:
            h.read_imu(dt=h.dt)
            self._balance_and_guard()
        if self.on_tick is not None:
            self.on_tick(self)

    def _balance_and_guard(self):
        from harness import pitch_roll_deg
        h = self.h
        p, r = pitch_roll_deg(h.g_b)
        self.sway_hist.append(self.sway_now)
        exp_r = self.ref_r + ROLL_PER_HIP * self.sway_hist.pop(0)
        exp_rr = ROLL_PER_HIP * (self.sway_hist[1] - self.sway_hist[0]) / h.dt if len(self.sway_hist) > 1 else 0.0
        wp = math.degrees(float(h.gyro_b[1]))             # + = tipping forward
        wr = -math.degrees(float(h.gyro_b[0])) - exp_rr    # + = rolling left, beyond the sway's own
        self.rate_p += RATE_FILTER * (wp - self.rate_p)
        self.rate_r += RATE_FILTER * (wr - self.rate_r)
        if self.watch is not None:                        # charrun's watch (the rise): (axis, ref, limit)
            axis, ref, lim = self.watch
            self._fast = self._fast + 1 if abs(h.gyro_b[1]) > self.rate_abort else 0
            if self._fast >= self.rate_ticks or abs(p - ref) > lim:
                raise Tipped(f"{axis} runaway (pitch {p - ref:+.1f} deg from the start)")
        if not self.standing:
            self.w_ank = self.w_roll = self.w_neck = 0.0
            return
        ep, er = p - self.ref_p, r - exp_r
        self.err_p, self.err_r = ep, er
        self.peak["fwd"], self.peak["back"] = max(self.peak["fwd"], ep), min(self.peak["back"], ep)
        self.peak["roll"] = max(self.peak["roll"], abs(er))
        self._fp = self._fp + 1 if abs(math.radians(wp)) > RATE_PITCH else 0
        self._fr = self._fr + 1 if abs(math.radians(wr)) > RATE_ROLL else 0
        why = None
        if ep > WATCH_FWD:
            why = f"tipping forward ({ep:+.1f} deg)"
        elif ep < -WATCH_BACK:
            why = f"tipping back ({ep:+.1f} deg)"
        elif abs(er) > self.watch_roll:
            why = f"tipping sideways ({er:+.1f} deg)"
        elif self._fp >= RATE_TICKS:
            why = f"pitch rate {wp:+.0f} deg/s"
        elif self._fr >= RATE_TICKS:
            why = f"roll rate {wr:+.0f} deg/s"
        if why:
            raise Tipped(why)
        if not self.balance_on:
            return
        a = KP_ANKLE * dead(ep, DZ_ANGLE) + KD_ANKLE * dead(self.rate_p, DZ_RATE)
        if a < 0:
            a *= BACK_GAIN
        self.w_ank = max(-ANKLE_MAX, min(ANKLE_MAX, a))
        self.w_roll = max(-ROLL_MAX, min(ROLL_MAX, KR_ROLL * dead(er, DZ_ANGLE) + KRD_ROLL * dead(self.rate_r, DZ_RATE)))
        self.w_neck = max(-NECK_MAX, min(NECK_MAX, K_NECK * dead(ep, DZ_ANGLE)))

    # ---- motion primitives --------------------------------------------------------------------------------
    def run(self, secs, label, fn, tilt=True):
        """fn(u) -> scripted target for u in (0, 1]."""
        self.h.label = label
        n = max(1, int(round(secs / self.dt)))
        for k in range(1, n + 1):
            self.tick(fn(k / n), tilt)

    def move(self, q_goal, secs, label, tilt=True):
        q0, q1 = self.q_base.copy(), np.asarray(q_goal, float)
        self.run(secs, label, lambda u: q0 + (q1 - q0) * mj(u), tilt)

    def stay(self, secs, label, tilt=True):
        q0 = self.q_base.copy()
        self.run(secs, label, lambda u: q0, tilt)

    def say(self, msg):
        self.ui.say(msg)
        if self.h.full is not None:
            self.h.full.event("play", msg)

    def _disarm(self):
        self.standing = False
        self.w_ank = self.w_roll = self.w_neck = 0.0
        self.sway_now = 0.0

    def _arm(self):
        """Standing still in G: take the pitch / roll reference (0.6 s mean), then balance and guard are on."""
        from harness import pitch_roll_deg
        P = []
        q0 = self.q_base.copy()
        self.h.label = "play reference"
        for _ in range(int(round(0.6 / self.dt))):
            self.tick(q0)
            P.append(pitch_roll_deg(self.h.g_b))
        self.ref_p, self.ref_r = (float(v) for v in np.mean(P[len(P) // 2:], axis=0))
        self.sway_hist = [0.0] * len(self.sway_hist)
        self.rate_p = self.rate_r = 0.0
        self._fp = self._fr = 0
        self.standing = True

    def is_sitting(self):
        return float(np.max(np.abs(self.q_base - self.S)[self.h.mask])) < D(1.0)

    def is_standing(self):
        return float(np.max(np.abs(self.q_base - self.G)[self.h.mask])) < D(1.0)

    # ---- parts ----------------------------------------------------------------------------------------------
    def wake(self):
        """Sitting: the head comes alive (the neck dips and lifts, a look to each side). Legs stay."""
        self.say("  wake: head up, a look around")
        q0 = self.q_base.copy()
        hy = self.head.get("head_yaw")

        def fn(u):
            q = q0.copy()
            q[self.iN] += D(-10.0 * window(u, 0.0, 0.25, 0.3, 0.6) + 6.0 * window(u, 0.5, 0.75, 0.8, 1.0))
            if hy is not None:
                q[hy] += D(20.0 * math.sin(2 * math.pi * u) * window(u, 0.0, 0.2, 0.8, 1.0))
            return q
        self.run(3.0, "play wake", fn)
        self.char_want = 1.0

    def rise(self):
        if self.is_standing():
            return True
        self._disarm()
        self.say(f"  heads-up: standing up ({self.rise_s:g} s)")
        self.watch = ("pitch", self._ref_still(), RISE_WATCH_DEG)
        self._fast = 0
        try:
            self.move(self.G, self.rise_s, "play rise sit -> G")
        except Tipped as e:
            self.watch = None
            self.say(f"  rise: {e} -> back to the sit")
            self.move(self.S, ABORT_S, "play rise abort back")
            self.stay(1.0, "play sit settle")
            return False
        self.watch = None
        self.stay(STAND_S, "play G settle")
        self._arm()
        return True

    def _ref_still(self):
        from harness import pitch_roll_deg
        P = []
        q0 = self.q_base.copy()
        self.h.label = "play reference"
        for _ in range(int(round(0.4 / self.dt))):
            self.tick(q0)
            P.append(pitch_roll_deg(self.h.g_b)[0])
        return float(np.mean(P[len(P) // 2:]))

    def sit(self):
        if self.is_sitting():
            return
        self._disarm()
        self.say(f"  heads-up: sitting ({self.sit_s:g} s)")
        self.stay(0.3, "play before sit")             # corrections slew out first
        self.move(self.S, self.sit_s, "play G -> sit")
        self.stay(1.0, "play sit settle")

    def _cycle(self, name, cycles, sway_deg, lift=0.0, stride=0.0, bounce=0.0, period=PERIOD_S, diff=0.0):
        """`cycles` sway periods in G. Envelopes over the part: sway in over the first 2 cycles and out over the
        last 2; lift from cycle 1.5 to its top at 3.5; stride from 3 to 5; both back to zero before the sway fades."""
        cycles = int(round(cycles * PERIOD_S / period))
        T = cycles * period
        c = lambda x: x / cycles  # noqa: E731
        self.h.label = f"play {name}"

        def fn(u):
            ph = (u * cycles) % 1.0
            e_s = window(u, 0.0, c(2.0), c(cycles - 2.0), 1.0)
            swell = 0.75 + 0.25 * math.sin(2 * math.pi * u * cycles / 4.0) if lift == 0.0 else 1.0   # swell and settle
            e_l = window(u, c(1.5), c(3.5), c(cycles - 3.0), c(cycles - 1.5))
            e_x = window(u, c(3.0), c(5.0), c(cycles - 4.0), c(cycles - 2.5))
            roll = sway_deg * e_s * swell
            self.sway_now = roll * math.sin(2 * math.pi * ph)
            dz = bounce * e_s * (0.5 - 0.5 * math.cos(4 * math.pi * ph))
            return self.gait.legs(ph, D(roll), lift * e_l, stride * e_x, dz, ds=self.lift_ds, lift_phase=self.lift_phase,
                                  diff=diff * e_l)
        self.run(T, f"play {name}", fn)
        self.sway_now = 0.0

    def sway(self):
        self.say(f"  happy sway: {CYCLES['sway']} s, hip rolls up to {SWAY_DEG:g} deg")
        self._cycle("sway", CYCLES["sway"], SWAY_DEG, bounce=BOUNCE_M)

    def lift(self):
        self.say(f"  half waddle: weight side to side, the free foot lifts up to {1000 * self.lift_m:.0f} mm, {CYCLES['lift']} s")
        self._cycle("lift", CYCLES["lift"], self.lift_sway, lift=self.lift_m, period=self.lift_period, diff=self.diff_m)

    def steps(self):
        self.say(f"  small steps: +-{500 * self.stride_m:.0f} mm stride, {CYCLES['steps']} s")
        self._cycle("steps", CYCLES["steps"], self.lift_sway, lift=self.lift_m, stride=self.stride_m, period=self.lift_period,
                    diff=self.diff_m)

    def recover(self, why):
        """The guard tripped: glide back to G (corrections fade), stand a moment, re-take the reference."""
        self.trips += 1
        self.say(f"  GUARD: {why} -> back to the stance ({ABORT_S:g} s)")
        if self.h.full is not None:
            self.h.full.event("guard", why)
        self._disarm()
        self.move(self.G, ABORT_S, "play guard back to G", tilt=True)
        self.stay(STAND_S, "play guard settle")
        self._arm()

    def routine(self, parts):
        done = []
        for p in parts:
            if p in ("sway", "lift", "steps") and not self.is_standing():
                if not self.rise():
                    self.say(f"  {p}: skipped (could not stand up)")
                    continue
            if p == "wake" and not self.is_sitting():
                continue
            try:
                ok = getattr(self, p)()
                done.append(p if ok is not False else p + " (aborted)")
            except Tipped as e:
                self.recover(str(e))
                done.append(p + " (guard)")
                if self.trips >= MAX_TRIPS:
                    self.say(f"  {self.trips} guard trips: sitting down and ending")
                    break
        self.char_want = 0.0
        if not self.is_sitting():
            self.sit()
        self.stay(1.0, "play end")
        self.say(f"RESULT play: {done}; guard trips {self.trips}; largest lean while standing: forward "
                 f"{self.peak['fwd']:+.1f}, back {self.peak['back']:+.1f}, roll off the sway {self.peak['roll']:.1f} deg")
        return done


def parse_opts(text):
    o = dict(hz=100.0, parts=DEFAULT_PARTS.replace(",", "+"), rise_s=RISE_S, sit_s=SIT_S, balance=1.0, kp=32.0,
             lift_phase=LIFT_PHASE, lift_mm=1000 * LIFT_M, sway_deg=LIFT_SWAY_DEG, stride_mm=1000 * STRIDE_M,
             lift_period_s=LIFT_PERIOD_S, lift_ds=LIFT_DS, diff_mm=1000 * DIFF_M, watch_roll=WATCH_ROLL)
    for kv in filter(None, (text or "").split(",")):
        k, v = kv.split("=", 1)
        if k not in o:
            raise ValueError(f"unknown play option {k!r}; known: {', '.join(o)}")
        o[k] = v if k == "parts" else float(v)
    o["parts"] = [p for p in str(o["parts"]).split("+") if p]
    bad = [p for p in o["parts"] if p not in PARTS]
    if bad:
        raise ValueError(f"unknown play parts {bad}; known: {', '.join(PARTS)}")
    if o["hz"] not in (50.0, 100.0):
        raise ValueError("play hz must be 50 or 100")
    return o


def est_seconds(o):
    per = dict(wake=3.0, rise=o["rise_s"] + 2.0, sit=o["sit_s"] + 1.3, sway=CYCLES["sway"], lift=CYCLES["lift"],
               steps=CYCLES["steps"])
    return sum(per[p] for p in o["parts"]) + o["sit_s"] + 3.0


ON_TICK = None     # Mac sim hook (play_sim.py): called after every write tick with the Play object


def mode_play(io, jm, c, rmap, args, ui, h, on_tick=None):
    """harness.py play: sitting on the table, one Enter, the whole routine, ends sitting."""
    from harness import MapError, _need, sit_pose
    _need(jm, h.mask)
    if h.imu_frame is None or not rmap["imu"].get("confirmed"):
        raise MapError("imu.up / imu.fwd must be set and confirmed in robot_map.json")
    try:
        o = parse_opts(getattr(args, "play_opts", ""))
    except ValueError as e:
        raise MapError(str(e)) from e
    ui.say(f"play: {', '.join(o['parts'])}; targets at {o['hz']:g} Hz; about {est_seconds(o):.0f} s powered. "
           "Ctrl+C stops at any moment (it then sits).")
    h.startup()
    st_idx = [int(j) for j in np.flatnonzero(h.mask) if jm.servo[j] == "st3215"]
    p_before = charrun.p_registers(h, st_idx)
    charrun.set_p(h, st_idx, int(o["kp"]))
    h.cpu_every_s = 5.0       # the CPU sample costs one ~6 ms late tick each time (1 per s in the old logs)
    try:
        ui.ask("Robot SITTING on the table in its sit crouch, both soles flat, tether slack, hand near. "
               "Enter = wake up and run the whole routine by itself:", "")
        h.torque_on()
        S = sit_pose(list(jm.names), h.home)
        h.ramp_to(S, seconds=2.0)                     # from wherever the limp joints are, minimum jerk
        h.q_cmd = S.copy()
        pl = Play(h, ui, hz=o["hz"], rise_s=o["rise_s"], sit_s=o["sit_s"], balance=bool(o["balance"]), 
                  on_tick=on_tick or ON_TICK)
        pl.lift_phase, pl.lift_m, pl.lift_sway, pl.stride_m = o['lift_phase'], o['lift_mm'] / 1000, o['sway_deg'], o['stride_mm'] / 1000
        pl.lift_period, pl.lift_ds, pl.diff_m, pl.watch_roll = o['lift_period_s'], o['lift_ds'], o['diff_mm'] / 1000, o['watch_roll']
        pl.q_base = S.copy()
        pl.stay(0.5, "play sit start")
        pl.routine(o["parts"])
        h.sit(seconds=0.5)        # already sitting: this is the hold and the hand-on torque fade question
        if h.full is not None:
            ui.say(f"full log: {h.full.paths['full']}")
        return 0
    finally:
        try:
            for j, v in p_before.items():
                if v is not None:
                    io.write_register(j, int(jm.types["st3215"]["p_gain_register"]), [v])
        except Exception:  # noqa: BLE001
            pass


def main(argv=None, io=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", default=DEFAULT_PARTS, help="in order, from: " + ", ".join(PARTS))
    ap.add_argument("--hz", type=float, default=100.0, choices=(50.0, 100.0), help="target write rate")
    ap.add_argument("--rise-s", type=float, default=RISE_S)
    ap.add_argument("--sit-s", type=float, default=SIT_S)
    ap.add_argument("--no-balance", action="store_true", help="guard only: no ankle / hip-roll / neck corrections")
    ap.add_argument("--constants", default=os.path.join(HERE, "policy_constants_onerobot53_G.json"))
    args, rest = ap.parse_known_args(argv)
    import harness
    opts = (f"hz={args.hz:g},parts={args.parts.replace(',', '+')},rise_s={args.rise_s:g},sit_s={args.sit_s:g},"
            f"balance={0 if args.no_balance else 1}")
    return harness.main(["play", "--constants", args.constants, "--play-opts", opts] + rest, io=io)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ == "MapError":
            print(f"REFUSING: {e}")
            sys.exit(3)
        raise

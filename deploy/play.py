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
  * sway / lift / steps: the 1 s hip-roll waddle (lift: 0.8 s) of src/mjlab_microduck/phase_walk/scripted_gait.py
    (gait_params_waddle_G_1s: both hip rolls 5 deg sine, 10 mm sin^2 foot lift over 40 % of the cycle, +-10 mm
    stride), each ingredient behind its own raised-cosine envelope: sway first, then lift, then stride
    (the friend's gait.py order: rock, step, walk);
  * the stride curve is the friend's (foot speed matches the ground at lift-off and landing);
  * neck and head move the whole time (the neck nods; the head looks and tilts in short smooth moves with rests between).

Balance, on whenever it stands in G (the friend's stand loop, gait.py mode_stand, as the start):
  * ankles: kp 0.4 deg/deg x pitch error + kd 0.05 deg/(deg/s) x filtered pitch rate, dead zone 0.5 deg / 10 deg/s,
    leaning BACK pushed 1.5x harder (the robot tips back ~3 deg earlier than the sim), +-8 deg, slewed;
  * hip rolls (common): kr 0.3 x roll error + krd 0.02 x roll rate, against the roll the sway itself should
    give (0.70 x the commanded hip roll 60 ms earlier: fitted on robot log char_20261221_143440, 0.26 deg rms);
  * neck: thrown towards the lean (its reaction turns the trunk back), +-12 deg.
Guard (charrun's pitch watch, extended): pitch more than +5 deg forward / -3.5 deg back of the standing value, roll
more than 5 deg from the expected roll, or a tip rate above 0.6 rad/s (pitch) / 1.2 rad/s (roll, beyond the sway's own)
for 3 senses -> glide back to G in 1.5 s with the balance still working, stand 1 s, and go on with the next part; three
trips in all, or still leaning after the glide -> sit. The harness's own 35 deg tilt stop stays underneath (fallen).
"""
from __future__ import annotations

import argparse
import itertools
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import charrun  # noqa: E402
from charrun import ABORT_S, RISE_WATCH_DEG, Char, Tipped  # noqa: E402
from stomp import Stomp  # noqa: E402

FADE_TURN = 0.8             # cycles' worth of turning the fade-out (2 cycles) still adds: robot, 4 left turns of 26 Dec: 0.67 0.75 0.80 1.01
EVEN_S = 2.0                # s, glide into the even stance (option stomp_even; up to ~2 deg per hip on top of the squat)
SQUAT_S = 0.8               # s, G <-> the stomp's lower stance, minimum jerk
PARTS = ("wake", "rise", "sit", "sway", "lift", "steps", "headtest", "rock", "tip", "stomp")
DEFAULT_PARTS = "wake,rise,sit,rise,sway,lift,steps,sit"
D = math.radians

# ---- numbers, each with where it comes from --------------------------------------------------------------
# Rise / sit: 2 s minimum jerk. Logs: the 3 s rise moves the knees 3 encoder counts per 20 ms tick with 20 % of ticks
# stalled; the 5-6 s crouches of char_20261222_130057 (1.3 counts/tick) stall on 40 %: slower is grainier, not
# smoother. The robot squatted at 1.5 s (char_20261220_151135) and the sim stands at 1.5-6 s (harness.MOVE_S note).
RISE_S = SIT_S = 2.0
TIP_MIN, TIP_FALL = 2.5, 15.0   # a good tip: at least this lean (deg), then falling back at least this fast (deg/s)
TIP_RATE_PITCH, TIP_PITCH_MORE = 2.0, 2.0   # rad/s, deg: robot run 5: the landing itself reads 38 deg/s of pitch rate
TIP_ROLL, TIP_RATE = 13.0, 4.0   # the hand tip test: sideways guard (deg, rad/s); it tips over past ~25 deg
# the stomp's own guard: a full stomp leans 12-16 deg to each side and pitches +-5 in the sim; past ~22-25 deg it goes over
STOMP_ROLL, STOMP_RATE, STOMP_RATE_PITCH, STOMP_PITCH_MORE, STOMP_BACK_S = 19.0, 6.0, 3.0, 5.0, 0.5   # deg, rad/s, rad/s, deg, s
CALM_DEG, CALM_MAX_S = 2.0, 4.0        # after a stomp: front-back swing (deg) that counts as calm, longest wait for it (s)
PERIOD_S = 1.0             # the robot's own ~1 s sway band (user; waddle_G_1s)
SWAY_DEG = 5.0             # both hip rolls, sine (gait_params_waddle_G_1s Ar 0.0873 rad; robot ran 6 deg at 1 s)
BOUNCE_M = 0.003           # the "little bounce": both legs 3 mm shorter twice per sway cycle
# 10 mm really clears the floor (1-3 mm) but fell in 1 of 8 sim runs with a 2 deg ankle error; 8 mm fell in 0 of 8 and
# the foot only goes light. Try 10 on the robot with --play-opts lift_mm=10 after 8 looks good.
LIFT_M = 0.008
LIFT_DS = 0.4              # share of the cycle a foot is lifted (waddle_G_1s ds)
STRIDE_M = 0.020           # +-10 mm (waddle_G_1s S)
LIFT_PHASE = 0.5           # cycles the foot lift is shifted against the sway: the foot on the side AWAY from the lean lifts (sim sweep 2026-12-23: 0.5 calm, 0.0 rolls +-9 deg)
LIFT_PERIOD_S = 0.8        # the lift part only (steps stay at 1 s). Sim sweep 2026-12-23: at 1.0 s the feet only go light
                           # (12 % of the weight, sole still touching); at 0.8 s both really leave the floor, 2-2.6 mm, for
                           # the whole part with no guard trip. 12-20 mm commanded or 7-8 deg sway trips or falls.
RATE_PITCH_LIFT = 1.0     # rad/s pitch-rate trip while lifting / stepping (foot touch-downs read 40-57 deg/s in the sim
                          # without the lean growing; the +5 / -3.5 deg lean limits stay as they are)
RATE_ROLL_LIFT = 2.2      # rad/s roll-rate trip while lifting / stepping (touch-downs read 73-100 deg/s in the sim)
WATCH_ROLL_LIFT = 6.5     # deg from the STANDING roll while lifting / stepping: the leg-length change rolls the trunk
                          # its own way there (sim: +-3.6 deg), so the sway model is not used and the hip-roll
                          # correction is off; ankles and neck keep balancing
DIFF_M = 0.0
LIFT_SWAY_DEG = 6.0        # sway while lifting (robot's sway sweep amplitude; the friend's gait rolls 7)
CYCLES = dict(sway=8, lift=8, steps=10)
# balance (friend's gait.py mode_stand defaults unless noted)
KP_WALK, KD_WALK = 0.2, 0.02        # while lifting / stepping: the friend's walking gains (gait.py --kp / --kd)
KP_ANKLE, KD_ANKLE = 0.4, 0.05      # deg per deg, deg per deg/s (task brief start values; friend's walk 0.2 / 0.02)
BACK_GAIN = 1.5                     # leaning back: pushed harder (friend's --back-gain; robot tips back early)
DZ_ANGLE, DZ_RATE = 0.5, 10.0       # deg, deg/s: no reaction to a buzz
RATE_FILTER = 0.3                   # gyro low-pass per 20 ms sense
ANKLE_MAX, ANKLE_SLEW = 8.0, 80.0   # deg, deg/s
KR_ROLL, KRD_ROLL = 0.3, 0.02
ROLL_MAX, ROLL_SLEW = 4.0, 60.0
# neck deg per deg of pitch error. NEGATIVE = the head is thrown TOWARDS the fall: its reaction turns the trunk back (like
# windmilling arms). Sim 2026-12-23, 0.2 s pushes of 1.25 N back, 1.5 N back, 1.5 N forward while swaying: -1.5 finished
# all three with no guard trip, 0 tripped on two, +1.5 (head leaning against the lean) FELL on all three.
K_NECK, NECK_MAX, NECK_SLEW = -1.5, 12.0, 40.0
DZ_NECK = 0.5              # deg of pitch error the neck ignores
# Corrections go through a smooth follower (class Smooth), not a straight-line slew: a slew starts and stops at full speed
# in one write. Natural frequency (Hz) and acceleration cap (deg/s^2) of each.
# Ankle: 6 Hz / 1600 was too slow (fell in the foot lift with a 2 deg ankle error, sim seed 1); 12 / 4000 did not.
SM_ANKLE, SM_ROLL, SM_NECK, SM_HEAD = (12.0, 4000.0), (6.0, 1200.0), (4.0, 400.0), (2.0, 150.0)
HEAD_VMAX = 25.0           # deg/s, head joints (robot logs 2026-12-21: head_yaw shakes 0.15 deg still, 0.6 deg at 5-30 deg/s)
# hard push (friend's gait.py stand loop: --kx 1.5 mm/deg, --lead 0.1 s, --max-shift 20 mm): the feet move under the
# body in the direction it is heading. LEG_DZ is ours. OFF (0): in the sim 1.5 and 3 mm/deg saved none of the 1.5 and
# 2 N x 0.2 s pushes that fell without it (2026-12-23).
LEG_KX, LEG_LEAD_S, LEG_DZ, LEG_MAX_MM, LEG_SLEW = 0.0, 0.1, 2.0, 20.0, 150.0   # mm/deg, s, deg, mm, mm/s
ROLL_PER_HIP, ROLL_LAG_S = 0.70, 0.06           # robot log char_20261221_143440, all four periods
# guard
WATCH_FWD, WATCH_BACK, WATCH_ROLL = 5.0, 3.5, 5.0
RATE_PITCH, RATE_ROLL, RATE_TICKS = 0.6, 1.2, 3  # rad/s (charrun 0.6); the 6 deg / 1 s sway itself reads 0.66 in roll
MAX_TRIPS = 3
STAND_S = 1.0
CARRY_S = 0.3              # s: a move that interrupts another one fades the old joint speed out over this
RESUME_DEG = 3.0           # after a glide back: go on only if the lean is this close to the standing value, else sit
# neck / head character (deg); slow sines, added on top of everything
# The strong neck servo (ST3215) nods the whole time. The weak head servos (SCS0009) make short deliberate moves, minimum
# jerk start and stop, then REST, one joint at a time: robot runs 1 and 2 (2026-12-23) showed them stick and lurch when
# drifting slowly (2-3 deg jumps after up to 0.8 s stuck; at 2 deg/s the jumps are 8x the plan, at 7-13 deg/s 2-3x), and
# 2.5-2.9 deg of command is lost at every change of direction. head_pitch holds still (it sags ~2 deg).
NECK_NOD, NOD_T = 4.0, 4.0                          # deg, s per nod
LOOK_T = 10.0                                       # s, the look cycle; keyframes (s, deg), minimum jerk between them
LOOK = dict(head_yaw=((0.0, 0), (1.0, 12), (3.2, 12), (5.0, -12), (7.4, -12), (8.4, 0)),
            head_roll=((1.2, 0), (2.1, 7), (5.2, 7), (6.7, -7), (8.6, -7), (9.5, 0)))
WAKE_LOOK = ((0.0, 0), (1.0, 12), (1.4, 12), (3.1, -12), (3.4, -12), (4.4, 0))


# headtest: which way of driving the weak head servos is smoothest? Same moves, four ways, there and back in order.
#   plain  as in the routine; lead  the target runs ahead of the plan by the error the joint needs to keep moving (robot
#   run 3: head_yaw 1.7-1.9 deg, head_roll 1.4-2.6; it breaks loose at ~3); cap  the servo's own speed limit just above the
#   planned speed, so it cannot snap when it breaks loose and glides between the 0.3 deg target steps; both.
HT_WAYS = ("plain", "lead", "cap", "both", "both", "cap", "lead", "plain")
HT_DEG = dict(head_yaw=10.0, head_roll=8.0)
HT_LEAD, HT_LEAD_S = dict(head_yaw=1.8, head_roll=1.8), 0.25     # deg, s to swing the lead over (smooth)
HT_CAP = 1.3                                                    # x the planned peak speed
HT_KEYS = ((0.0, 0), (0.9, 1), (1.4, 1), (2.9, -1), (3.4, -1), (4.3, 0), (4.8, 0))     # s, share of HT_DEG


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


def keyed(keys, t):
    """Value at t of minimum-jerk moves between (time, value) keys; holds before the first and after the last."""
    if t <= keys[0][0]:
        return float(keys[0][1])
    for (t0, a), (t1, b) in zip(keys, keys[1:]):
        if t < t1:
            return a + (b - a) * mj((t - t0) / (t1 - t0))
    return float(keys[-1][1])


class Smooth:
    """Critically damped follower with speed and acceleration caps (deg, s): no speed step whatever the target does."""

    def __init__(self, hz_a, v_max, sub=1):
        self.wn, self.a_max, self.v_max = 2 * math.pi * hz_a[0], hz_a[1], v_max
        self.x = self.v = 0.0
        self.sub = int(sub)     # inner steps per write. 12 Hz at 50 writes/s with 1 never settles: it flips +-0.4 deg every write

    def step(self, want, dt):
        for _ in range(self.sub):
            self._step(want, dt / self.sub)
        return self.x

    def _step(self, want, dt):
        e = want - self.x
        a = self.wn * self.wn * e - 2 * self.wn * self.v
        a = max(-self.a_max, min(self.a_max, a))
        v = max(-self.v_max, min(self.v_max, self.v + a * dt))
        brake = math.sqrt(2 * self.a_max * abs(e))         # still able to stop at the target
        if v * e > 0:
            v = math.copysign(min(abs(v), brake), v)
        self.v = max(self.v - self.a_max * dt, min(self.v + self.a_max * dt, v))
        self.x += self.v * dt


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

    def legs(self, ph, roll=0.0, lift=0.0, stride=0.0, crouch=0.0, ds=LIFT_DS, lift_phase=0.0, diff=0.0, hike=0.0):
        """Targets (rad, all joints; non-leg joints = home) at cycle phase ph: both hip rolls + roll*sin(2 pi ph);
        left foot lifted around ph 0.25, right around 0.75 (sin^2 bump, `lift` m); stride m; crouch m (both legs)."""
        out = self.home.copy()
        common = roll * math.sin(2 * math.pi * ph)
        for leg, side in enumerate(("left", "right")):
            sgn = 1.0 if leg == 0 else -1.0
            c0 = 0.25 if leg == 0 else 0.75
            u = ((ph - lift_phase - c0 + ds / 2) % 1.0) / ds
            b = math.sin(math.pi * u) ** 2 if u < 1 else 0.0
            if u < 1:       # the friend's foot_path: leaves and lands at ground speed (no speed step at either end)
                m = -ds / (1 - ds)
                x = ((2 * u ** 3 - 3 * u ** 2 + 1) * -0.5 + (u ** 3 - 2 * u ** 2 + u) * m
                     + (3 * u ** 2 - 2 * u ** 3) * 0.5 + (u ** 3 - u ** 2) * m)
            else:
                x = 0.5 - (u - 1) * ds / (1 - ds)
            dal, dab = self.ik(stride * x, crouch + lift * b + sgn * diff * math.sin(2 * math.pi * (ph - lift_phase)))
            _, hr, hp, kn, ak = self.ix[side]
            out[hr] += common
            if hike and b:      # hip hike: the STANCE hip roll tips the trunk up on the lifted side, rigid swing leg with it
                out[self.ix["right" if leg == 0 else "left"][1]] += (-1.0 if leg == 0 else 1.0) * hike * b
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
        self.standing = False           # balance on
        self.guard = False              # guard armed (off during the glide back, where the balance stays on)
        self.v_base = np.zeros(len(n))  # speed of the scripted target (rad/s): a new move starts from it
        self.ref_p = self.ref_r = 0.0
        self.u_ank = self.u_roll = self.u_neck = 0.0        # applied corrections (deg)
        self.w_ank = self.w_roll = self.w_neck = 0.0        # wanted corrections (deg)
        self.u_leg = self.w_leg = 0.0                       # feet forward of the body (mm)
        self.leg_kx = LEG_KX
        self.k_neck, self.kp_ank, self.kd_ank = K_NECK, KP_ANKLE, KD_ANKLE
        self.rate_p = self.rate_r = 0.0
        self.sway_hist = [0.0] * (int(round(ROLL_LAG_S / h.dt)) + 1)   # commanded common hip roll (deg), per sense
        self.sway_now = 0.0
        self.err_p = self.err_r = 0.0
        self._fp = self._fr = 0
        self.trips = 0
        self.lift_phase, self.lift_m, self.lift_sway, self.stride_m = LIFT_PHASE, LIFT_M, LIFT_SWAY_DEG, STRIDE_M
        self.lift_period, self.lift_ds, self.diff_m, self.watch_roll = LIFT_PERIOD_S, LIFT_DS, DIFF_M, WATCH_ROLL
        self.lift_rate, self.rate_pitch = RATE_PITCH_LIFT, RATE_PITCH
        self.lifting, self.lift_rr = False, RATE_ROLL_LIFT
        self.stomping, self.stomps, self.stomp_lean = False, [Stomp()], [0.0, 0.0]
        self.stomp_crouch, self.stomp_roll = 0.0, STOMP_ROLL
        self.ref_box = None                               # (lowest, highest) pitch reference allowed, set by a session
        self.stop_asked, self.cut = None, ""              # a session's "0 typed while it moves", looked at between the parts
        self.f_ank, self.f_roll = Smooth(SM_ANKLE, ANKLE_SLEW), Smooth(SM_ROLL, ROLL_SLEW)
        self.f_neck = Smooth(SM_NECK, NECK_SLEW)
        self.f_head = {k: Smooth(SM_HEAD, HEAD_VMAX) for k in self.head}
        self.dz_neck = DZ_NECK
        self.hike, self.sway_period, self.step_period = 0.0, PERIOD_S, PERIOD_S
        self.watch_more = 0.0                               # deg added to the forward / back limits (hand tips only)
        self.rate_roll, self.tip_s, self.tip_neck, self.tip_n = RATE_ROLL, 120.0, 0.0, 3
        self.rock_list, self.rock_s = (3.0, 6.0, 9.0), 0.3
        self.walk_kp, self.walk_kd, self.walk_rf, self.back_gain = KP_WALK, KD_WALK, RATE_FILTER, BACK_GAIN      # ankle balance while stepping (options of the same names)
        self.turned = 0.0
        self.session, self.try0, self.why = False, 0, ""      # several runs in one program (session.py): number of the tries before this part, last guard reason
        self.fade, self.ankle_end = 1.0, 1.0     # ankle balance: share left during a stomp now / after its fade-out (option ankle_end)
        self.look = 0.0                 # 1 = head_yaw / head_roll look around. Off: robot head test 2026-12-23, they stick
                                        # ~2 deg then jump 1-2 (up to 4.7) deg however they are driven; the neck carries it
        self.t_look = 0.0               # clock of the look cycle, from the end of the wake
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
        elif slack < -self.dt:        # more than one write behind: give up the lost time. Less: the next, lighter write tick
            self._t_next = h.io.now()  # catches up (robot run 2: the read tick takes ~11 ms, resetting made 21.3 ms cycles)

    def _overlay(self, q):
        """Scripted target + balance corrections + neck/head character."""
        q = q.copy()
        st = self.dt
        self.u_ank = self.f_ank.step(self.w_ank, st)
        self.u_roll = self.f_roll.step(self.w_roll, st)
        self.u_neck = self.f_neck.step(self.w_neck, st)
        self.char = slew(self.char, self.char_want, 0.5 * st)        # 2 s fade in / out
        self.u_leg = slew(self.u_leg, self.w_leg, LEG_SLEW * st)
        if self.u_leg:
            dal, dab = self.gait.ik(self.u_leg / 1000.0, 0.0)
            for side, sgn in (("left", 1.0), ("right", -1.0)):
                _, _, hp, kn, ak = self.gait.ix[side]
                q[hp] += sgn * dal
                q[kn] -= sgn * (dab - dal)
                q[ak] -= sgn * dab
        q[self.iAL] += D(self.u_ank)
        q[self.iAR] -= D(self.u_ank)
        q[self.iRL] -= D(self.u_roll)
        q[self.iRR] -= D(self.u_roll)
        t, g = self.t, rc(self.char)
        sn = lambda T, ph=0.0: math.sin(2 * math.pi * t / T + ph)  # noqa: E731
        q[self.iN] += D(self.u_neck + g * NECK_NOD * sn(NOD_T))
        self.t_look = self.t_look + st if self.char_want else 0.0
        for k, i in self.head.items():
            want = keyed(LOOK[k], self.t_look % LOOK_T) if k in LOOK and self.char_want and self.look else 0.0
            q[i] += D(self.f_head[k].step(want, st))
        return q

    def tick(self, q, tilt=True):
        h = self.h
        q = np.asarray(q, float)
        self.v_base = (q - self.q_base) / self.dt
        self.q_base = q
        # the sway the guard expects: what the hip rolls are really sent, in every part and in the glide back
        self.sway_now = 0.5 * math.degrees((q[self.iRL] - self.G[self.iRL]) + (q[self.iRR] - self.G[self.iRR]))
        out = self._overlay(self.q_base)
        h.send(out)
        h.q_cmd = out.copy()
        self._wait()
        self.t += self.dt
        self.k += 1
        ph = self.k % self.sub
        if ph == 0:
            h.read_joints()
        if ph == self.sub // 2:       # the other write tick: IMU, temperature round robin and tilt stop (shares the bus time)
            h.read_imu(dt=h.dt)
            h.check_faults(tilt_check=tilt)
            self._balance_and_guard()
        if self.on_tick is not None:
            self.on_tick(self)

    def _balance_and_guard(self):
        from harness import pitch_roll_deg
        h = self.h
        p, r = pitch_roll_deg(h.g_b)
        self.sway_hist.append(self.sway_now)
        g = np.asarray(h.g_b, float)
        self.turned += heading_rate(g, h.gyro_b) * h.dt      # deg, + = to its left
        kexp = 0.0 if self.lifting else ROLL_PER_HIP
        exp_r = self.ref_r + kexp * self.sway_hist.pop(0)
        exp_rr = ROLL_PER_HIP * (self.sway_hist[1] - self.sway_hist[0]) / h.dt if len(self.sway_hist) > 1 else 0.0
        wp = math.degrees(float(h.gyro_b[1]))             # + = tipping forward
        wr = -math.degrees(float(h.gyro_b[0])) - exp_rr    # + = rolling left, beyond the sway's own
        self.rate_p += (self.walk_rf if self.lifting else RATE_FILTER) * (wp - self.rate_p)
        self.rate_r += RATE_FILTER * (wr - self.rate_r)
        if self.watch is not None:                        # charrun's watch (the rise): (axis, ref, limit)
            axis, ref, lim = self.watch
            self._fast = self._fast + 1 if abs(h.gyro_b[1]) > self.rate_abort else 0
            if self._fast >= self.rate_ticks or abs(p - ref) > lim:
                raise Tipped(f"{axis} runaway (pitch {p - ref:+.1f} deg from the start)")
        if not self.standing:
            self.w_ank = self.w_roll = self.w_neck = self.w_leg = 0.0
            return
        ep, er = p - self.ref_p, r - exp_r
        self.err_p, self.err_r = ep, er
        self.peak["fwd"], self.peak["back"] = max(self.peak["fwd"], ep), min(self.peak["back"], ep)
        if self.stomping:
            self.stomp_lean = [min(self.stomp_lean[0], er), max(self.stomp_lean[1], er)]
        if not self.lifting:
            self.peak["roll"] = max(self.peak["roll"], abs(er))
        self._fp = self._fp + 1 if abs(math.radians(wp)) > self.rate_pitch else 0
        self._fr = self._fr + 1 if abs(math.radians(wr)) > (STOMP_RATE if self.stomping else self.lift_rr if self.lifting else self.rate_roll) else 0
        why = None
        if ep > WATCH_FWD + self.watch_more:
            why = f"tipping forward ({ep:+.1f} deg)"
        elif ep < -WATCH_BACK - self.watch_more:
            why = f"tipping back ({ep:+.1f} deg)"
        elif abs(er) > (self.stomp_roll if self.stomping else WATCH_ROLL_LIFT if self.lifting else self.watch_roll):
            why = f"tipping sideways ({er:+.1f} deg)"
        elif self._fp >= RATE_TICKS:
            why = f"pitch rate {wp:+.0f} deg/s"
        elif self._fr >= RATE_TICKS:
            why = f"roll rate {wr:+.0f} deg/s"
        if why and self.guard:
            raise Tipped(why)
        if not self.balance_on:
            return
        kp, kd = (self.walk_kp * self.fade, self.walk_kd * self.fade) if self.lifting else (self.kp_ank, self.kd_ank)
        a = kp * dead(ep, DZ_ANGLE) + kd * dead(self.rate_p, DZ_RATE)
        if a < 0:
            a *= self.back_gain if self.lifting else BACK_GAIN
        self.w_ank = max(-ANKLE_MAX, min(ANKLE_MAX, a))
        self.w_roll = 0.0 if self.lifting else max(-ROLL_MAX, min(ROLL_MAX, KR_ROLL * dead(er, DZ_ANGLE)
                                                                 + KRD_ROLL * dead(self.rate_r, DZ_RATE)))
        self.w_leg = max(-LEG_MAX_MM, min(LEG_MAX_MM, self.leg_kx * dead(ep + LEG_LEAD_S * self.rate_p, LEG_DZ)))
        self.w_neck = max(-NECK_MAX, min(NECK_MAX, self.k_neck * dead(ep, self.dz_neck)))

    # ---- motion primitives --------------------------------------------------------------------------------
    def run(self, secs, label, fn, tilt=True):
        """fn(u) -> scripted target for u in (0, 1]."""
        self.h.label = label
        n = max(1, int(round(secs / self.dt)))
        for k in range(1, n + 1):
            self.tick(fn(k / n), tilt)

    def move(self, q_goal, secs, label, tilt=True):
        """Minimum jerk; a move that starts while the target is moving brings that speed to zero over CARRY_S."""
        q0, q1, v0 = self.q_base.copy(), np.asarray(q_goal, float), self.v_base.copy()

        def fn(u):
            s = min(1.0, u * secs / CARRY_S)
            return q0 + (q1 - q0) * mj(u) + v0 * CARRY_S * (s - 6 * s ** 3 + 8 * s ** 4 - 3 * s ** 5)
        self.run(secs, label, fn, tilt)

    def stay(self, secs, label, tilt=True):
        q0 = self.q_base.copy()
        self.run(secs, label, lambda u: q0, tilt)

    def say(self, msg):
        if not self.session:               # a session says its own few words; the details go to the log only
            self.ui.say(msg)
        if self.h.full is not None:
            self.h.full.event("play", msg)

    def _disarm(self):
        self.standing = self.guard = False
        self.w_ank = self.w_roll = self.w_neck = self.w_leg = 0.0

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
        if self.ref_box is not None:         # a session: never far from the first quiet angle since it was put down
            self.ref_p = min(self.ref_box[1], max(self.ref_box[0], self.ref_p))
        self.sway_hist = [0.0] * len(self.sway_hist)
        self.rate_p = self.rate_r = 0.0
        self._fp = self._fr = 0
        self.standing = self.guard = True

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
                q[hy] += self.look * D(keyed(WAKE_LOOK, u * WAKE_LOOK[-1][0]))
            return q
        self.run(WAKE_LOOK[-1][0], "play wake", fn)
        self.char_want = 1.0

    def headtest(self):
        """Sitting, legs still. One head joint at a time: the same smooth move driven in the HT_WAYS, then a hand wiggle."""
        if not self.is_sitting():
            self.sit()
        sp = getattr(self.h.io, "speeds", None)
        old = dict(sp) if sp else None
        q0 = self.q_base.copy()
        steps_per_deg = 1024 / 300.0                        # SCS0009
        try:
            for j in ("head_yaw", "head_roll"):
                i = self.head.get(j)
                if i is None:
                    continue
                last = 0.0
                for n, way in enumerate(HT_WAYS if j == "head_yaw" else HT_WAYS[:4]):
                    A, L = HT_DEG[j], HT_LEAD[j] if way in ("lead", "both") else 0.0
                    peak = 1.875 * 2 * A / 1.5              # deg/s, the longest leg of HT_KEYS
                    if sp is not None:
                        sp["scs0009_speed"] = int(round(HT_CAP * peak * steps_per_deg)) if way in ("cap", "both") else 0
                    # the lead swings to the side of the next move as that move starts, and stays there in the rest
                    lk = ((0.0, last), (HT_LEAD_S, L), (1.4, L), (1.4 + HT_LEAD_S, -L), (3.4, -L), (3.4 + HT_LEAD_S, L))
                    self.say(f"  head test: {j} {way}")
                    T = HT_KEYS[-1][0]

                    def fn(u, A=A, i=i, lk=lk, T=T):
                        q = q0.copy()
                        q[i] += D(A * keyed(HT_KEYS, u * T) + keyed(lk, u * T))
                        return q
                    self.run(T, f"play ht {j} {n} {way}", fn)
                    last = L
                if sp is not None:
                    sp["scs0009_speed"] = 0
                self.move(q0, 0.5, "play ht centre")
            for word in ("LEFT-RIGHT", "SIDE TILT"):
                self.say(f"  >>> NOW gently wiggle the head by hand, {word}, for 8 s (servos hold; body held with the other hand)")
                self.stay(8.0, f"play ht wiggle {word}")
        finally:
            if old is not None:
                sp.update(old)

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

    def _cycle(self, name, cycles, sway_deg, lift=0.0, stride=0.0, bounce=0.0, period=PERIOD_S, diff=0.0, hike=0.0):
        """`cycles` sway periods in G. Envelopes over the part: sway in over the first 2 cycles and out over the
        last 2; lift from cycle 1.5 to its top at 3.5; stride from 3 to 5; both back to zero before the sway fades."""
        cycles = int(round(cycles * PERIOD_S / period))
        T = cycles * period
        c = lambda x: x / cycles  # noqa: E731
        self.h.label = f"play {name}"

        def fn(u):
            ph = (u * cycles) % 1.0
            e_s = window(u, 0.0, c(2.0), c(cycles - 2.0), 1.0)
            swell = 0.75 + 0.25 * math.sin(2 * math.pi * u * cycles / 4.0) if lift == 0.0 and hike == 0.0 else 1.0   # swell and settle
            e_l = window(u, c(1.5), c(3.5), c(cycles - 3.0), c(cycles - 1.5))
            e_x = window(u, c(3.0), c(5.0), c(cycles - 4.0), c(cycles - 2.5))
            roll = sway_deg * e_s * swell
            dz = bounce * e_s * (0.5 - 0.5 * math.cos(4 * math.pi * ph))
            return self.gait.legs(ph, D(roll), lift * e_l, stride * e_x, dz, ds=self.lift_ds, lift_phase=self.lift_phase,
                                  diff=diff * e_l, hike=D(hike) * e_l)
        self.rate_pitch = self.lift_rate if (lift or hike) else RATE_PITCH
        self.lifting = bool(lift or hike)
        try:
            self.run(T, f"play {name}", fn)
        finally:
            self.rate_pitch = RATE_PITCH
            self.lifting = False

    def sway(self):
        self.say(f"  happy sway: {CYCLES['sway']} s, hip rolls up to {SWAY_DEG:g} deg")
        self._cycle("sway", CYCLES["sway"], SWAY_DEG, bounce=BOUNCE_M, period=self.sway_period)

    def lift(self):
        self.say(f"  half waddle: weight side to side, the free foot lifts up to {1000 * self.lift_m:.0f} mm, {CYCLES['lift']} s")
        self._cycle("lift", CYCLES["lift"], self.lift_sway, lift=self.lift_m, period=self.lift_period, diff=self.diff_m, hike=self.hike)

    def steps(self):
        self.say(f"  small steps: +-{500 * self.stride_m:.0f} mm stride, {CYCLES['steps']} s")
        self._cycle("steps", CYCLES["steps"], self.lift_sway, lift=self.lift_m, stride=self.stride_m, diff=self.diff_m,
                    hike=self.hike, period=self.step_period)

    def rock(self):
        """One smooth sideways weight shift and release, legs then held still: the body's own rock is what follows."""
        self.rate_pitch, self.lifting = self.lift_rate, True      # raw roll limits; no hip-roll correction to disturb it
        try:
            for a in self.rock_list:
                self.say(f"  rock: hips {a:g} deg to the side and back, then still")

                def fn(u, a=a):
                    t = u * 3.0
                    return self.gait.legs(0.25, D(a * window(t, 0.0, self.rock_s, self.rock_s, 2 * self.rock_s)))
                self.run(3.0, f"play rock {a:g}", fn)
        finally:
            self.rate_pitch, self.lifting = RATE_PITCH, False

    def tip(self):
        """Legs and head held still, balance off, guard on but wider: a hand tips the body gently to one side and lets go;
        the log then holds the free rock. Either side in any order, tip_n good ones each (or tip_s seconds). A guard trip
        glides back to the stance (balance on) and the counting goes on, at most MAX_TRIPS times."""
        keep = self.balance_on, self.watch_roll, self.rate_roll, self.rate_pitch, self.watch_more, self.char_want

        def quiet():
            self.balance_on, self.watch_roll, self.rate_roll = False, TIP_ROLL, TIP_RATE
            self.rate_pitch, self.watch_more, self.char_want = TIP_RATE_PITCH, TIP_PITCH_MORE, 0.0
            self.w_ank = self.w_roll = self.w_neck = self.w_leg = 0.0

        def normal():
            self.balance_on, self.watch_roll, self.rate_roll, self.rate_pitch, self.watch_more, self.char_want = keep
        good, t_end = {"LEFT": 0, "RIGHT": 0}, self.t + self.tip_s
        self.say(f"\n  >>> TIP IT SIDEWAYS until one foot lifts, then LET GO. {self.tip_n:g} times to each side, any order; "
                 f"I count them.")
        quiet()
        try:
            self.stay(2.0, "play tip settle")
            if self.tip_neck:
                q = self.q_base.copy()
                q[self.iN] += D(self.tip_neck)
                self.move(q, 2.0, "play tip neck")
            while self.t < t_end and min(good.values()) < self.tip_n:
                try:
                    self._tips(good, t_end)
                except Tipped as e:
                    normal()
                    self.char_want = 0.0
                    if not self.recover(str(e)) or self.trips >= MAX_TRIPS:
                        return False
                    quiet()
                    self.say("      That one does not count. Standing again: go on when it is still.")
            self.say(f"      Done: {good['LEFT']} left, {good['RIGHT']} right. Hands off.")
            self.stay(1.0, "play tip free")
            if self.tip_neck:
                self.move(self.G, 2.0, "play tip neck")
        finally:
            normal()

    def _tips(self, good, t_end):
        """Count free rocks until both sides have tip_n, telling the user after every push whether it counted."""
        from harness import pitch_roll_deg
        label, tick, peak = "play tip free", self.dt * self.sub, 0.0
        self.stay(0.5, label)
        r0 = pitch_roll_deg(self.h.g_b)[1]
        while self.t < t_end and min(good.values()) < self.tip_n:
            self.stay(tick, label)
            x = pitch_roll_deg(self.h.g_b)[1] - r0
            if abs(x) > abs(peak):
                peak = x
            sg = 1.0 if peak > 0 else -1.0
            if abs(peak) < 0.8 or sg * x > 0.4 * abs(peak):
                continue
            rate, t1 = 0.0, self.t                          # on its way back: how fast does it pass through level?
            while self.t - t1 < 1.2:                        # (so the rock also dies out in the log)
                if self.t - t1 < 0.2:
                    rate = max(rate, sg * math.degrees(float(self.h.gyro_b[0])))
                self.stay(tick, label)
            side, a = ("LEFT" if sg > 0 else "RIGHT"), abs(peak)
            if a < TIP_MIN:
                self.say(f"      {side}: only {a:.1f} deg, push a little further (4 to 8)")
            elif rate < TIP_FALL:
                self.say(f"      {side}: {a:.1f} deg, but eased back by hand: let go faster")
            else:
                good[side] += 1
                self.say(f"      {side}: good, {a:.1f} deg.   So far {good['LEFT']} left, {good['RIGHT']} right")
            peak, r0 = 0.0, pitch_roll_deg(self.h.g_b)[1]

    def stomp(self):
        """The stomp ladder: one Stomp after another (every combination of the listed settings), 2 s of standing between.
        Only the ankles balance, with the walking gains; hip rolls and neck belong to the stomp. A guard trip plants both
        feet (smooth glide to the stance) and ends the ladder: the next setting would be a bigger one."""
        keep = self.rate_pitch, self.watch_more, self.char_want, self.dz_neck
        self.char_want = 0.0
        self.stay(1.0, "play stomp settle")
        self.cut = ""                       # why the parts after this one were left out (the session shows it)
        low, low_mm, low_even = LowGait(self.gait, self.stomp_crouch), self.stomp_crouch, 0
        if self.session and np.allclose(low.home, self.q_base, atol=1e-6):      # it already stands in this stance: only take the reference again
            self._arm()
        elif self.stomp_crouch:
            self.move(low.home, SQUAT_S, "play stomp squat")
            self.stay(0.5, "play stomp settle")
            self._arm()
        try:
            todo = list(self.stomps)
            for n, st in enumerate(todo, self.try0):       # a turn in place adds its next short try to `todo` itself
                if n > self.try0 and self.stop_asked is not None and self.stop_asked():
                    self.cut = "you pressed 0"
                    break
                even = getattr(todo[0], "even", 0)
                if getattr(st, "crouch", self.stomp_crouch) != low_mm or even != low_even:      # this part has its own stance: glide there first
                    low_mm = getattr(st, "crouch", self.stomp_crouch)
                    low = LowGait(self.gait, low_mm, even)
                    self.move(low.home, EVEN_S if even else SQUAT_S, "play stomp squat")
                    self.stay(0.5, "play stomp settle")
                    if even != low_even:          # the trunk now stands about 1.4 deg straighter: a new reference for the guard
                        low_even = even
                        self._arm()
                    if hasattr(st, "chain") and not self.calm("play stomp settle", CHAIN_CALM, CHAIN_WAIT):
                        self.cut = "it was still rocking front to back"
                        self.say("      still rocking front to back after the change of height: no further parts")
                        break
                self.turned, self.n_try = 0.0, n + 1
                o = {k: getattr(st, k) for k in ("period", "diff", "rock", "lift", "head", "neck")}
                tag = "T{period:g} push{diff:g} rock{rock:g} lift{lift:g} head{head:g} neck{neck:g}".format(**o)
                self.say(f"  stomp {n + 1}/{self.try0 + len(todo)}: {tag}, {st.seconds:.1f} s")
                q0, k0 = self.q_base.copy(), self.k
                i_h = self.head.get("head_roll") if st.head else None
                self.rate_pitch, self.watch_more, self.dz_neck = STOMP_RATE_PITCH, STOMP_PITCH_MORE, 1e3
                self.lifting, self.stomping, self.stomp_lean = True, True, [0.0, 0.0]
                roll0, self.stomp_roll = self.stomp_roll, getattr(st, "guard", self.stomp_roll)
                step0 = self.h.max_step_deg
                try:
                    self.h.max_step_deg = gait_step_deg(self.h)      # only while the gait itself runs
                    if getattr(st, "goal", 0.0):
                        self.turn_to(st, f"play stomp {n + 1} {tag} turn{st.goal:g}", q0, low)
                    elif getattr(st, "hold", 0) == 3:
                        self.tip_stand(f"play stomp {n + 1} {tag} tipstand", low)
                    elif getattr(st, "hold", 0) == 2:
                        self.feel(f"play stomp {n + 1} {tag} feel", low)
                    elif getattr(st, "hold", 0):
                        self.one_foot(st, f"play stomp {n + 1} {tag} onefoot", q0, low)
                    else:
                        self.run(st.seconds, f"play stomp {n + 1} {tag}",
                                 lambda u, st=st, q0=q0: self.faded(st, u * st.seconds) or st.target(u * st.seconds, q0, low, self.iN if st.neck else None, i_h))
                    self.h.max_step_deg = step0
                    self.stay(0.6, f"play stomp {n + 1} settle")
                    calm = self.calm(f"play stomp {n + 1} settle", *((CHAIN_CALM, CHAIN_WAIT) if hasattr(st, "chain") else ()))      # still with the stomp's ankle gains and limits
                except Tipped as e:
                    self.h.max_step_deg = step0
                    self.say(f"      stopped at {(self.k - k0) * self.dt:.1f} s")
                    self.trips = MAX_TRIPS          # stand, then sit: no further parts
                    self.fade = 1.0                 # tipping: the ankles help again
                    self.recover(str(e), STOMP_BACK_S, low.home)      # never up, out of the squat, while it tips
                    return False
                finally:
                    self.h.max_step_deg = step0
                    self.lifting = self.stomping = False
                    self.stomp_roll = roll0
                    self.fade = 1.0
                    self.rate_pitch, self.watch_more, _, self.dz_neck = keep
                self.say(f"      leaned up to {self.stomp_lean[1]:.0f} deg left, {-self.stomp_lean[0]:.0f} deg right")
                if not calm:
                    self.cut = "it was still rocking front to back"
                    self.say(f"      still rocking front to back after {0.6 + (CHAIN_WAIT if hasattr(st, 'chain') else CALM_MAX_S):g} s: no further tries")
                    break
                if getattr(st, "spot", 0.0):
                    left, got = st.spot - self.turned, abs(self.turned)
                    done = getattr(st, "tries", 0) + 1
                    self.say(f"      turned {self.turned:+.0f} deg by the gyro, {left:+.0f} still to go")
                    if getattr(st, "goal", 0.0):          # one go: another only if a growing swing cut this one short
                        if left * st.spot > 0 and abs(left) > 8.0 and done < CHAIN_MAX:
                            import dataclasses
                            nx = dataclasses.replace(st, cycles=int(20 + abs(left) / 1.5))
                            nx.goal = nx.spot = left
                            nx.tries, nx.crouch, nx.chain, nx.guard = done, st.crouch, True, st.guard
                            todo.insert(n + 1 - self.try0, nx)
                    elif left * st.spot > 0 and abs(left) > 0.5 * got and done < (CHAIN_MAX if hasattr(st, "chain") else TURN6_MAX if hasattr(st, "crouch") else SPOT_MAX):      # nearer with one more try than without
                        import dataclasses
                        nx = dataclasses.replace(st)
                        nx.spot, nx.tries = left, done
                        if hasattr(st, "crouch"):
                            nx.crouch = st.crouch
                            if hasattr(st, "chain"):
                                nx.chain, nx.guard = True, st.guard
                            # the last try only as long as what is left needs (about 2 deg per cycle on the robot)
                            nx.cycles = int(min(st.cycles, max(2, round(st.cycles * abs(left) / max(got, 1.0)))))
                        todo.insert(n + 1 - self.try0, nx)
                self.stay(0.2, "play stomp rest")
            if self.session:
                if not np.allclose(self.G, self.q_base, atol=1e-6):      # the turn's own stance is 4 mm lower: back to the one it waits in
                    self.move(self.G, EVEN_S if low_even else SQUAT_S, "play stomp back up")
                    self.stay(0.5, "play stomp settle")
                    self._arm()
            elif low_mm:
                self.move(self.G, SQUAT_S, "play stomp back up")
                self.stay(0.3, "play stomp settle")
        finally:
            self.lifting = self.stomping = False
            self.rate_pitch, self.watch_more, self.char_want, self.dz_neck = keep

    def faded(self, st, t):
        """Ankle balance full in the gait, then down to ankle_end together with the gait's own fade-out; it stays there until calm.
        Why: after the gait the late ankle (64 ms servo delay) feeds the front-back rocking (logs, 25 Dec)."""
        left = min(1.0, max(0.0, (st.total - t / st.period) / st.ramp))
        self.fade = self.ankle_end + (1.0 - self.ankle_end) * rc(left)

    def turn_to(self, st, label, q0, low):
        """Turn on the spot until the gyro has counted st.goal deg (+ = to its left): when what is turned, plus what the fade-out still
        adds (FADE_TURN cycles' worth), reaches the goal, the fade-out starts. st.cycles is the most it may take.
        Looked at every tick. Until 26 Dec it was once per 38 ticks, but a cycle is 37.5: after 30 cycles the count was 0.4 cycle behind,
        so the last full cycle was cut short (87-89 instead of 90), and beyond 75 cycles the fade-out would have begun with a jump."""
        self.h.label = label
        yaw, Y = 0.0, [0.0]                       # Y[k] = yaw after k ticks
        ending, k = False, 0
        sgn = 1.0 if st.goal > 0 else -1.0
        per = max(1, int(round(st.period / self.dt)))
        watch, seen, why = hasattr(st, "chain"), [], ""
        while k * self.dt < st.seconds - 1e-9:
            k += 1
            self.faded(st, k * self.dt)
            self.tick(st.target(min(k * self.dt, st.seconds), q0, low))
            yaw += heading_rate(self.h.g_b, self.h.gyro_b) * self.dt
            Y.append(yaw)
            c = k * self.dt / st.period
            if watch and not ending and st.ramp <= c < st.cycles + st.ramp:
                seen = (seen + [self.err_p])[-per - 1:]
                if max(seen) - min(seen) > SWING_MAX:
                    why = f"the front-back swing grew to {max(seen) - min(seen):.1f} deg"
                elif k % per == 0 and self.stop_asked is not None and self.stop_asked():
                    why = self.cut = "you pressed 0"
                if why:
                    st.cycles, ending = c - st.ramp, True             # fade out from right here: the envelope is 1 now, so nothing jumps
                    self.say(f"      pausing the turn at {yaw:+.0f} deg: {why}")
            if not ending and st.ramp + 1 <= c < st.cycles + st.ramp:
                n = max(1, min(3, int(c - st.ramp)))                    # the rate over the last 1..3 full cycles
                mean = lambda i: sum(Y[i - per + 1:i + 1]) / per  # noqa: E731  yaw half a cycle before i, without the swing inside a cycle
                now = sgn * mean(k)
                rate = max(0.0, (now - sgn * mean(k - n * per)) / n) if k >= (n + 1) * per else 0.0      # deg per cycle
                if now + (0.5 + FADE_TURN) * rate >= abs(st.goal):
                    st.cycles, ending = c - st.ramp, True               # fade out from right here: the envelope is 1 now, so nothing jumps
        self.say(f"      turned {yaw:+.0f} deg by the gyro (asked {st.goal:+.0f}) in {k * self.dt:.0f} s")

    def go_settle(self, label, fn, travel, head=0.0):
        """Point to point the friend's way (his glide(), head_move.py; user, 29 Dec 2026): ONE half-cosine S, the time follows from the distance, then it rests there.
        Why not slower: our neck servo stands still 58 % of the time at 1-3 deg/s and 5 % above 25 deg/s (play_work/neck_shape.py): creeping is what looks odd.
        fn(x) -> pose, x = 0..1; travel / head = the farthest leg / head joint, deg."""
        T = max(GO_MIN, travel * math.pi / 2 / GO_LEG, head * math.pi / 2 / GO_HEAD)
        self.run(T, label, lambda u: fn(rc(u)))
        self.run(GO_REST, label, lambda u: fn(1.0))

    def tip_stand(self, label, low):
        """Tipping only (29 Dec 2026, user's idea; EXPLORATION): the weight glides over the left foot, nothing pushes, the right foot stays touching.
        Pose from play_work/onefoot_pose2.py (CAD, clear of itself). The guard's reference moves with the planned lean, so its limits stay as tight as standing."""
        q0, p0, r0, g0 = low.home.copy(), self.ref_p, self.ref_r, self.stomp_roll
        self.fade, self.stomp_roll = 0.0, TIP_GUARD
        at = lambda n, x: sum(a * x ** (k + 1) for k, a in enumerate(TIP_PATH[n]))  # noqa: E731

        head = {n for n in self.names if "neck" in n or "head" in n}
        far = lambda S: max(abs(at(n, k / 20)) for n in S for k in range(21))  # noqa: E731
        d_head, d_legs = far(head), far(set(self.names) - head)

        def pose(x):                   # head, neck and body together: the path keeps the weight over the feet front to back only as a whole
            self.ref_p, self.ref_r = p0 + at("lean pitch", x), r0 + at("lean roll", x)
            return q0 + np.array([D(at(n, x)) for n in self.names])
        try:
            self.go_settle(f"{label} over", pose, d_legs, d_head)
            self.run(TIP_HOLD_S, f"{label} hold", lambda u: pose(1.0))
            self.go_settle(f"{label} back", lambda x: pose(1.0 - x), d_legs, d_head)
        finally:
            self.ref_p, self.ref_r, self.stomp_roll, self.fade = p0, r0, g0, 1.0

    def feel(self, label, low):
        """The duck measures how it stands (29 Dec 2026, user's idea; EXPLORATION). Both feet stay down, nothing is lifted, every move is a slow
        sine that grows and fades; the ankle balance is off so that only these moves are in the log. Reader: play_work/feel_read.py.
        rest; lean = both ankles only; shift = body level, forward and back; squat at three body tilts (a joint tells its load only while it moves)."""
        ix = low.ix

        def pose(lean=0.0, shift=0.0, tilt=0.0, dip=0.0):          # deg, mm, deg (+ = to its left), mm
            q = low.home.copy()
            h_mm = FEEL_HALF * math.sin(math.radians(tilt))         # the lower hip's leg gets shorter, so both soles stay flat
            for side, sg in (("left", 1.0), ("right", -1.0)):
                _, hr, hp, kn, ak = ix[side]
                a = low.ik(1e-3 * shift, 1e-3 * (dip + sg * h_mm))
                q[hr] += D(tilt)
                q[hp] += sg * a[0]
                q[kn] -= sg * (a[1] - a[0])
                q[ak] -= sg * a[1]
                q[ak] += sg * D(lean)
            return q

        def swing(name, fn):                                       # FEEL_N full swings, half a swing to grow and to fade
            T, tot = FEEL_T, (FEEL_N + 2) * FEEL_T
            env = lambda t: rc(min(1.0, t / T, (tot - t) / T))  # noqa: E731
            self.run(tot, f"{label} {name}", lambda u: fn(env(u * tot) * math.sin(2 * math.pi * u * tot / T)))

        self.fade = 0.0
        self.move(low.home, 0.5, f"{label} rest")
        self.stay(2.0, f"{label} rest")
        swing("lean", lambda x: pose(lean=FEEL_LEAN * x))
        swing("shift", lambda x: pose(shift=FEEL_SHIFT * x))
        was = 0.0
        for t in (0.0, -FEEL_TILT, FEEL_TILT):
            self.go_settle(f"{label} to tilt", lambda x, a=was, b=t: pose(tilt=a + (b - a) * x), abs(t - was))
            was = t
            self.stay(0.6, f"{label} tilt{t:+g}")
            swing(f"squat{t:+g}", lambda x, t=t: pose(tilt=t, dip=FEEL_DIP * x))
        self.go_settle(f"{label} back", lambda x: pose(tilt=was * (1 - x)), abs(was))
        self.fade = 1.0

    def one_foot(self, st, label, q0, low):
        """One-foot tries inside the rock on the spot (28 Dec 2026, user's idea; to see the physics, EXPLORATION). Always the LEFT foot stands:
        its sole's inner edge is 34 mm from the centre of mass, the right one's 40 mm (CAD).
        While the body rolls to its left through the middle, the gait clock is slowed to a stop, the right foot is pulled up and both hip rolls push
        the body further over the left foot (the measured lean, so the sole stays flat, plus ONE_PUSH). Lean and lean rate decide together:
        x = lean + rate / ONE_LAM. x small = falling back to the right foot, x large = falling out over the left foot, neither for ONE_HOLD_S = held.
        Every ending glides both feet to the stance; one try per run. Nothing jumps: every added part has its own speed limit."""
        self.one = []
        try:
            self._one_foot(st, label, q0, low)
        finally:                                   # also after a guard stop: the tries that ended before it
            for a in self.one:
                a.pop("seen")
                a.update({k: round(a[k], 2) for k in ("lean_most", "hip_most", "foot_most", "s")})
                self.say(f"      {a['end']} (seen after {a['s']:.2f} s) | lean back where the foot was lifted after {a.get('away_s')} s | at lift-off lean {a['lean_lift']:+.1f} deg, {a['rate_lift']:+.0f} deg/s | most lean {a['lean_most']:+.1f} deg | hips pushed {a['hip_most']:.0f} deg | pull {a.get('slowing', 0):+d} deg/s2")
            if not self.one:
                self.say("      no try finished: it never rolled to its left fast enough, or the guard came first")

    def _one_foot(self, st, label, q0, low):
        self.h.label = label
        c, sp, U, H, T = 0.0, 1.0, 0.0, 0.0, None
        was, first, stop = 0.0, st.ramp + 1.0, st.ramp + st.cycles
        while c < st.total - 1e-9:
            r, w = self.err_r, -math.degrees(float(self.h.gyro_b[0]))        # deg and deg/s, + = to its left
            x = r + w / ONE_LAM
            if T is None and first <= c <= stop and was < 0.0 <= r and w > ONE_RATE:
                T = dict(lean_lift=round(r, 1), rate_lift=round(w, 1), lean_most=r, hip_most=0.0, foot_most=0.0, s=0.0, seen=[], end="")
                self.h.label = label + " up"
            was = r
            if T is not None:
                T["s"] += self.dt
                T["lean_most"], T["hip_most"] = max(T["lean_most"], r), max(T["hip_most"], H)
                T["seen"].append((T["s"], r, w))
                if x > ONE_OUT:
                    T["end"] = "FALLING OUT, over the left foot"
                elif r > ONE_LEAN:
                    T["end"] = "STOPPED at the lean limit"
                elif T["s"] > 0.06 and w < 0.0 and x < ONE_BACK:
                    T["end"] = "FALLING BACK, to the right foot"
                elif T["s"] >= ONE_HOLD_S:
                    T["end"] = "HELD"
                if T["end"]:                           # one try per run: both feet glide to the stance, and it stands there
                    self.one.append(T)
                    self.h.label = label + " down"
                    qa, qb, n = self.q_base.copy(), low.home, max(1, int(round(ONE_DOWN_S / self.dt)))
                    top = float(np.degrees(np.abs(qb - qa)).max()) * 1.875 / ONE_DPS
                    n = max(n, int(math.ceil(top / self.dt)))
                    for k in range(1, n + 1):
                        self.fade = 1.0
                        self.tick(qa + (qb - qa) * mj(k / n))
                        T["seen"].append((T["s"] + k * self.dt, self.err_r, -math.degrees(float(self.h.gyro_b[0]))))
                    k = [(a, d) for a, b, d in T["seen"] if a > 0.06 and b > T["lean_lift"]]
                    if len(k) > 5:
                        T["slowing"] = round(float(np.polyfit([a for a, _ in k], [d for _, d in k], 1)[0]))      # deg/s2, minus = pulled back to the right foot
                    back = [a for a, b, _ in T["seen"] if a > 0.06 and b <= T["lean_lift"]]
                    T["away_s"] = round(back[0], 2) if back else None      # until the lean is back where the foot was lifted
                    T["lean_most"] = max(b for _, b, _ in T["seen"])
                    return
            up = T is not None
            sp = max(0.0, sp - self.dt / 0.10) if up else min(1.0, sp + self.dt / 0.15)
            c = min(st.total, c + sp * self.dt / st.period)
            self.faded(st, c * st.period)
            o = st.offsets(c * st.period)
            u_to = max(0.0, ONE_UP - 1e3 * o["up_right"]) if up else 0.0
            U += max(-ONE_MM_S * self.dt, min(ONE_MM_S * self.dt, u_to - U))
            h_to = min(ONE_HIP, max(0.0, r) + ONE_PUSH) if up else 0.0
            H += max(-ONE_DEG_S * self.dt, min(ONE_DEG_S * self.dt, h_to - H))
            q = st.target(c * st.period, q0, low)
            if U:                                  # the right leg shorter by U mm on top of the gait
                a0, a1 = low.ik(o["x_right"], o["up_right"]), low.ik(o["x_right"], o["up_right"] + 1e-3 * U)
                _, _, hp, kn, ak = low.ix["right"]
                q[hp] -= a1[0] - a0[0]
                q[kn] += (a1[1] - a1[0]) - (a0[1] - a0[0])
                q[ak] += a1[1] - a0[1]
            q[self.iRL] += D(H)
            q[self.iRR] += D(H)
            q = self.q_base + np.clip(q - self.q_base, -D(ONE_DPS) * self.dt, D(ONE_DPS) * self.dt)      # the sum of all parts, too, stays under the 220 deg/s of every gait
            if up:
                T["foot_most"] = max(T["foot_most"], 1e3 * o["up_right"] + U)
            self.tick(q)

    def calm(self, label, limit=CALM_DEG, wait=CALM_MAX_S):
        """Stand until the front-back rocking of the last 0.7 s (one swing) is under `limit` deg; False if it never is."""
        seen = []
        for i in range(round(wait / 0.1)):
            self.stay(0.1, label)
            seen = (seen + [self.err_p])[-8:]
            if len(seen) == 8 and max(seen) - min(seen) < limit:
                self.say(f"      calm {0.6 + 0.1 * (i + 1):.1f} s after the try")
                return True
        return False

    def recover(self, why, back_s=ABORT_S, to=None):
        """The guard tripped: glide back to G (or to the pose `to`) (corrections fade), stand a moment, re-take the reference."""
        self.trips += 1
        self.why = why
        self.say(f"  GUARD: {why} -> back to the stance ({back_s:g} s)")
        if self.h.full is not None:
            self.h.full.event("guard", why)
        self.guard = False                   # no second trip on the way back; the balance keeps working
        goal = self.G if to is None else to
        far = float(np.degrees(np.abs(np.asarray(goal, float) - self.q_base)).max())      # from a far pose (tipped stand) back_s would be refused as too big a step: only then longer
        back_s = max(back_s, 1.875 * far * self.h.dt / (0.7 * self.h.max_step_deg))
        self.move(goal, back_s, "play guard back to G", tilt=True)
        self.stay(STAND_S, "play guard settle")
        self._fp = self._fr = 0
        self.guard = True                    # same reference as before: a new one would hide a lean that stayed
        ok = abs(self.err_p) < RESUME_DEG and abs(self.err_r) < RESUME_DEG
        if not ok:
            self.say(f"  still leaning (pitch {self.err_p:+.1f}, roll {self.err_r:+.1f} deg): sitting")
        return ok

    def routine(self, parts):
        done = []
        for p in parts:
            if p in ("sway", "lift", "steps", "rock", "tip", "stomp") and not self.is_standing():
                if not self.rise():
                    self.say(f"  {p}: skipped (could not stand up)")
                    continue
            if p == "wake" and not self.is_sitting():
                continue
            try:
                ok = getattr(self, p)()
                done.append(p if ok is not False else p + " (aborted)")
            except Tipped as e:
                ok = self.recover(str(e))
                done.append(p + " (guard)")
                if not ok:
                    break
                if self.trips >= MAX_TRIPS:
                    self.say(f"  {self.trips} guard trips: sitting down and ending")
                    break
        self.char_want = 0.0
        if not self.is_sitting():
            self.sit()
        self.stay(2.5, "play end")               # the head comes to rest first (2 s fade)
        self.say(f"RESULT play: {done}; guard trips {self.trips}; largest lean while standing: forward "
                 f"{self.peak['fwd']:+.1f}, back {self.peak['back']:+.1f}, roll off the sway {self.peak['roll']:.1f} deg")
        return done


STOMP_LISTS = ("stomp_t", "stomp_push", "stomp_rock", "stomp_lift", "stomp_head", "stomp_neck")
# hard limits: outside them the sim has not been looked at, or it fell (play_work/ladder.py, 2026-12-24)
STOMP_LIMITS = dict(stomp_t=(0.4, 1.6), stomp_push=(0.0, 9.0), stomp_rock=(-10.0, 10.0), stomp_lift=(0.0, 18.0),
                    stomp_head=(-15.0, 15.0), stomp_neck=(-8.0, 8.0))


SPOT_MAX = 30                                             # short tries at most, per p part


# The turn in place that held on the robot, 6 tries of 6 (Run 6 on 24 Dec, Run 31 on 25 Dec with pads), with its own lower stance.
TURN6 = dict(period=0.75, diff=4.0, rock=6.0, lift=0.0, duty=0.4, phase=0.1, turn=6.0, sphase=0.05, stride_l=0.0, stride_r=0.0,
             ramp=2.0, side=0.5, head=0.0, neck=0.0, bounce=0.0)      # whole, so a walk with other settings in the same run cannot change it
TURN6_CROUCH = 12.0                                       # mm (option turn_crouch puts the turn into another height)
STOMP_DPS = 220.0     # deg/s, fastest joint of a scripted stomp gait, on paper (user, 26 Dec: 220 is fine; before: 170)


def heading_rate(g_b, w):
    """deg/s of the HEADING, + = to its left. Not gyro . up: while the body rolls and pitches out of step that one also counts the wobble
    (robot logs of 26 Dec: it said 180 where the body had turned about 160)."""
    gx, gy, gz = (float(v) for v in g_b)
    n = max(1e-6, math.sqrt(gx * gx + gy * gy + gz * gz))
    roll = math.atan2(-gy, -gz)
    return math.degrees((float(w[1]) * math.sin(roll) + float(w[2]) * math.cos(roll)) / max(0.1, math.sqrt(max(0.0, 1.0 - (gx / n) ** 2))))


def gait_step_deg(h):
    """The harness's refusal of a jump per write, for the stomp gaits only: the same margin as before above STOMP_DPS. Everything else keeps its own."""
    return max(h.max_step_deg, STOMP_DPS / 0.85 * h.dt)
# One foot (28 Dec 2026). Push and lean limits in deg, lift in mm. ONE_LAM: how fast the body falls, sqrt(g / 131 mm) = 8.7 per s for a point weight, a little less with the body's own inertia
# tipped over the left foot: deg from the stand = a x + b x^2 + c x^3 + d x^4, x = 0..1; both soles stay flat where they are (play_work/onefoot_tip.py, CAD)
TIP_PATH = {
    "left_hip_yaw": (27.09, -0.20, 0.35, -0.19),
    "left_hip_roll": (16.64, -0.28, 0.43, -0.19),
    "left_hip_pitch": (-14.70, 0.00, -0.00, 0.00),
    "left_knee": (-17.22, -0.09, 0.13, -0.06),
    "left_ankle": (0.56, -0.42, 0.70, -0.36),
    "neck_pitch": (-44.90, -0.02, 0.13, -0.10),
    "head_pitch": (13.18, -0.07, 0.16, -0.10),
    "head_yaw": (89.20, 0.00, -0.00, 0.00),
    "head_roll": (-8.33, 0.18, -0.21, 0.07),
    "right_hip_yaw": (22.61, -36.16, 31.72, -10.94),
    "right_hip_roll": (16.53, 0.99, -0.49, -0.42),
    "right_hip_pitch": (3.32, 30.18, -66.79, 55.10),
    "right_knee": (23.15, 104.51, -200.50, 137.49),
    "right_ankle": (16.83, 77.67, -129.47, 80.76),
    "lean pitch": (-2.81, 7.82, 0.36, -0.42),
    "lean roll": (16.58, 1.57, -2.36, 0.34),
}
TIP_GUARD, TIP_HOLD_S = 6.0, 8.0      # guard about the planned lean (deg), hold (s)
GO_MIN, GO_LEG, GO_HEAD, GO_REST = 1.0, 24.0, 40.0, 0.4      # go_settle: shortest move (s), top speed of legs (his 15 deg/s mean) and head (he uses 50 up to 35 deg), rest (s)
FEEL_LEAN, FEEL_SHIFT, FEEL_TILT, FEEL_DIP, FEEL_T, FEEL_N, FEEL_HALF = 5.0, 10.0, 8.0, 4.0, 3.0, 6, 17.35      # self-measuring: deg, mm, deg, mm, s per swing, full swings, half the hip distance (mm, CAD)
ONE_LAM, ONE_RATE, ONE_BACK, ONE_OUT, ONE_LEAN, ONE_HOLD_S = 8.0, 12.0, 5.0, 28.0, 9.0, 1.0      # x: 15 = weight over the inner edge of the flat left sole (34 mm of 131), 32 = over its outer edge (83 mm); 9 deg of lean ends a try whatever x says
ONE_UP, ONE_PUSH, ONE_HIP, ONE_MM_S, ONE_DEG_S, ONE_DPS, ONE_DOWN_S = 6.0, 3.0, 8.0, 90.0, 90.0, 200.0, 0.3
TURN6_MAX = 12                                            # tries at most; 7 or 8 are expected for 180 deg
CHAIN_MAX, CHAIN_CYCLES, CHAIN_CALM, CHAIN_WAIT = 20, 4, 1.0, 8.0     # c part: short tries as in Run 41 (about 13 deg each), next one only when the swing is under 1 deg (0.5 each way), at most 8 s of waiting
SWING_MAX = 6.0      # deg, o part: front-back swing of the last 0.75 s that ends the turn early (it stands calm, then goes on). Robot logs, 25-26 Dec:
                     # 14 good pieces peaked at 3.3 to 6.7 (13 of them under 6); the three that tipped back passed 6 about 0.9 to 1.2 s before the end
TURN6_CYCLES = 10                                         # full cycles per try (it held with 4; more per try = less standing about)


def stomp_seq(o):
    """stomp_seq=w10+t180+w10: one after another, w<n> = walk n full cycles (n steps with each foot), t<deg> = turn on the spot by the
    gyro (+ left, - right) with stomp_turn as the foot turn. All other stomp settings are shared."""
    import dataclasses
    base, turn, L = stomp_list(dict(o, stomp_seq="", stomp_repeat=1.0)), abs(o["stomp_turn"]), []
    if len(base) != 1:
        raise ValueError("stomp_seq takes one setting, not lists")
    for w in str(o["stomp_seq"]).split("+"):
        v = float(w[1:])
        if w[0] == "w" and 1 <= v <= 20 and v == int(v):
            L.append(dataclasses.replace(base[0], cycles=int(v), turn=0.0))
        elif w[0] == "t" and 20 <= abs(v) <= 360 and 2.0 <= turn <= 10.0:
            st = dataclasses.replace(base[0], cycles=60, turn=math.copysign(turn, v),
                                     stride_l=-math.copysign(o["stomp_tstride"], v), stride_r=math.copysign(o["stomp_tstride"], v))      # turning left: right foot forward, left foot back
            st.goal = v
            L.append(st)
        elif w[0] == "p" and 20 <= abs(v) <= 360 and 2.0 <= turn <= 10.0:
            st = dataclasses.replace(base[0], cycles=4, turn=math.copysign(turn, v), stride_l=0.0, stride_r=0.0)      # the same gait as the walk, only with the feet turning
            st.spot = v
            L.append(st)
        elif w[0] == "c" and 20 <= abs(v) <= 200:
            st = dataclasses.replace(base[0], cycles=CHAIN_CYCLES, **dict(TURN6, turn=math.copysign(TURN6["turn"], v)))
            st.spot, st.crouch, st.chain = v, o["turn_crouch"], True
            st.guard = max(15.0, o["stomp_guard"])        # this turn sways more than the walk: its own sideways limit, as in Runs 31 and 41
            L.append(st)
        elif w[0] == "o" and 20 <= abs(v) <= 200:          # the same turn in ONE go: it ends when the gyro has counted v deg, or pauses when the swing grows
            st = dataclasses.replace(base[0], cycles=int(20 + abs(v) / 1.5), **dict(TURN6, turn=math.copysign(TURN6["turn"], v), shift=o["turn_shift"], shphase=o["turn_shphase"]))
            st.goal = st.spot = v
            st.crouch, st.chain, st.guard = o["turn_crouch"], True, max(15.0, o["stomp_guard"])
            L.append(st)
        elif w[0] == "s" and 1 <= v <= 20 and v == int(v):          # walk with the soft gait of the liked turn, in its own stance: only stride, its timing and the ramp come from the options
            st = dataclasses.replace(base[0], cycles=int(v), **dict(TURN6, turn=0.0, ramp=o["stomp_ramp"], sphase=o["stomp_sphase"], stride_l=o["stomp_stride"], stride_r=o["stomp_stride"]))
            st.crouch, st.guard = o["turn_crouch"], max(15.0, o["stomp_guard"])
            L.append(st)
        elif w[0] == "r" and 20 <= abs(v) <= 360:
            st = dataclasses.replace(base[0], cycles=TURN6_CYCLES, **dict(TURN6, turn=math.copysign(TURN6["turn"], v)))
            st.spot, st.crouch = v, o["turn_crouch"]
            L.append(st)
        else:
            raise ValueError("stomp_seq: o20..o200 (in place, in one go), c20..c200 (in place, short tries with a calm wait between), r20..r360 (in place, the turn of Runs 6 and 31), p20..p360 (in place, short tries), s1..s20 (walk, soft gait), w1..w20 or t20..t360 (t-90 = right), with stomp_turn 2..10")
    if not 1 <= len(L) <= 9:
        raise ValueError("stomp_seq: at most 9 parts")
    if any(hasattr(st, "chain") for st in L):             # a sequence with a c part: the walks too wait until it stands calm before what comes next
        for st in L:
            st.chain = True
    return L


def stomp_list(o):
    """Every combination of the '+'-separated lists, the last list changing fastest."""
    if o.get("stomp_seq"):
        return stomp_seq(o)
    L = []
    for k in STOMP_LISTS:
        v = [float(x) for x in str(o[k]).split("+")]
        lo, hi = STOMP_LIMITS[k]
        if any(not lo <= x <= hi for x in v):
            raise ValueError(f"{k} must be within {lo:g} .. {hi:g}")
        L.append(v)
    if not 1.0 <= o["stomp_ramp"] <= 6.0 or not 1 <= o["stomp_cycles"] <= 20 or not 0.25 <= o["stomp_duty"] <= 0.7 \
            or abs(o["stomp_side"]) > 3.0:
        raise ValueError("stomp_ramp 1..6, stomp_cycles 1..20, stomp_duty 0.25..0.7, stomp_side -3..3")
    if not (0.0 <= o["walk_kp"] <= 0.4 and 0.0 <= o["walk_kd"] <= 0.05 and 0.2 <= o["walk_rf"] <= 1.0 and 1.0 <= o["back_gain"] <= 1.5):
        raise ValueError("walk_kp 0..0.4, walk_kd 0..0.05, walk_rf 0.2..1, back_gain 1..1.5")
    if not 0.0 <= o["ankle_end"] <= 1.0:
        raise ValueError("ankle_end 0..1")
    if o["ankle_sub"] not in (1, 2, 4, 8):
        raise ValueError("ankle_sub 1, 2, 4 or 8")
    if not 0.0 <= o["turn_crouch"] <= 12.0:
        raise ValueError("turn_crouch 0..12 mm")
    if not 0.0 <= o["stomp_crouch"] <= 12.0 or o["stomp_repeat"] not in (1, 2, 3, 4) or not 8.0 <= o["stomp_guard"] <= STOMP_ROLL:
        raise ValueError(f"stomp_crouch 0..12 mm, stomp_repeat 1..4, stomp_guard 8..{STOMP_ROLL:g} deg")
    if not -20.0 <= o["stomp_tstride"] <= 20.0:
        raise ValueError("stomp_tstride -20..20 mm")
    if abs(o["stomp_turn"]) > 10.0 or abs(o["stomp_sphase"]) > 0.5 or abs(o["stomp_stride"]) > 30.0:
        raise ValueError("stomp_turn -10..10 deg, stomp_stride -30..30 mm, stomp_sphase -0.5..0.5")
    if not 0.0 <= o["turn_shift"] <= 3.0 or abs(o["turn_shphase"]) > 1.0:
        raise ValueError("turn_shift 0..3 mm, turn_shphase -1..1 cycles")
    if not 0.0 <= o["stomp_bounce"] <= 5.0 or abs(o["stomp_bphase"]) > 0.5:
        raise ValueError("stomp_bounce 0..5 mm, stomp_bphase -0.5..0.5 cycles")
    if abs(o["stomp_ystep"]) > 20.0:
        raise ValueError("stomp_ystep -20..20 deg")
    if abs(o["stomp_rphase"]) > 0.5 or not 0.0 <= o["stomp_sdip"] <= 5.0:
        raise ValueError("stomp_rphase -0.5..0.5 cycles, stomp_sdip 0..5 mm")
    if max(float(x) for x in str(o["stomp_lift"]).split("+")) > 10.0 and not (o["stomp_bounce"] >= 3.0 and min(float(x) for x in str(o["stomp_push"]).split("+")) >= 4.0):
        raise ValueError("a lift above 10 mm needs stomp_bounce >= 3 and stomp_push >= 4: without them the sim falls")
    return [Stomp(period=t, diff=p, rock=r, lift=li, head=h, neck=n, phase=o["stomp_phase"], duty=o["stomp_duty"],
                  side=o["stomp_side"], turn=o["stomp_turn"], stride_l=o["stomp_stride"] - math.copysign(o["stomp_tstride"], o["stomp_turn"]), stride_r=o["stomp_stride"] + math.copysign(o["stomp_tstride"], o["stomp_turn"]), sphase=o["stomp_sphase"], bounce=o["stomp_bounce"], bphase=o["stomp_bphase"], rphase=o["stomp_rphase"], sdip=o["stomp_sdip"], ystep=o["stomp_ystep"], cycles=int(o["stomp_cycles"]), ramp=o["stomp_ramp"])
            for t, p, r, li, h, n in itertools.product(*L) for _ in range(int(o["stomp_repeat"]))]


class LowGait:
    """`Gait` seen from a pose `mm` lower than G: same feet, same trunk angle, weight over the same spot of the foot."""
    BACK = 0.075          # the feet go this far back per mm of squat (sim, play_work/thigh.py)

    def __init__(self, gait, mm, even=0):
        """even: left-right mirrored stance, each pair at the mean of its two sides: 1 = hip yaw and hip roll, 2 = all five leg pairs.
        The captured home has the left foot ~3 mm lower and ~6 mm nearer the middle than the right (model, play_work/feet_even.py)."""
        self.g, self.ix = gait, gait.ix
        self.x0, self.z0 = -1e-3 * self.BACK * mm, 1e-3 * mm
        self.b0 = gait.ik(self.x0, self.z0)
        self.home = gait.home.copy()
        for side, sgn in (("left", 1.0), ("right", -1.0)):
            _, _, hp, kn, ak = self.ix[side]
            self.home[hp] += sgn * self.b0[0]
            self.home[kn] -= sgn * (self.b0[1] - self.b0[0])
            self.home[ak] -= sgn * self.b0[1]
        for a, b in list(zip(self.ix["left"], self.ix["right"]))[:{0: 0, 1: 2, 2: 5}[int(even)]]:
            self.home[a] = (self.home[a] - self.home[b]) / 2      # mirrored joints have opposite signs
            self.home[b] = -self.home[a]

    def ik(self, dx, dz):
        a = self.g.ik(dx + self.x0, dz + self.z0)
        return a[0] - self.b0[0], a[1] - self.b0[1]


def parse_opts(text):
    o = dict(hz=100.0, parts=DEFAULT_PARTS.replace(",", "+"), rise_s=RISE_S, sit_s=SIT_S, balance=1.0,
             lift_phase=LIFT_PHASE, lift_mm=1000 * LIFT_M, sway_deg=LIFT_SWAY_DEG, stride_mm=1000 * STRIDE_M,
             lift_period_s=LIFT_PERIOD_S, lift_ds=LIFT_DS, diff_mm=1000 * DIFF_M, watch_roll=WATCH_ROLL,
             lift_rate=RATE_PITCH_LIFT, leg_kx=LEG_KX, hike_deg=0.0, sway_period_s=PERIOD_S, step_period_s=PERIOD_S, rock_deg=0.0, rock_s=0.3, tip_s=120.0, tip_neck=0.0, tip_n=3.0, look=0.0,
             stomp_t="0.5", stomp_push="3+5.5+6", stomp_rock="6", stomp_lift="0", stomp_head="0", stomp_neck="0",
             stomp_phase=0.1, stomp_duty=0.4, stomp_side=0.5, stomp_cycles=4.0, stomp_ramp=2.0, imu_fast=0.0, simple=0.0,
             stomp_crouch=0.0, stomp_even=0.0, stomp_repeat=1.0, stomp_guard=STOMP_ROLL, stomp_turn=0.0, stomp_seq="", stomp_stride=0.0, stomp_tstride=0.0, stomp_sphase=0.0, stomp_bounce=0.0, stomp_bphase=0.0, stomp_rphase=0.0, stomp_sdip=0.0, stomp_ystep=0.0, turn_shift=0.0, turn_shphase=0.0, turn_crouch=TURN6_CROUCH, stomp_hold=0.0, session="", standing=0.0,
             k_neck=K_NECK, dz_neck=DZ_NECK, ankle_hz=SM_ANKLE[0], ankle_acc=SM_ANKLE[1], ankle_sub=1.0, ankle_end=1.0, walk_kp=KP_WALK, walk_kd=KD_WALK, walk_rf=RATE_FILTER, back_gain=BACK_GAIN, neck_hz=SM_NECK[0], neck_acc=SM_NECK[1], kp=32.0, kp_ankle=KP_ANKLE, kd_ankle=KD_ANKLE)
    for kv in filter(None, (text or "").split(",")):
        k, v = kv.split("=", 1)
        if k not in o:
            raise ValueError(f"unknown play option {k!r}; known: {', '.join(o)}")
        o[k] = v if k in ("parts", "stomp_seq", "session") or k in STOMP_LISTS else float(v)
    o["parts"] = [p for p in str(o["parts"]).split("+") if p]
    bad = [p for p in o["parts"] if p not in PARTS]
    if bad:
        raise ValueError(f"unknown play parts {bad}; known: {', '.join(PARTS)}")
    if o["stomp_even"] not in (0, 1, 2):
        raise ValueError("stomp_even 0, 1 or 2")
    o["stomps"] = stomp_list(o)
    for st in o["stomps"]:
        st.even = int(o["stomp_even"])
        st.hold = int(o["stomp_hold"])
    if o["stomp_hold"] not in (0, 1, 2, 3) or (o["stomp_hold"] and (o["stomp_stride"] or o["stomp_turn"] or o["stomp_seq"])):
        raise ValueError("stomp_hold 0, 1 (a try on one foot) 2 (measures how it stands) or 3 (tipped over the left foot), only on the spot")
    if o["hz"] not in (50.0, 100.0):
        raise ValueError("play hz must be 50 or 100")
    return o


def est_seconds(o):
    per = dict(wake=3.0, rise=o["rise_s"] + 2.0, sit=o["sit_s"] + 1.3, sway=CYCLES["sway"], lift=CYCLES["lift"],
               steps=CYCLES["steps"], headtest=75.0, rock=9.0, tip=75.0,
               stomp=1.0 + (3.6 if o["stomp_crouch"] else 0.0) + sum((abs(s.goal) / (3.0 if hasattr(s, "chain") else 8.0) if getattr(s, "goal", 0.0) else abs(s.spot) / (12.0 if hasattr(s, "chain") else 22.0 if hasattr(s, "crouch") else 12.0) * (s.seconds + 1.6) if getattr(s, "spot", 0.0) else s.seconds) + 2.0 for s in o["stomps"]))
    return sum(per[p] for p in o["parts"]) + o["sit_s"] + 3.0


ON_TICK = None     # Mac sim hook (play_sim.py): called after every write tick with the Play object


# Once the legs hold the sit crouch and the robot stands on the table: how far it may lean before the routine starts.
START_FWD, START_BACK, START_ROLL = 22.0, 15.0, 12.0      # deg


def zero_gyro(h, tries=5):
    """Gyro zero with the robot standing on the table; True when it was quiet. Robot 2026-12-25: the only zero was taken while
    the duck was turned in the hand, 39 deg/s wrong, so an upright, motionless duck read as 34 deg forward and was stopped."""
    for _ in range(tries):
        h.io.calibrate_imu(1.0)
        w = []
        for _ in range(25):
            w.append(np.degrees(h.io.read_imu()[1]))
            h.io.sleep(h.dt)
        if np.abs(np.mean(w, axis=0)).max() < 1.0 and np.std(w, axis=0).max() < 2.0:
            return True
    return False


def hand_start(h, ui, S, simple=False):
    """The user's start (2026-12-25), as in the other modes: held in the hand, Enter, servos on and a slow glide to the sit
    crouch; put down on its feet, Enter, go. No angle is asked for while it hangs in the hand. Ctrl+C before the first
    Enter returns False with the servos never on."""
    from harness import pitch_roll_deg
    try:
        ui.ask("Hold the duck in your hand, then Enter:" if simple else
               "Hold the duck in your hand, feet in the air. Enter = servos on, legs move slowly into the sit crouch:", "")
        h.read_joints()
        off = np.abs(np.degrees(h.q - S))[h.mask]
        travel = float(np.nanmax(off)) if np.isfinite(off).any() else 90.0
    except KeyboardInterrupt:
        return False
    h.torque_on()
    h.ramp_to(S, seconds=max(2.0, travel / 20.0))   # from wherever the limp joints are, minimum jerk; long way = longer
    h.q_cmd = S.copy()
    ask = "Put it down on its feet, hand near, then Enter:" if simple else \
          "Legs are holding. Put the duck down on both feet, hand near. Enter = it stands up and runs by itself:"
    while True:
        ui.ask(ask, "")
        ui.say("  hands still for a moment (sensor zero)")
        if not zero_gyro(h):
            ask = "It kept moving, so the tilt sensor could not be zeroed. Leave it standing still, then Enter:"
            continue
        h.settle(0.5)                               # gravity afresh: it was carried around while we waited
        p, r = pitch_roll_deg(h.g_b)
        if -START_BACK <= p <= START_FWD and abs(r) <= START_ROLL:
            return True
        ask = f"Not flat on its feet yet (leans {abs(p):.0f} deg {'forward' if p > 0 else 'back'}, {abs(r):.0f} deg sideways). Set it down flat, then Enter:"


def take_over(h, ui, G0, near=False):
    """The duck stands by itself, motors holding: the friend's get-up has just ended, or (near) it simply stands there, then no joint may be more than
    12 deg from our stance and the glide is at most about 15 deg/s (friend's stance_start, 26 Dec). No hand: check that it stands still and
    level, take the servos over where they are, one slow glide into our stance. False = not touched, the motors still hold."""
    from harness import pitch_roll_deg
    ui.say("  standing by itself; still for a moment (sensor zero)")
    if not zero_gyro(h):
        ui.say("NOT STARTED: it does not stand still.")
        return False
    h.settle(0.5)
    p, r = pitch_roll_deg(h.g_b)
    h.read_joints()
    off = np.abs(np.degrees(h.q - G0))[h.mask]
    travel = float(np.max(off))
    if not (-START_BACK <= p <= START_BACK and abs(r) <= START_ROLL and np.isfinite(travel) and travel <= (12.0 if near else 60.0)):
        ui.say(f"NOT STARTED: not the standing pose I expect (leans {p:+.0f} / {r:+.0f} deg, farthest joint {travel:.0f} deg away).")
        return False
    h.torque_on()
    h.ramp_to(G0, seconds=max(2.5, travel / (8.0 if near else 20.0)), tilt_check=True)
    h.q_cmd = G0.copy()
    h.settle(0.5)
    return True


def start_fast_imu(h, io, rmap, ui):
    """Hand the IMU to imu_fast.py's own process (core 3), this loop with the leg bus to core 2, the head-bus thread to
    core 1. Any failure leaves the old reader in place. Needs the real robot's io.imu (or a test double with one)."""
    import imu_fast
    if getattr(io, "imu", None) is None or h.full is None:
        ui.say("  fast IMU: not available here, using the normal reader")
        return
    old, im = io.imu, rmap["imu"]
    out = h.full.paths["full"].replace("_full.csv", "_imu.bin")
    notes = [f"this loop and the leg bus {imu_fast.pin(2)}"]
    if getattr(io, "_pool", None) is not None:
        notes.append("head bus " + io._pool.submit(imu_fast.pin, 1).result())
    try:
        new = imu_fast.FastImu(out, t0=h.full.t0, bus=im.get("i2c_bus", 4), addr=im.get("address", 0x68), fake=bool(getattr(io, "fake_imu_chip", False)), say=ui.say,
                               make_direct=lambda: type(old)(im.get("i2c_bus", 4), im.get("address", 0x68),
                                                             im.get("accel_lsb_per_g", 8192.0), im.get("gyro_lsb_per_dps", 65.5)))
    except Exception as e:  # noqa: BLE001  (nothing is powered yet)
        ui.say(f"  fast IMU did not start ({e!r}): using the normal reader")
        return
    new.bias = np.array(old.bias, float)
    io.imu = new
    ui.say("  fast IMU on: " + "; ".join(notes))
    ui.say("  keep it still 1 s (gyro zero)")
    new.calibrate(1.0)


def stop_fast_imu(h, io, ui):
    f = getattr(io, "imu", None)
    if f is None or not hasattr(f, "stop"):
        return
    try:
        rep = f.stop()
        ui.say(f"  fast IMU: {rep}")
        if f.direct is not None:                      # it had already fallen back in mid-run
            io.imu = f.direct
        elif f.make_direct is not None:
            io.imu = f.make_direct()              # whatever still reads (the closing log) gets the old reader and its settings
            io.imu.bias = f.bias.copy()
    except Exception as e:  # noqa: BLE001  never keep the servo clean-up from running
        ui.say(f"  fast IMU: closing failed ({e!r})")


class ViewerTap:
    """Tells the live viewer what this loop just sent and read (UDP to 127.0.0.1:47811, format of duck_tap.py), so the
    viewer need not touch the servo lines. Non-blocking; any error = dropped, and off after 5 errors. Nobody listening = nothing is
    computed or sent, one small knock every 2 s until somebody does."""
    ADDR = ("127.0.0.1", 47811)

    def __init__(self, jm):
        import socket
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.sock.connect(self.ADDR)            # a connected UDP socket is told when nobody listens
        self.rest = 0
        self.jm, self.errors, self.k = jm, 0, 0
        self.bus = {"st": [j for j, s in enumerate(jm.servo) if s == "st3215"], "scs": [j for j, s in enumerate(jm.servo) if s == "scs0009"]}

    def __call__(self, pl):
        self.k += 1
        if self.errors >= 5 or self.k % 2 or self.k < self.rest:              # 25 a second is plenty for a picture
            return
        try:
            st = (pl.h._fl_tick or {}).get("status") or {}
            goal = self.jm.rad_to_steps(pl.h.q_cmd)
            for bus, js in self.bus.items():
                pos = {j: st[j]["pos"] for j in js if j in st and st[j].get("pos") is not None}
                rows = [("goal", {j: goal[j] for j in js if j not in pos and pl.h.mask[j]}), ("pos", pos),
                        ("load", {j: st[j]["load"] for j in js if j in st and st[j].get("load") is not None})]
                for kind, v in rows:
                    v = {j: x for j, x in v.items() if np.isfinite(x)}
                    if v:
                        self.sock.send((f"{bus} {kind} " + " ".join(f"{self.jm.ids[j]}:{int(round(x))}" for j, x in v.items())).encode())
        except BlockingIOError:
            pass
        except ConnectionRefusedError:
            self.rest = self.k + 100
        except Exception:  # noqa: BLE001  a picture must never stop the robot's loop
            self.errors += 1


def no_questions(ui, h, session=False):
    """simple=1 (user, 25 Dec): only the hand start's own "..., then Enter:" is ever asked; nobody can drop the duck with an Enter.
    A stop sits down; every "release torque?" is answered with keep holding. The launcher then runs the friend's fold,
    which lies the duck on its head and only then switches the motors off."""
    ask = ui.ask

    def answer(msg, default=""):
        if msg.endswith("then Enter:"):
            if session and not getattr(ui, "yes", False):      # a lost connection is not an Enter
                import session as S
                return S.wait_enter(ui, "Hold it in the hand, then Enter:" if msg.startswith("Hold") else
                                    "Put it on its feet on the table, hand near, then Enter:" if msg.startswith("Put") else
                                    "It was moving. Put it straight on its feet, let go, then Enter:")
            return ask(msg, default)
        if "[Enter] sit down" in msg:
            return "s"
        if "Robot is DOWN" in msg:          # leaning > 25 deg: it fell. Never drive a pose against the floor or a hand: let go gently
            ui.say("it fell: no fold from here, the motors let go gently")
            try:
                h.torque_fade()
            except Exception as e:  # noqa: BLE001
                ui.say(f"the gentle release failed ({e}): motors off now")
                h.io.torque(False, h.mask)
        return "k"
    ui.ask = answer
    say = ui.say
    if session:
        import session as S
        ui.say = lambda msg="": say(S.own("  sitting; it folds by itself now") if "torque stays ON" in msg else msg)
    else:
        ui.say = lambda msg="": say("sitting; it folds by itself now" if "torque stays ON" in msg else msg)


def mode_play(io, jm, c, rmap, args, ui, h, on_tick=None):
    """harness.py play: held in the hand, Enter, put down, Enter, the whole routine, ends sitting."""
    from harness import MapError, _need, sit_pose
    _need(jm, h.mask)
    if h.imu_frame is None or not rmap["imu"].get("confirmed"):
        raise MapError("imu.up / imu.fwd must be set and confirmed in robot_map.json")
    try:
        o = parse_opts(getattr(args, "play_opts", ""))
    except ValueError as e:
        raise MapError(str(e)) from e
    plan = None
    if o["session"]:
        import session
        session.quiet_terminal(ui)
        plan = session.load(o["session"], o, parse_opts)
    else:
        ui.say(f"play: {', '.join(o['parts'])}; targets at {o['hz']:g} Hz; about {est_seconds(o):.0f} s powered. "
               "Ctrl+C stops at any moment (it then sits).")
    if "stomp" in o["parts"]:       # too fast a combination is refused here, on paper, not in mid-stomp
        G = LowGait(Gait(c, h.home, list(jm.names)), o["stomp_crouch"])
        for st in (o["stomps"] if plan is None else plan.stomps()):
            G = LowGait(Gait(c, h.home, list(jm.names)), getattr(st, "crouch", o["stomp_crouch"]), getattr(st, "even", 0))
            if getattr(st, "goal", 0.0):          # every cycle of a long turn is the same: a short one shows the same top speed
                import dataclasses
                st = dataclasses.replace(st, cycles=4)
            w = st.max_speed(G.home, G)
            if w * h.dt > 0.85 * gait_step_deg(h):
                raise MapError(f"stomp T{st.period:g} push{st.diff:g} lift{st.lift:g}: a joint would need {w:.0f} deg/s "
                               f"(limit {0.85 * gait_step_deg(h) / h.dt:.0f}): less lift or a longer cycle")
    if o["imu_fast"]:
        start_fast_imu(h, io, rmap, ui)
    h.startup()
    st_idx = [int(j) for j in np.flatnonzero(h.mask) if jm.servo[j] == "st3215"]
    p_before = charrun.p_registers(h, st_idx)
    if o["standing"]:                 # it stands under load on the friend's settings: writing another P would be a jump
        odd = {jm.names[j]: v for j, v in p_before.items() if v != int(o["kp"])}
        odd = {jm.names[j]: v for j, v in charrun.p_registers(h, st_idx).items() if v != int(o["kp"])} if odd else {}      # read twice: a lost reply is not a wrong P
        if odd:
            ui.say(f"NOT STARTED: motor P is not {o['kp']:g} after the get-up: {odd}. Not taken over.")
            return 7
    charrun.set_p(h, st_idx, int(o["kp"]))
    h.cpu_every_s = 5.0       # the CPU sample costs one ~6 ms late tick each time (1 per s in the old logs)
    try:
        S = sit_pose(list(jm.names), h.home)
        if o["simple"]:
            no_questions(ui, h, plan is not None)
        G0 = LowGait(Gait(c, h.home, list(jm.names)), getattr(o["stomps"][0], "crouch", o["stomp_crouch"])).home if o["simple"] else None
        if o["standing"]:
            if not take_over(h, ui, G0, o["standing"] == 2):
                return 7
        elif not hand_start(h, ui, S if G0 is None else G0, bool(o["simple"])):
            ui.say("NOT STARTED. The servos were never switched on. Nothing to release; launch again when ready.")
            return 3
        pl = Play(h, ui, hz=o["hz"], rise_s=o["rise_s"], sit_s=o["sit_s"], balance=bool(o["balance"]), 
                  on_tick=on_tick or ON_TICK or ViewerTap(jm))
        pl.lift_phase, pl.lift_m, pl.lift_sway, pl.stride_m = o['lift_phase'], o['lift_mm'] / 1000, o['sway_deg'], o['stride_mm'] / 1000
        pl.lift_period, pl.lift_ds, pl.diff_m, pl.watch_roll = o['lift_period_s'], o['lift_ds'], o['diff_mm'] / 1000, o['watch_roll']
        pl.lift_rate, pl.leg_kx = o['lift_rate'], o['leg_kx']
        pl.hike, pl.sway_period, pl.step_period, pl.rock_s = o['hike_deg'], o['sway_period_s'], o['step_period_s'], o['rock_s']
        pl.look, pl.stomps = o['look'], o['stomps']
        pl.stomp_crouch, pl.stomp_roll = o['stomp_crouch'], o['stomp_guard']
        pl.tip_s, pl.tip_neck, pl.tip_n = o['tip_s'], o['tip_neck'], o['tip_n']
        if o['rock_deg']:
            pl.rock_list = (o['rock_deg'],)
        pl.f_ank = Smooth((o['ankle_hz'], o['ankle_acc']), ANKLE_SLEW, o['ankle_sub'])
        pl.ankle_end = o['ankle_end']
        pl.walk_kp, pl.walk_kd, pl.walk_rf, pl.back_gain = o['walk_kp'], o['walk_kd'], o['walk_rf'], o['back_gain']
        pl.f_neck = Smooth((o['neck_hz'], o['neck_acc']), NECK_SLEW)
        pl.k_neck, pl.kp_ank, pl.kd_ank, pl.dz_neck = o['k_neck'], o['kp_ankle'], o['kd_ankle'], o['dz_neck']
        pl.q_base = S.copy()
        if G0 is not None:            # one posture: the hand start already put it into the gait's own stance, and it stays there to the end
            pl.G, pl.q_base = G0.copy(), G0.copy()
        pl.stay(0.5, "play sit start" if G0 is None else "play G settle")
        if G0 is not None:
            pl._arm()
        if plan is None:
            pl.routine(o["parts"])
        else:
            pl.session = True
            session.run(pl, h, plan)
        if plan is not None:               # it sits and holds; the launcher folds it now
            return 0
        h.sit(seconds=0.5, release=False if o["simple"] else None)        # already sitting: this is the hold (and, without simple, the torque question)
        if h.full is not None:
            ui.say(f"full log: {h.full.paths['full']}")
        return 0
    finally:
        stop_fast_imu(h, io, ui)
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

"""The STOMP: shift the weight sideways, lift the unloaded foot a few mm, put it down once. A chain of stomps is a waddle
on the spot. Pure motion (numpy only, runs on the robot); play.py's part `stomp` drives it, play_work/stomp_fast.py searches it.

One left-right cycle of T seconds, phase ph = t / T (everything is a sine or a sin^2 bump, times one amplitude envelope):
  hips   both hip rolls + rock * sin(2 pi ph)            (+ = body leans to its LEFT)
  push   left leg shorter / right leg longer by diff * sin(2 pi ph): the legs push the body from foot to foot. In the sim
         THIS is what rocks it off the floor; the hip rolls alone (up to 14 deg) never unload a foot (2026-12-24)
  lift   the RIGHT foot rises around ph = 0.25 + phase, the LEFT around 0.75 + phase: sin^2, `duty` of the cycle long
  head   head_roll + head * sin(2 pi ph)   (head > 0 in phase with the hips, < 0 out of phase, 0 off)
  neck   neck_pitch + neck * sin(4 pi ph)  (one small nod per stomp)
  bounce both legs shorter by bounce * (1 - cos) at TWICE the stomp rhythm: the body dips up to 2 * bounce mm below the
         stance and comes back up to it, never above. bphase 0 = highest at both ends of the sway; + = that many cycles later
  stride each foot slides forward (+) or back (-) by its own stride mm, fastest at mid of its light half (right: ph = 0.25 +
         sphase, left: 0.75 + sphase), and comes back under the body in its heavy half. Same signs = a step, opposite = a turn
  rphase the hip roll peaks this many cycles later (0 = at 0.25, when the push peaks)
  sdip   the stance leg gets up to sdip mm shorter (knee bends, foot stays under the hip) while the hips tilt the body onto it: sin^2 over the
         half cycle around the roll's peak. The tilt lifts the other hip; the dip keeps the body from rising with it (user's idea, 28 Dec 2026)
  ystep  both hips yaw the SAME way with the stride: the foot in the air is carried round forward (its sole is 35 to 53 mm beside the yaw axis: 0.6 to
         0.9 mm per deg) while the foot on the floor turns the body the other way, so the soles keep pointing the same way (user's idea, 29 Dec 2026)
  turn   each foot turns by `turn` deg (hip yaw, end to end) toward the robot's left in its light half and is turned back
         under load in its heavy half, which turns the body to its left (+) or right (-). Same timing as the slide
Envelope: 0 -> 1 over `ramp` cycles (raised cosine), `cycles` full ones, 1 -> 0 over `ramp`. At t = 0 every offset is exactly
zero, so the first target is the pose it stands in. The lift's envelope starts one cycle after the rock's and ends one before.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


def rc(u):
    u = min(1.0, max(0.0, u))
    return 0.5 - 0.5 * math.cos(math.pi * u)


@dataclass
class Stomp:
    period: float = 0.6      # s per left-right cycle (two stomps)
    rock: float = 6.0        # deg, both hip rolls
    lift: float = 0.0        # mm, extra knee lift; the push alone gets the feet off the floor
    phase: float = 0.0       # cycles the lift is later than the hip-roll peak
    duty: float = 0.4        # share of the cycle a foot is lifted
    diff: float = 0.0        # mm
    side: float = 0.0        # mm, constant part of diff (+ = left leg shorter), to centre a lopsided rock
    x: float = 0.0           # mm, feet this far forward of the standing place (+ = weight further back), with the envelope
    head: float = 0.0        # deg
    neck: float = 0.0        # deg
    bounce: float = 0.0      # mm, amplitude (the stroke is twice this)
    bphase: float = 0.0      # cycles
    stride_l: float = 0.0    # mm, left foot, end to end
    stride_r: float = 0.0
    turn: float = 0.0        # deg
    sphase: float = 0.0      # cycles
    shift: float = 0.0       # mm, BOTH feet forward and back together once per cycle: shift * cos(2 pi (ph - shphase)); against a front-back swing with the same rhythm
    shphase: float = 0.0     # cycles
    rphase: float = 0.0      # cycles
    sdip: float = 0.0        # mm
    ystep: float = 0.0       # deg, end to end
    cycles: int = 4
    ramp: float = 2.0        # cycles

    @property
    def total(self):
        """Cycles including both ramps."""
        return self.cycles + 2 * self.ramp

    @property
    def seconds(self):
        return self.total * self.period

    def env(self, c, late=0.0):
        """Amplitude at cycle c; late = cycles the ramp starts after (and ends before) the rock's."""
        return min(rc((c - late) / self.ramp), rc((self.total - late - c) / self.ramp))

    def offsets(self, t):
        """-> dict(roll deg, up_left m, up_right m, head deg, neck deg) at t seconds."""
        c = min(max(t / self.period, 0.0), self.total)
        e, el = self.env(c), self.env(c, 1.0)
        s = math.sin(2 * math.pi * c)

        def bump(centre):
            u = ((c - self.phase - centre + self.duty / 2) % 1.0) / self.duty
            return math.sin(math.pi * u) ** 2 if u < 1 else 0.0
        dip = e * self.bounce * (1 - math.cos(4 * math.pi * (c - 0.25 - self.bphase)))
        def half(centre):                          # 1 when the hips tilt most onto one leg, 0 half a cycle around the other
            return max(0.0, math.cos(2 * math.pi * (c - self.rphase - centre))) ** 2
        d = e * (self.diff * s + self.side)
        sl = 0.5e-3 * e * math.sin(2 * math.pi * (c - 0.25 - self.sphase))
        x = 1e-3 * (self.x * e - 0.075 * dip + self.shift * e * math.cos(2 * math.pi * (c - self.shphase)))
        y = 0.5 * self.turn * e * math.sin(2 * math.pi * (c - 0.25 - self.sphase))
        z = 0.5 * self.ystep * e * math.sin(2 * math.pi * (c - 0.25 - self.sphase)) if self.ystep else 0.0
        return dict(yaw_right=-y - z, yaw_left=y - z, x_right=x + self.stride_r * sl, x_left=x - self.stride_l * sl, roll=self.rock * e * (math.sin(2 * math.pi * (c - self.rphase)) if self.rphase else s), up_right=1e-3 * (self.lift * el * bump(0.25) - d + dip + self.sdip * el * half(0.75)),
                    up_left=1e-3 * (self.lift * el * bump(0.75) + d + dip + self.sdip * el * half(0.25)), head=self.head * e * s,
                    neck=self.neck * e * math.sin(4 * math.pi * c))

    def target(self, t, home, gait, i_neck=None, i_head_roll=None):
        """All joint targets (rad) at t: `home` + the offsets; gait = play.Gait (leg inverse kinematics about home)."""
        o = self.offsets(t)
        q = home.copy()
        for side, sgn in (("left", 1.0), ("right", -1.0)):
            dal, dab = gait.ik(o["x_" + side], o["up_" + side])
            hy, hr, hp, kn, ak = gait.ix[side]
            q[hy] += math.radians(o["yaw_" + side])       # + = toe to the robot's right
            q[hr] += math.radians(o["roll"])
            q[hp] += sgn * dal
            q[kn] -= sgn * (dab - dal)
            q[ak] -= sgn * dab
        if i_neck is not None:
            q[i_neck] += math.radians(o["neck"])
        if i_head_roll is not None:
            q[i_head_roll] += math.radians(o["head"])
        return q

    def max_speed(self, home, gait):
        """Fastest joint of the whole stomp, deg/s."""
        import numpy as np
        dt = 0.005
        Q = np.array([self.target(k * dt, home, gait, 5, 8) for k in range(int(self.seconds / dt) + 1)])
        return float(np.degrees(np.abs(np.diff(Q, axis=0)).max()) / dt)

"""Robot characterisation parts (harness.py char --char-parts ...). Since 2026-12-22 the robot has two states,
SIT and pose G (policy_constants_onerobot53_G.json): every standing part goes sit -> G (3 s minimum-jerk rise with a
pitch watch, logged) -> the part -> sit (3 s). Every motion is smooth (minimum jerk or raised-cosine envelopes; no steps).

Parts (the next robot visit; each prints its purpose, '?' at any prompt repeats it):
    still_table TABLE: 10 s still at HOME (G), e.g. realtime priority (setcap) before/after
    necktip     TABLE: rise into G, G still, tip forward by the neck alone (catch it); sit
    weighair    AIR: hip roll, hip pitch, knee (both legs) and neck, one at a time, G -> up -> down -> G through big
                travel (WEIGH_TRAVEL), minimum jerk, 7.5 deg/s mean: gravity = mean of the two passes
    weighlean   TABLE: rise into G, both ankles 0 -> -4.5 (forward) -> +4.5 -> 0 twice, minimum jerk, pitch watch; sit
    wsquat      TABLE: mirrored G (M0, pose_weigh.json), then at trunk leans -8/0/+8 deg: low <-> deep crouch x2; sit
    wlean       TABLE: M0, neck G-15 then G+15: both ankles 0 -> -4 -> +4 -> 0 twice at each; sit
    wsway       TABLE: M0, both hip rolls together +-3 then +-6 deg, 8 s sine, two cycles each; sit
A walk policy runs with 'harness.py walk' (sit -> G -> policy -> sit). Everything else from Dec 20-21 (air joint
scans, bench, squats, the 4/3/2 s rises ladder, friend's-pose glides, poseG/easyG/crouchG, tipjoints, sways, side
lean, knee/hip tips, prop) was removed 2026-12-22; it is in deploy_backup_20261222_1432.tar.gz and scratch copies.
"""
from __future__ import annotations

import json
import math

import numpy as np


# neck-only forward tip from G (neck offset at the tip, deg), sim 30edbce8 (clean mass rebuild, pose G, spawn pitch
# mc.NOBATT_G_BASE_PITCH; pose_study/tipr.py on md_rev_wt): -71. Ankle zero error +3 deg (left +, right -): no tip by
# -80; -3 deg: tips at -43. So about 9 deg of neck per deg of ankle zero. (Old model a03d7d23 said -51.)
PRED_NECK_TIP = -71.0
PRED_G_STILL_PITCH = -3.31    # IMU pitch in G, same sim
# necktip brings the neck back from the tip point to G in one minimum-jerk glide at this mean speed (peak 7.5 deg/s,
# the same as the way-out 2 deg / 0.5 s steps), so both directions cross the same angles: the mean of the two
# passes' load register is the head's gravity torque (2026-12-22 log analysis: duty, not current, carries it).
NECK_BACK_DPS = 4.0
RISE_WATCH_DEG = 6.0          # pitch change from the sit that glides back to the sit
# Why each part is run (user rule 2026-12-21: every test carries its purpose; '?' at any prompt prints it, the test
# goes on). Three lines: the question, what each outcome means, what we would change.
HEEL_PAUSE_DEG = 4.0   # C: back lean held for the paper check (G back tip +6.5 on 2026-12-21)
PAPER_ASK = ("Slide paper under each HEEL from behind and each TOE from the front. Depth = from the vertical END FACE "
             "of the lower sole pad (the bottom step, not the slanted foot body above it), seen from the side. Type mm "
             "as 'LH RH LT RT' (left heel, right heel, left toe, right toe; e.g. 0.5 0.5 5.8 5.8). Enter:")
PURPOSE = {
    "necktip": ("Q: is an ankle zero off by a few degrees, so that a walk trained in the sim would place the real feet "
                "wrong? The neck-only forward tip moves about 9 deg per deg of ankle zero error (sim 30edbce8). The slow "
                "way back also measures the head's weight moment (load register, both directions).",
                "Outcomes: tips near -71 deg (sim) -> the zeros are fine, the walk can go on; reaches the neck limit (-80) "
                "without tipping -> ankle zero off one way (toes down, about +1 deg or more); tips well before, near -45 "
                "-> off the other way (about -3 deg).",
                "Change: zeros fine -> nothing. Zero off -> fix the ankle zero in robot_map.json before any walk."),
    "weighair": ("Q: what mass hangs beyond each joint (foot, shin, thigh, whole leg, head)? CAD gives every distance; "
                 "the load register in both sweep directions gives mass x distance, so the masses follow (outward-in).",
                 "Outcomes: each joint's gravity curve (mean of the up and down pass) fits m*g*r*sin; a segment more than "
                 "15 % off the CAD-built model means its printed parts or servo are heavier/lighter than modelled.",
                 "Change: segment masses in cad/part_masses.json (get-up session); the duty-to-torque scale is checked "
                 "three ways (datasheet, servo fit, weighed 1120 g)."),
    "wsquat": ("Q: how is the weight split between upper body, thighs and shins? A slow crouch changes the thigh angle, so "
               "the knee lever of the upper body and of the thigh change at different rates; the trunk lean adds the "
               "upper-body centre (x, z) about the hip. Legs mirrored, so each L-R pair is determinate.",
               "Outcomes: hip, knee and ankle pairs fit one torque scale with residuals near the friction noise -> masses "
               "pinned to about +-20 g; the hip pair stays off -> hip joint zero or the hip model is wrong.",
               "Change: segment masses and trunk centre in cad/part_masses.json (get-up session); hip zero if flagged."),
    "wlean": ("Q: how high is the CoM, and what is the head's weight moment, without the duty-to-torque scale? The ankle "
              "pair's slope against pitch is M*g*h, its offset shift between neck -15 and +15 is the head moment.",
              "Outcomes: h near 95 mm (old logs) or 124 mm (sim); head moment near 19 g.m or 25 g.m.",
              "Change: head mass or lever, and the mass heights, in the CAD model."),
    "wsway": ("Q: CoM height a third way, and the left/right weight imbalance: the knees' load share against trunk roll "
              "(scale-free), at two sway sizes.",
              "Outcomes: height agrees with wlean -> settled; differs -> the share reading is internal stress, not load.",
              "Change: mass heights; the lateral CoM offset (y) in the model."),
    "heelback": ("Q: why does the robot tip BACK ~3 deg of ankle earlier than the sim (forward matches)? Three back "
                 "tips at neck 0: C at +4 deg pause for paper under heels/toes; A from mirrored M0; B with the tether held slack.",
                 "Outcomes: C paper goes in under a heel -> that heel is not carrying load; A M0 tips within ~1 deg of the "
                 "sim's M0 -> the gap is G's L/R foot mismatch; B tips >1 deg later -> the cable pushes/pulls the trunk.",
                 "Change: A -> mirror the trained pose; B -> route the tether; C -> heel/sole contact fix on the robot or model."),
    "heelpaper": ("Q: is the toe gap seen at +4 deg back (paper 5.8 mm under each toe) already there standing still in G?",
                  "Outcomes: same toe depth standing still -> it is the sole's own toe relief, not rocking; ~0 -> the foot "
                  "rocks back on its heel under the back lean.",
                  "Change: relief -> keep the CAD toe in the sim sole; rocking -> ankle/foot compliance into the model."),
    "weighlean": ("Q: how high is the whole-robot CoM above the ankle axis? Summed ankle torque vs body pitch has slope "
                  "M*g*h (M = weighed 1120 g) and offset M*g*x.",
                  "Outcomes: h within 5 % of the model (about 123 mm in G) -> CoM height right, the early tips come from "
                  "the sole; h about 20 % low (old logs) -> mass sits lower than modelled.",
                  "Change: masses (and so h) in the CAD model; the sole support is fitted only after h."),
}
AIR = ("weighair",)
TABLE = ("still_table", "necktip", "weighlean", "wsquat", "wlean", "wsway", "heelback", "heelpaper")
# powered seconds per part, measured on the fake robot (tips run to their caps there: worst case)
EST_S = dict(still_table=18, necktip=196, weighair=190, weighlean=50, wsquat=125, wlean=65, wsway=60, heelback=170, heelpaper=30)
# weighing sweeps (user 2026-12-22 "sure"; plan deploy/sweep_plan_20261222.md). Hip yaws are skipped: vertical axis,
# no gravity signal in the upright hang. Amplitude is clamped to the trained range minus 2 deg.
# v2 (user 2026-12-22 "lift the legs significantly high"): +-15 deg about the hang gave ~20 counts, under friction.
# Big travel from G instead, (down, up) deg in the LEFT-leg sign; right leg mirrored. Sim gravity torque over the
# travel (robot_walk_nobatt): hip pitch +-112 mN.m, knee +27..-38, neck -196..+117, hip roll -97..-125 (stops at
# -17 / +17: body plate). Ankles skipped: the foot's CoM is on the ankle axis (<= 3 mN.m = 1 count, unweighable).
WEIGH_TRAVEL = {"left_hip_roll": (12.5, 15.0), "left_hip_pitch": (75.0, 75.0), "left_knee": (75.0, 45.0),
                "neck_pitch": (90.0, 30.0)}
WEIGH_JOINTS = ("left_hip_roll", "left_hip_pitch", "left_knee", "neck_pitch",
                "right_hip_roll", "right_hip_pitch", "right_knee")
WEIGH_DPS, WEIGH_SETTLE_S, WEIGH_GUARD_DEG = 7.5, 1.0, 2.0
LEAN_AMP_DEG, LEAN_LEG_S, LEAN_REPS, LEAN_WATCH_EXTRA_DEG = 4.5, 3.0, 2, 3.0   # forward = left ankle -, right +
# One stand-up and one sit duration everywhere (user 2026-12-22, "just keep one"): 3 s minimum jerk sit -> G and
# G -> sit, the rise under the pitch watch. Every standing part logs its rise. Abort back to the sit: 1.5 s.
POSE_GLIDE_S = RISE_SIT_S = 3.0
# Weighing set (chief + user 2026-12-22 "I have no issues in full sweep"): one statics solve over mirrored L-R pairs.
WPOSE_FILE = "pose_weigh.json"      # made by deploy/make_weigh_poses.py on the sim model
W_DPS = 5.0                         # mean speed of the fastest joint in every weighing move (minimum jerk)
W_MIN_S = 2.0
W_REPS = 2
W_PITCH_LIM = 4.0                   # pitch watch: deg from the pitch each pose should have (ref + its lean)
WLEAN_DEG, WLEAN_NECK_DEG = 4.0, (-15.0, 15.0)
WSWAY_AMPS, WSWAY_T, WSWAY_CYC = (3.0, 6.0), 8.0, 2
ABORT_S = 1.5
POSE_G_FILE = "pose_G.json"


class Tipped(Exception):
    pass


def p_registers(h, idx):
    addr = int(h.jm.types["st3215"]["p_gain_register"])
    out = {}
    for j in idx:
        r = h.io.read_register(int(j), addr, 1)
        out[int(j)] = None if r is None else int(r[0])
    return out


def set_p(h, idx, kp):
    """Write P (RAM) on these ST3215 joints and read it back; MapError (refuse) if any differs."""
    from harness import MapError
    addr = int(h.jm.types["st3215"]["p_gain_register"])
    for j in idx:
        h.io.write_register(int(j), addr, [int(kp)])
    got = p_registers(h, idx)
    bad = {h.jm.names[j]: v for j, v in got.items() if v != int(kp)}
    if bad:
        raise MapError(f"P gain must be {kp} for this test but reads back {bad}: refusing")
    if h.full is not None:
        h.full.event("gain", f"P={kp} on {[h.jm.names[j] for j in idx]} (read back)")


class Char:
    def __init__(self, h, ui, rate_abort=0.6, rate_ticks=3):
        self.h, self.ui = h, ui
        self.names = list(h.jm.names)
        self.rate_abort, self.rate_ticks = rate_abort, rate_ticks
        self._t_next = None
        self.watch = None  # (axis, ref_deg, max_change_deg) while standing tests run

    def j(self, name):
        return self.names.index(name)

    def _wait(self):
        h = self.h
        if self._t_next is None:
            self._t_next = h.io.now()
        self._t_next += h.dt
        slack = self._t_next - h.io.now()
        if slack > 0:
            h.io.sleep(slack)
        else:
            self._t_next = h.io.now()

    def _sense(self, tilt):
        h = self.h
        h.read_joints()
        h.read_imu()
        h.check_faults(tilt_check=tilt)
        if self.watch is not None:
            axis, ref, lim = self.watch
            w = float(h.gyro_b[0 if axis == "roll" else 1])
            self._fast = self._fast + 1 if abs(w) > self.rate_abort else 0
            from harness import pitch_roll_deg
            p, r = pitch_roll_deg(h.g_b)
            if self._fast >= self.rate_ticks or abs((r if axis == "roll" else p) - ref) > lim:
                raise Tipped(f"{axis} runaway")

    def tick(self, q, tilt=False):
        q = np.asarray(q, float)
        self.h.send(q)
        self.h.q_cmd = q.copy()
        self._wait()
        self._sense(tilt)

    def hold(self, secs, label, tilt=False):
        self.h.label = label
        for _ in range(max(1, int(round(secs / self.h.dt)))):
            self.tick(self.h.q_cmd, tilt)

    def glide(self, q_goal, secs, label, tilt=False):
        h = self.h
        h.label = label
        q0, q_goal = h.q_cmd.copy(), np.asarray(q_goal, float)
        n = max(1, int(round(secs / h.dt)))
        for k in range(1, n + 1):
            self.tick(q0 + (q_goal - q0) * k / n, tilt)

    def glide_mj(self, q_goal, secs, label, tilt=False):
        """Minimum-jerk glide (zero speed and acceleration at both ends): s = 10u^3 - 15u^4 + 6u^5."""
        h = self.h
        h.label = label
        q0, q_goal = h.q_cmd.copy(), np.asarray(q_goal, float)
        n = max(1, int(round(secs / h.dt)))
        for k in range(1, n + 1):
            u = k / n
            self.tick(q0 + (q_goal - q0) * (u ** 3 * (10 - 15 * u + 6 * u * u)), tilt)

    def pose(self, which="G"):
        """Pose G from deploy/pose_G.json in this harness's joint order (rad)."""
        import os
        assert which == "G", which
        f = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), POSE_G_FILE)))
        q = dict(zip(f["joint_names"], f["q_rad"]))
        return np.array([q[n] for n in self.names], float)

    def still_report(self, label, secs=10.0):
        from harness import pitch_roll_deg
        P = []
        self.h.label = label
        for _ in range(int(round(secs / self.h.dt))):
            self.tick(self.h.q_cmd, tilt=True)
            P.append(pitch_roll_deg(self.h.g_b))
        P = np.array(P)
        p, r = P[len(P) // 2:].mean(0)
        self.ui.say(f"RESULT {label}: IMU pitch {p:+.2f} roll {r:+.2f} deg")
        if self.h.full is not None:
            self.h.full.event("result", f"{label}: pitch {p:+.2f} roll {r:+.2f}")
        return p, r

    def _ref(self, axis):
        from harness import pitch_roll_deg
        self.h.read_imu(reset=True)
        P = []
        self.h.label = f"reference {axis}"
        for _ in range(int(round(1.0 / self.h.dt))):
            self.tick(self.h.q_cmd, tilt=True)
            p, r = pitch_roll_deg(self.h.g_b)
            P.append(r if axis == "roll" else p)
        self._fast = 0
        return float(np.mean(P[len(P) // 2:]))

    def _lean(self, base, joint, sgn, step, cap, label, rsgn=-1.0, axis="pitch", coarse=None, back_dps=None):
        """Lean from base by one joint group (left +a*sgn, right mirrored): 1 deg steps to 3, then `step`;
        each a 0.5 s glide and a 2 s hold. Stops at the cap, a joint range end, or a runaway (pitch rate, or
        IMU pitch more than |lean| + 10 deg from the start: the lean itself tilts the trunk by about |lean|).
        back_dps: return to base as one minimum-jerk glide at this mean speed (deg/s) instead of 1.5 s, so the way
        back passes the same angles as the way out (up/down pair for the load-register gravity measurement).
        Returns (held, tip) in deg of LEFT-joint lean."""
        h = self.h
        single = joint in self.names
        iL, iR = (self.j(joint), None) if single else (self.j(f"left_{joint}"), self.j(f"right_{joint}"))

        def room_of(i, s):
            return math.degrees(h.hi[i] - base[i]) if s > 0 else math.degrees(base[i] - h.lo[i])
        room = min(cap, room_of(iL, sgn)) if single else min(cap, room_of(iL, sgn), room_of(iR, rsgn * sgn))
        ref = self._ref(axis)
        a, held, tip = 0.0, 0.0, None
        try:
            while a < room - 1e-9:
                if coarse is not None and a < coarse[1] - 1e-9:
                    inc = coarse[0]
                else:
                    inc = 1.0 if a < 3.0 - 1e-9 else step
                a = min(room, a + inc)
                self.watch = (axis, ref, a + 10.0)
                q = base.copy()
                q[iL] += sgn * math.radians(a)
                if not single:
                    q[iR] += rsgn * sgn * math.radians(a)
                lab = f"{label} {sgn * a:+.1f}"
                self.glide(q, 0.5, lab, tilt=False)
                self.hold(2.0, lab, tilt=False)
                held = sgn * a
        except Tipped:
            tip = sgn * a
        finally:
            self.watch = None
            if back_dps:
                self.ui.say(f"  heads-up: {joint} back slowly ({max(1.5, abs(a) / back_dps):.0f} s)")
                self.glide_mj(base, max(1.5, abs(a) / back_dps), f"{label} back", tilt=False)
            else:
                self.glide(base, 1.5, f"{label} back", tilt=False)
        return held, tip

    def _sit_q(self):
        from harness import sit_pose
        return sit_pose(self.names, self.pose("G"))

    def _sit_then_G(self, tag, ask):
        """Sit (if not sitting), then the minimum-jerk rise into G with the pitch watch. False if it rocked."""
        G, S = self.pose("G"), self._sit_q()
        if float(np.max(np.abs(self.h.q_cmd - S))) > math.radians(1.0):
            self.ui.say(f"  heads-up: sitting ({RISE_SIT_S:g} s)")
            self.glide_mj(S, RISE_SIT_S, f"{tag} sit", tilt=True)
            self.hold(2.0, f"{tag} sit settle", tilt=True)
        if ask:
            self.ui.ask(f"  NEXT: stand up from the sit into pose G ({POSE_GLIDE_S:g} s). Hands off, hand near. Enter:", "")
        self.ui.say(f"  heads-up: standing up ({POSE_GLIDE_S:g} s)")
        self.watch = ("pitch", self._ref("pitch"), RISE_WATCH_DEG)
        try:
            self.glide_mj(G, POSE_GLIDE_S, f"{tag} rise sit -> G", tilt=True)
        except Tipped as e:
            self.watch = None
            self.ui.say(f"  rise: {e} -> back to the sit (catch it)")
            self.glide_mj(S, ABORT_S, f"{tag} rise abort back", tilt=False)
            return False
        self.watch = None
        self.hold(2.0, f"{tag} G settle", tilt=True)
        return True

    def _to_sit(self, tag):
        self.ui.say(f"  heads-up: sitting ({RISE_SIT_S:g} s)")
        self.glide_mj(self._sit_q(), RISE_SIT_S, f"{tag} sit at end", tilt=True)
        self.hold(2.0, f"{tag} sit at end settle", tilt=True)

    def still_table(self):
        self.hold(10.0, "still_table", tilt=True)

    def necktip(self, ask=True):
        """Rise into G, G still, tip forward by the neck alone (the user catches it); sit. Result against PRED_NECK_TIP."""
        G = self.pose("G")
        tag = "necktip"
        results = []

        def put(test, measured, pred, unit="deg"):
            ln = (f"TABLE {tag} {test}: measured {('%+.2f' % measured) if measured is not None else 'none'} {unit}  "
                  f"predicted {pred:+.2f}")
            results.append(dict(test=test, measured=measured, predicted=pred, unit=unit))
            self.ui.say("  " + ln)
            if self.h.full is not None:
                self.h.full.event("result", ln)
                self.h.full.event("result_json", json.dumps(results[-1]))

        if not self._sit_then_G(tag, ask):
            return dict(aborted="rise")
        pg, rg = self.still_report(f"{tag} G still", 5.0)
        put("G still pitch", pg, PRED_G_STILL_PITCH)
        if ask:
            self.ui.ask("  CAMERA to the SIDE (square to the robot's left side), RECORDING. Next: TIP by the NECK only, "
                        "FORWARD: soles flat, hands off, hand ready in front. Enter:", "")
        self.ui.say("  heads-up: neck lean forward, slow steps")
        held, tip = self._lean(G, "neck_pitch", -1.0, 1.0, 80.0, f"{tag} tip neck forward", coarse=(2.0, 30.0),
                               back_dps=NECK_BACK_DPS)
        put("tip neck forward (sim 30edbce8)", tip, PRED_NECK_TIP)
        self.glide(G, 2.0, f"{tag} tip neck done", tilt=False)
        self.ui.say(f"RESULT {tag}: " + json.dumps(results))
        self._to_sit(tag)
        return results

    def weighair(self, ask=True):
        """AIR: each WEIGH_JOINTS joint alone, from G: up -> down -> G by minimum jerk at WEIGH_DPS mean speed, then a
        settle. Travel from WEIGH_TRAVEL (right leg mirrored), clamped to the range minus WEIGH_GUARD_DEG."""
        G = self.pose("G")
        h = self.h
        self.glide_mj(G, POSE_GLIDE_S, "weighair to G", tilt=False)
        for n in WEIGH_JOINTS:
            if n not in self.names:
                continue
            j = self.j(n)
            dn0, up0 = WEIGH_TRAVEL[n.replace("right_", "left_")]
            if n.startswith("right_"):
                dn0, up0 = up0, dn0
            up = min(up0, math.degrees(h.hi[j] - G[j]) - WEIGH_GUARD_DEG)
            dn = min(dn0, math.degrees(G[j] - h.lo[j]) - WEIGH_GUARD_DEG)
            qp, qm = G.copy(), G.copy()
            qp[j] += math.radians(up)
            qm[j] -= math.radians(dn)
            self.ui.say(f"  heads-up: {n} +{up:.0f} / -{dn:.0f} deg, slow ({(2 * up + 2 * dn) / WEIGH_DPS:.0f} s)")
            self.glide_mj(qp, up / WEIGH_DPS, f"weighair {n} up", tilt=False)
            self.glide_mj(qm, (up + dn) / WEIGH_DPS, f"weighair {n} down", tilt=False)
            self.glide_mj(G, dn / WEIGH_DPS, f"weighair {n} up back", tilt=False)
            self.hold(WEIGH_SETTLE_S, f"weighair {n} settle", tilt=False)
        self.ui.say("RESULT weighair: done (analysed on the Mac)")
        return dict(joints=[n for n in WEIGH_JOINTS if n in self.names])

    def weighlean(self, ask=True):
        """TABLE: rise into G, still, both ankles 0 -> -A (forward) -> +A -> 0, LEAN_REPS times, minimum jerk, under a
        pitch watch of A + LEAN_WATCH_EXTRA_DEG; a runaway glides back to G and ends the part; then sit."""
        G = self.pose("G")
        tag = "weighlean"
        if not self._sit_then_G(tag, ask):
            return dict(aborted="rise")
        pg, _ = self.still_report(f"{tag} G still", 3.0)
        iL, iR = self.j("left_ankle"), self.j("right_ankle")

        def lean(a):
            q = G.copy()
            q[iL] += math.radians(a)
            q[iR] -= math.radians(a)
            return q
        if ask:
            self.ui.ask(f"  NEXT: ankle lean forward {LEAN_AMP_DEG:g} and back {LEAN_AMP_DEG:g} deg, slow, "
                        f"{LEAN_REPS} times ({LEAN_REPS * 4 * LEAN_LEG_S:g} s). Soles flat, hands off, hand near. Enter:", "")
        self.ui.say(f"  heads-up: ankle lean, slow ({LEAN_REPS * 4 * LEAN_LEG_S:g} s)")
        self.watch = ("pitch", self._ref("pitch"), LEAN_AMP_DEG + LEAN_WATCH_EXTRA_DEG)
        out = dict(G_still_pitch=pg, reps=0)
        try:
            for r in range(LEAN_REPS):
                self.glide_mj(lean(-LEAN_AMP_DEG), LEAN_LEG_S, f"{tag} lean fwd {r + 1}", tilt=True)
                self.glide_mj(lean(+LEAN_AMP_DEG), 2 * LEAN_LEG_S, f"{tag} lean back {r + 1}", tilt=True)
                self.glide_mj(G, LEAN_LEG_S, f"{tag} lean to G {r + 1}", tilt=True)
                out["reps"] = r + 1
        except Tipped as e:
            self.watch = None
            self.ui.say(f"  lean: {e} -> back to G (catch it)")
            self.glide_mj(G, ABORT_S, f"{tag} lean abort back", tilt=False)
            out["aborted"] = str(e)
        self.watch = None
        self.hold(2.0, f"{tag} G settle", tilt=True)
        self.ui.say(f"RESULT {tag}: {out}")
        self._to_sit(tag)
        return out




    # ---- weighing set: wsquat, wlean, wsway (one statics solve) ----
    def wpose(self, name):
        import os
        f = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), WPOSE_FILE)))
        q = dict(zip(f["joint_names"], f["poses"][name]["q_rad"]))
        return np.array([q[n] for n in self.names], float), float(f["poses"][name]["trunk_pitch_change_deg"])

    def _wsecs(self, q):
        return max(W_MIN_S, math.degrees(float(np.max(np.abs(np.asarray(q) - self.h.q_cmd)))) / W_DPS)

    def _wmove(self, q, label, axis="pitch", ref=0.0, lim=W_PITCH_LIM, secs=None):
        """One slow minimum-jerk move under the watch (axis, ref, lim)."""
        self.watch = (axis, ref, lim)
        try:
            self.glide_mj(q, self._wsecs(q) if secs is None else secs, label, tilt=True)
        finally:
            self.watch = None

    def _wpart(self, tag, ask, body):
        """Sit -> G (3 s) -> mirrored M0 -> body(M0, pitch ref at G) -> G -> sit. A runaway glides back to M0, ends."""
        if not self._sit_then_G(tag, ask):
            return dict(aborted="rise")
        G = self.pose("G")
        M0, _ = self.wpose("M0")
        ref = self._ref("pitch")
        self.ui.say(f"  heads-up: legs to the mirrored G ({self._wsecs(M0):.0f} s)")
        out = dict(ref_pitch=ref)
        try:
            self._wmove(M0, f"{tag} G -> M0", ref=ref)
            self.hold(1.0, f"{tag} M0 settle", tilt=True)
            out.update(body(M0, ref))
        except Tipped as e:
            self.ui.say(f"  {tag}: {e} -> back to M0 (catch it)")
            self.glide_mj(M0, ABORT_S, f"{tag} abort back", tilt=False)
            out["aborted"] = str(e)
        self.hold(1.0, f"{tag} M0 end", tilt=True)
        self.glide_mj(G, self._wsecs(G), f"{tag} M0 -> G", tilt=True)
        self.hold(1.0, f"{tag} G settle end", tilt=True)
        self.ui.say(f"RESULT {tag}: {out}")
        self._to_sit(tag)
        return out

    def wsquat(self, ask=True):
        """At trunk leans -8/0/+8 (feet flat, CoM held over the same sole point on the model): low <-> deep crouch,
        W_REPS times, then back to M0. Pitch watch on ref + the lean."""
        def body(M0, ref):
            done = []
            for lean in (-8, 0, 8):
                lo, lp = self.wpose(f"lean{lean:+d} low")
                dp, _ = self.wpose(f"lean{lean:+d} deep")
                self.ui.say(f"  heads-up: trunk lean {lean:+d} deg, then slow crouch x{W_REPS}")
                # the lean itself changes the trunk pitch by about lp: watch it with room for that, then re-measure
                # the reference in the leaned pose so the crouches are watched tightly against what it really is
                self._wmove(lo, f"wsquat lean{lean:+d} to", ref=ref, lim=W_PITCH_LIM + abs(lp))
                self.hold(1.0, f"wsquat lean{lean:+d} settle", tilt=True)
                ref_l = self._ref("pitch")
                if abs(ref_l - (ref + lp)) > 3.0:
                    self.ui.say(f"  note: lean{lean:+d} pitch {ref_l - ref:+.1f} deg vs model {lp:+.1f}")
                for r in range(W_REPS):
                    self._wmove(dp, f"wsquat lean{lean:+d} down {r + 1}", ref=ref_l)
                    self._wmove(lo, f"wsquat lean{lean:+d} up {r + 1}", ref=ref_l)
                self._wmove(M0, f"wsquat lean{lean:+d} back", ref=ref, lim=W_PITCH_LIM + abs(lp))
                self.hold(1.0, f"wsquat lean{lean:+d} M0", tilt=True)
                done.append(lean)
            return dict(leans=done)
        return self._wpart("wsquat", ask, body)

    def wlean(self, ask=True):
        """Neck to G-15 then G+15 (slow); at each, both ankles 0 -> -A (forward) -> +A -> 0, W_REPS times."""
        def body(M0, ref):
            iN, iL, iR = self.j("neck_pitch"), self.j("left_ankle"), self.j("right_ankle")
            done = []
            for nk in WLEAN_NECK_DEG:
                base = M0.copy(); base[iN] += math.radians(nk)
                self.ui.say(f"  heads-up: neck {nk:+.0f}, then ankle lean +-{WLEAN_DEG:g} x{W_REPS}")
                self._wmove(base, f"wlean neck{nk:+.0f} to", ref=ref)
                self.hold(1.0, f"wlean neck{nk:+.0f} settle", tilt=True)
                for r in range(W_REPS):
                    for a, lab in ((-WLEAN_DEG, "fwd"), (WLEAN_DEG, "back"), (0.0, "to M")):
                        q = base.copy(); q[iL] += math.radians(a); q[iR] -= math.radians(a)
                        self._wmove(q, f"wlean neck{nk:+.0f} {lab} {r + 1}", ref=ref, lim=WLEAN_DEG + 3.0)
                done.append(nk)
            self._wmove(M0, "wlean neck back", ref=ref)
            return dict(necks=done)
        return self._wpart("wlean", ask, body)

    def wsway(self, ask=True):
        """Both hip rolls together (trunk sways sideways over flat feet): A*sin(2 pi t/T), W_REPS... WSWAY_CYC
        cycles per amplitude; roll watch amplitude + 4 deg. Smooth: the sine starts and ends through a 1-cycle
        raised-cosine envelope on the first and last half cycle."""
        def body(M0, ref_p):
            iL, iR = self.j("left_hip_roll"), self.j("right_hip_roll")
            ref_r = self._ref("roll")
            done = []
            for A in WSWAY_AMPS:
                self.ui.say(f"  heads-up: side sway +-{A:g} deg, {WSWAY_CYC} slow cycles ({WSWAY_CYC * WSWAY_T:g} s)")
                n = int(round(WSWAY_CYC * WSWAY_T / self.h.dt))
                self.watch = ("roll", ref_r, A + 4.0)
                self.h.label = f"wsway amp{A:g}"
                try:
                    for k in range(1, n + 1):
                        t = k * self.h.dt
                        env = min(1.0, t / (WSWAY_T / 2), (n * self.h.dt - t) / (WSWAY_T / 2))
                        env = 0.5 - 0.5 * math.cos(math.pi * max(0.0, env))
                        q = M0.copy(); a = math.radians(A) * env * math.sin(2 * math.pi * t / WSWAY_T)
                        q[iL] += a; q[iR] += a
                        self.tick(q, tilt=True)
                finally:
                    self.watch = None
                self.hold(1.0, f"wsway amp{A:g} rest", tilt=True)
                done.append(A)
            return dict(amps=done)
        return self._wpart("wsway", ask, body)


    # ---- heel check (chief 2026-12-22): three back tips at neck 0, order C, A, B ----
    def heelback(self, ask=True):
        """C: G, ankles back to HEEL_PAUSE_DEG in 1 deg steps (watch), hold while the user measures paper under each
        heel/toe (answer logged as an event), back to G. A: G -> mirrored M0, back tip from M0 (0.5 deg steps after 3),
        back to G. B: user holds the tether slack and clear; back tip from G. Then sit."""
        tag = "heel"
        if not self._sit_then_G(tag, ask):
            return dict(aborted="rise")
        G = self.pose("G")
        out = {}
        iL, iR = self.j("left_ankle"), self.j("right_ankle")
        # C
        ref = self._ref("pitch")
        try:
            for a in range(1, int(HEEL_PAUSE_DEG) + 1):
                q = G.copy(); q[iL] += math.radians(a); q[iR] -= math.radians(a)
                self.watch = ("pitch", ref, a + 10.0)
                self.glide(q, 0.5, f"{tag} C +{a:.1f}", tilt=False)
                self.hold(2.0, f"{tag} C +{a:.1f}", tilt=False)
            self.watch = None
            self.h.label = f"{tag} C pause"
            ans = self.ui.ask(f"  C: leaning back {HEEL_PAUSE_DEG:g} deg. " + PAPER_ASK, "")
            if self.h.full is not None:
                self.h.full.event("heel_paper_mm", f"lean +{HEEL_PAUSE_DEG:g}: LH RH LT RT = {ans}")
            out["C_paper_mm"] = ans
            self.hold(1.0, f"{tag} C after", tilt=False)
        except Tipped as e:
            out["C_tipped"] = str(e)
        finally:
            self.watch = None
            self.glide(G, 1.5, f"{tag} C back", tilt=False)
        self.hold(1.0, f"{tag} G settle C", tilt=True)
        # A
        M0, _ = self.wpose("M0")
        self.ui.say(f"  heads-up: legs to the mirrored G ({self._wsecs(M0):.0f} s), then the back tip from it")
        try:
            self._wmove(M0, f"{tag} G -> M0", ref=self._ref("pitch"))
            self.hold(1.0, f"{tag} M0 settle", tilt=True)
            held, tip = self._lean(M0, "ankle", +1.0, 0.5, 20.0, f"{tag} A M0 back")
            out["A_M0"] = dict(held=held, tip=tip)
            self.hold(1.0, f"{tag} M0 end", tilt=True)
        except Tipped as e:
            out["A_aborted"] = str(e)
            self.glide_mj(M0, ABORT_S, f"{tag} A abort back", tilt=False)
        self.glide_mj(G, self._wsecs(G), f"{tag} M0 -> G", tilt=True)
        self.hold(1.0, f"{tag} G settle A", tilt=True)
        # B
        self.ui.ask("  B: hold the tether SLACK and clear of the table behind the robot (no pull), hand near. Enter:", "")
        held, tip = self._lean(G, "ankle", +1.0, 0.5, 20.0, f"{tag} B slack back")
        out["B_G_slack"] = dict(held=held, tip=tip)
        self.hold(1.0, f"{tag} G settle B", tilt=True)
        self.ui.say(f"RESULT {tag}: {out}")
        if self.h.full is not None:
            self.h.full.event("result", f"{tag}: {out}")
        self._to_sit(tag)
        return out


    def heelpaper(self, ask=True):
        """Still G: the user measures paper under each heel/toe (PAPER_ASK), logged as an event; then sit."""
        tag = "paper"
        if not self._sit_then_G(tag, ask):
            return dict(aborted="rise")
        self.hold(2.0, f"{tag} G still", tilt=True)
        self.h.label = f"{tag} G pause"
        ans = self.ui.ask("  Standing still in G. " + PAPER_ASK, "")
        if self.h.full is not None:
            self.h.full.event("heel_paper_mm", f"still G: LH RH LT RT = {ans}")
        self.hold(1.0, f"{tag} G after", tilt=True)
        self.ui.say(f"RESULT {tag}: still G LH RH LT RT = {ans}")
        self._to_sit(tag)
        return dict(paper=ans)


def mode_char(io, jm, c, rmap, args, ui, h):
    from harness import _need, MapError
    _need(jm, h.mask)
    if h.imu_frame is None or not rmap["imu"].get("confirmed"):
        raise MapError("imu.up / imu.fwd must be set and confirmed in robot_map.json")
    parts = [p for p in args.char_parts.split(",") if p]
    bad = [p for p in parts if p not in AIR + TABLE]
    if bad:
        raise MapError(f"unknown --char-parts {bad}; known: {', '.join(AIR + TABLE)}")
    est = sum(EST_S[p] for p in parts)
    ui.say(f"characterisation: {', '.join(parts)}; about {est / 60:.0f} min powered. Ctrl+C stops at any moment.")
    h.startup()
    st_idx = [int(j) for j in np.flatnonzero(h.mask) if jm.servo[j] == "st3215"]
    p_before = p_registers(h, st_idx)
    set_p(h, st_idx, args.char_kp)  # refuses before any torque if the gain cannot be set
    ui.say(f"ST3215 P gain set to {args.char_kp} on all {len(st_idx)} (was {sorted(set(p_before.values()), key=str)}); "
           "restored at the end")
    try:
        return _run(io, jm, rmap, args, ui, h, parts)
    finally:
        try:
            for j, v in p_before.items():
                if v is not None:
                    io.write_register(j, int(jm.types["st3215"]["p_gain_register"]), [v])
        except Exception:  # noqa: BLE001
            pass



class PurposeUI:
    """Wraps the console: '?' at any prompt prints the running part's purpose and asks again (the test goes on)."""

    def __init__(self, ui, h):
        self.ui, self.h, self.part = ui, h, None
        self.yes = getattr(ui, "yes", False)

    def say(self, msg=""):
        self.ui.say(msg)

    def purpose(self):
        for ln in PURPOSE.get(self.part, ("(no purpose written for this part)",)):
            self.ui.say("   " + ln)

    def ask(self, msg, default=""):
        while True:
            a = self.ui.ask(msg, default)
            if a != "?":
                return a
            self.purpose()
            if self.h.full is not None:
                self.h.full.event("purpose_asked", self.part or "")

    def __getattr__(self, k):
        return getattr(self.ui, k)



def _run(io, jm, rmap, args, ui, h, parts):
    """Parts run in the order given; the user is prompted at every air <-> table change."""
    ui = PurposeUI(ui, h)
    ch = Char(h, ui)
    h.q_cmd = h.home.copy()
    ask = not args.yes
    loc = None
    for p in parts:
        want = "air" if p in AIR else "table"
        if want != loc:
            if want == "air":
                ui.ask("AIR part: hold the robot by the trunk (or on a stand), FEET FREE, nothing near the legs. Enter:")
                if loc is None:
                    h.torque_on()
                    h.ramp_to(h.home, seconds=POSE_GLIDE_S)
                    h.q_cmd = h.home.copy()
            else:
                if loc is None:
                    ui.ask("Hold the robot upright (feet just touching or in the air). Enter: torque on, 3 s ramp to HOME.")
                    h.torque_on()
                    h.ramp_to(h.home, seconds=POSE_GLIDE_S)
                    h.q_cmd = h.home.copy()
                ui.ask("TABLE part: put it down, BOTH SOLES FLAT (if they cannot be flat: Ctrl+C and say which edge is "
                       "up), hands off, hand near. Enter:")
            ch._t_next = None
            loc = want
        ui.say(f" {p}")
        ui.part = p
        if p in PURPOSE:
            ui.purpose()
            ui.say("   ('?' at any prompt repeats this; the test goes on)")
        if p == "still_table":
            ch.still_table()
        else:
            getattr(ch, p)(ask=ask)
    h.stop_sequence("characterisation done")
    if h.full is not None:
        ui.say(f"full log: {h.full.paths['full']}")
    return 0

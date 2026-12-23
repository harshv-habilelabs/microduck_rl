"""`harness.py calibrate`: the robot's joint zeros and IMU level, measured on the robot.

Nothing is taken from the CAD joint limits, nor from a pose held by hand and assumed to be a reference
pose. Runs on the robot (numpy + harness only). Three hands-on steps + one photo reading, ~10 min:

  A. HELD IN THE AIR (hold it or hang it, legs free), ~5 min. Powered stops of knee, ankle, hip roll
     and hip yaw, both sides, with the friend's stop finder (copied below). The other leg swings
     forward out of the way for roll and yaw. Mirror symmetry of the printed parts gives, per pair,
     e_left + e_right (our mirrored frame).
  B. HAND REFERENCES, ~2 min, one leg at a time with that leg's knee, ankle and hip yaw limp:
     knee straight (a ruler along thigh and shin): true +31 left / -31 right;
     sole square to the shin (a card corner): true ankle 0 (CAD: -0.03 deg);
     foot pointing straight ahead (parallel to the trunk side): true hip yaw 0.
     Each fixes its pair's e_left - e_right part, which the mirror stops cannot see.
  C. HELD STAND, ~2 min: HOME, both soles flat on the table, the user holds the trunk; hip pitch and
     hip roll go LIMP so each leg settles flat whatever its zero error; 5 s; again turned 180 deg.
     Mass does not enter: with flat soles the trunk orientation is kinematics. CAD chain (exact in pitch):
         left  sole pitch = trunk pitch + (hip - knee + ankle - HOME sum) = 0   (+ = toe down)
         right sole pitch = trunk pitch - (hip - knee + ankle - HOME sum) = 0
         sole roll (both legs) = trunk roll - (hip roll - HOME) = 0
     ROLL: the stand gives e_left - e_right of the hip rolls (no IMU needed); the mirror stops give
     e_left + e_right, which is also the mode that rolls the trunk; together: both hip rolls and the IMU
     roll bias.
     PITCH: from the robot's own sensors the sagittal chain error and the IMU pitch bias are identifiable
     only as a sum (left: e_hip + bias, right: e_hip - bias). The external reference is
  D. A SIDE PHOTO taken during each stand (phone at table height, ~1 m, square to the side): the angle of
     the trunk's straight TOP EDGE (shell rims, CAD: 64 mm straight, front-down 1.07 deg in the trunk
     frame) against the table line in the same picture -> the true trunk pitch (independent of the table
     slope and of the phone's tilt). It splits the sum. Entered at the end, or later:
     `python selfcal.py resolve <selfcal_*.json> --photo a,b`.

Output: the map (zeros, imu.level_accel), a report (each zero, its reference, its 1-sigma), the measured
stop limits into robot_facts_nobatt.json. Pass test: `harness.py hold` at HOME hands off: IMU pitch / roll
within 1.5 deg of the sim's.

Stop finder (friend's, copied): per servo, the others hold. Target advances 5 steps every 40 ms
(~11 deg/s) at goal speed 600 / acc 50; a direction ends when |load| > 20 % (PRESENT load: bits 0-9 in
0.1 %, bit 10 = sign) or when target - position > 45 steps; then back off 3 deg. /tmp/limit_stop
(and the harness stop file) = STOP.

Error convention: e = q_believed - q_true (deg) against the map the run started with;
new zero_steps = old + e / (sign * rad_per_step).
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import harness  # noqa: E402

STOP_FILE = "/tmp/limit_stop"
L = dict(yaw=0, roll=1, pitch=2, knee=3, ankle=4)
R = dict(yaw=9, roll=10, pitch=11, knee=12, ankle=13)
SIDES = {"left": L, "right": R}
NECK = 5
LEGS = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]
ST_JOINTS = LEGS + [NECK]
MIRROR = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1], float)  # right = -left (policy frame)
DEG = math.pi / 180.0

# friend's stop finder, exactly
SF_STEP, SF_TICK, SF_LOAD, SF_ERR, SF_BACKOFF_DEG = 5, 0.040, 200, 45, 3.0
MAX_WRITE_STEP_DEG = 4.0  # no target may jump more than this in one write (no steps, 2026-12-21)
SF_GOAL_SPEED, SF_GOAL_ACC = 600, 50
STOP_JOINTS = ("knee", "ankle", "roll", "yaw")

# references, LEFT-leg convention (right = mirrored), deg
HAND_REF = dict(knee=31.0, ankle=0.0, yaw=0.0)
# CAD (cad_constants(), test-locked): 'up' in the trunk frame lying upside down on the top plate, and
# the trunk pitch / roll (harness.pitch_roll_deg) of a flat-soled stance at exact HOME.
STAND_REF_DEG = (0.0, 0.0)
# side photo: the trunk's straight top edge (shell rims, x -32.5..+31.3 mm, 58 mesh vertices within 0.3 mm of
# the line) slopes front-DOWN by this much in the trunk frame; trunk pitch = photo angle - this
TOP_EDGE_FRONT_DOWN_DEG = 1.07
AWAY_HIP_DEG = 35.0          # the other leg swings this far forward of HOME during roll / yaw stops

# 1-sigma assumptions [deg] (in the report)
SIGMA = dict(stop=1.2,       # one stop centre vs its mirror twin (the robot's roll stops differ 4.7 deg in width)
             knee=1.5,       # straight by a ruler along thigh and shin
             ankle=2.0,      # sole square to the shin by a card corner
             yaw=2.5,        # foot parallel to the trunk side plate, by eye
             stand=0.5,      # sole contact on the table (per stand), sagittal
             stand_roll=1.0, # hip-roll backlash taken up by the stance (sim: ~1.1 deg outward each, legs loaded)
             photo=0.7,      # top-edge angle in a side photo at table height, vs the table line
             no_photo=10.0)  # prior on the IMU pitch bias when there is no photo (report flags it)


class Stop(Exception):
    pass


def decode_load(v):
    """PRESENT load -> signed 0.1 % units. Accepts the raw register (bits 0-9 magnitude, bit 10 direction)
    or an already signed value (robot_io_hw._load10, SimRobotIO)."""
    if v is None:
        return np.nan
    v = int(v)
    if v <= 1023:
        return float(v)
    return float(-(v & 0x3FF) if v & 0x400 else v & 0x3FF)


def pose(base, left=None, right=None):
    """14-vector [rad]: base with per-leg dicts {joint: deg} in the LEFT convention (right mirrored)."""
    q = np.array(base, float).copy()
    for side, d in (("left", left), ("right", right)):
        for k, v in (d or {}).items():
            j = SIDES[side][k]
            q[j] = math.radians(v) * MIRROR[j]
    return q


def rot_between(a, b):
    """Smallest rotation R with R @ a/|a| = b/|b|."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def joint_name(side, k):
    return f"{side}_{'hip_' if k in ('yaw', 'roll', 'pitch') else ''}{k}"


class MapCal:
    """io: harness.RobotIO; jm: harness.JointMap of the robot_map.json in use (IDs and signs right,
    zeros within ~25 deg so HOME is safe); rmap: that map. ask(stage, text) blocks until the user has
    done it; say(text) is the heads-up hook (spoken or printed)."""

    def __init__(self, io, jm, constants, rmap, say=print, ask=None, stop_file=STOP_FILE, headsup_s=2.0):
        self.io, self.jm0, self.c, self.rmap0 = io, jm, constants, rmap
        self.jm = jm
        self.say = say
        self.ask = ask or (lambda stage, text: input(text + "  [Enter] "))
        self.stop_file = stop_file
        self.headsup_s = headsup_s
        self.home = np.array(constants["home_rad"], float)
        self.mask = np.zeros(14, bool)
        self.mask[ST_JOINTS] = True
        self.mask &= jm.active
        self.target = None
        self.base_frame = harness.ImuFrame(rmap["imu"]["up"], rmap["imu"]["fwd"])  # without the old level trim
        self.rec = dict(stops={}, hand={}, stand=[], photo_pitch=[], meta=dict(rmap0=copy.deepcopy(rmap),
            date=time.strftime("%Y-%m-%d %H:%M"), zero_steps=jm.zero.tolist(), sign=jm.sign.tolist(),
            rad_per_step=jm.rad_per_step.tolist()))

    # ------------------------------------------------------------------ safety / io
    def check_stop(self):
        for f in (self.stop_file, harness.STOP_FILE):
            if f and os.path.exists(f):
                raise Stop(f"stop file {f}")

    def heads_up(self, msg):
        self.say(msg)
        self.settle(self.headsup_s)

    def settle(self, s):
        t_end = self.io.now() + s
        while self.io.now() < t_end - 1e-3:
            self.check_stop()
            self.io.sleep(min(0.05, max(0.005, t_end - self.io.now())))

    def steps(self):
        return self.io.read_steps(self.mask)

    def q0(self, steps):
        """Angles in the frame of the map the run started with (all errors are against it)."""
        return self.jm0.steps_to_rad(steps)

    def write(self, q_rad, slow=True):
        self.check_stop()
        q_rad = np.array(q_rad, float)
        if self.target is not None:  # no steps (user rule 2026-12-21): glide() moves well under this
            d = np.abs(q_rad - self.target)[self.mask]
            d = d[~np.isnan(d)]
            if d.size and np.degrees(d.max()) > MAX_WRITE_STEP_DEG:
                raise RuntimeError(f"step refused: a target would jump {np.degrees(d.max()):.1f} deg in one write "
                                   f"(limit {MAX_WRITE_STEP_DEG:g}); use glide()")
        self.target = q_rad
        self.io.write_steps(self.jm.rad_to_steps(np.where(self.mask, q_rad, np.nan)), self.mask, slow=slow)

    def torque_on(self, mask=None):
        mask = self.mask if mask is None else mask
        self.io.hold_current(mask)
        self.io.torque(True, mask)
        q = self.jm.steps_to_rad(self.steps())
        self.target = np.where(mask, q, self.target if self.target is not None else self.home)

    def glide(self, q_goal, deg_s=15.0, msg="Moving slowly."):
        self.heads_up(msg)
        q0 = self.target.copy()
        dist = float(np.nanmax(np.abs(q_goal - q0)[self.mask]))
        n = max(1, int(math.ceil(dist / (deg_s * DEG) / 0.02)))
        for i in range(1, n + 1):
            self.write(q0 + (q_goal - q0) * i / n)
            self.io.sleep(0.02)
        self.settle(0.5)

    def read_mean(self, seconds):
        """Mean raw steps and mean accelerometer (chip axes) over `seconds`."""
        S, A = [], []
        t_end = self.io.now() + seconds
        while self.io.now() < t_end:
            self.check_stop()
            S.append(self.steps())
            A.append(np.asarray(self.io.read_imu()[0], float))
            self.io.sleep(0.02)
        return np.nanmean(np.array(S), 0), np.mean(np.array(A), 0)

    def _rad(self, j, steps):
        return float(self.jm.sign[j] * (steps - self.jm.zero[j]) * self.jm.rad_per_step[j])

    # ------------------------------------------------------------------ friend's stop finder
    def find_stops(self, j, max_travel_deg=300.0):
        name = self.jm.names[j]
        self.heads_up(f"Finding the stops of {name}, slowly.")
        rps = self.jm.rad_per_step[j]
        s_start = float(self.steps()[j])
        tgt = self.jm.rad_to_steps(self.target)
        out = {}
        for direction in (+1, -1):
            pos = float(self.steps()[j])
            t, travelled, reason, extreme, load = pos, 0.0, "travel", pos, np.nan
            while True:
                self.check_stop()
                t += SF_STEP * direction
                travelled += SF_STEP * rps / DEG
                tgt[j] = t
                self.io.write_steps(np.where(self.mask, tgt, np.nan), self.mask, slow=True)
                self.io.sleep(SF_TICK)
                st = self.io.read_status(j) or {}
                pos = float(st["pos"]) if st.get("pos") is not None else float(self.steps()[j])
                load = decode_load(st.get("load"))
                extreme = max(extreme, pos) if direction > 0 else min(extreme, pos)
                if abs(load) > SF_LOAD:
                    reason = "load"
                    break
                if direction * (t - pos) > SF_ERR:
                    reason = "error"
                    break
                if travelled > max_travel_deg:
                    break
            out[direction] = dict(steps=extreme, reason=reason, load=load)
            tgt[j] = pos - direction * SF_BACKOFF_DEG * DEG / rps
            self.io.write_steps(np.where(self.mask, tgt, np.nan), self.mask, slow=True)
            self.settle(0.4)
        self.target[j] = self._rad(j, tgt[j])
        goal = self.target.copy()
        goal[j] = self._rad(j, s_start)
        self.glide(goal, msg=f"{name}: back.")
        ends = sorted(math.degrees(self.q0(np.where(np.arange(14) == j, out[d]["steps"], np.nan))[j]) for d in (1, -1))
        self.rec["stops"][name] = dict(lo_deg=ends[0], hi_deg=ends[1], reasons=[out[-1]["reason"], out[1]["reason"]])
        if "travel" in self.rec["stops"][name]["reasons"]:
            self.say(f"WARNING: {name} found no stop within {max_travel_deg:.0f} deg in one direction.")
        return self.rec["stops"][name]

    # ------------------------------------------------------------------ steps A-D
    def step_stops(self):
        self.ask("held_air", "A. Hold the robot UPRIGHT IN THE AIR (or hang it), legs free, ~5 min. Enter: torque on, "
                             "legs slowly to HOME.")
        if self.target is None:
            self.torque_on()
        self.glide(self.home, msg="Legs to HOME, slowly.")
        for side, other in (("left", "right"), ("right", "left")):
            for k in STOP_JOINTS:
                if k in ("roll", "yaw"):
                    hip = math.degrees(self.home[SIDES[other]["pitch"]] * MIRROR[SIDES[other]["pitch"]]) - AWAY_HIP_DEG
                    away = pose(self.home, **{other: dict(pitch=hip)})
                    if np.abs(away - self.target)[self.mask].max() > 1e-3:
                        self.glide(away, msg=f"{other} leg forward, out of the way.")
                self.find_stops(SIDES[side][k])
            self.glide(self.home, msg="Legs to HOME.")

    def step_hand(self):
        for side in ("left", "right"):
            J = SIDES[side]
            m = np.zeros(14, bool)
            m[[J["knee"], J["ankle"], J["yaw"]]] = True
            self.heads_up(f"{side} knee, ankle and hip yaw go LIMP now.")
            self.io.torque(False, m)
            self.ask(f"hand_{side}", f"B. {side.upper()} leg, by hand: knee STRAIGHT (ruler along thigh and shin), sole "
                                     "SQUARE to the shin (card corner), foot pointing STRAIGHT AHEAD (parallel to the "
                                     "trunk side plate). Hold it there, Enter (reads 1 s).")
            s, _ = self.read_mean(1.0)
            q = np.degrees(self.q0(s))
            self.rec["hand"][side] = {k: float(q[J[k]]) for k in ("knee", "ankle", "yaw")}
            self.say("Thanks, let go.")
            self.torque_on(m)
            self.glide(self.home, msg="Leg back to HOME.")

    def step_stand(self):
        self.ask("stand_held", "C. Pick the robot up and hold it upright in the air. Enter: legs to HOME.")
        self.use_map(self.provisional_map())
        self.glide(self.home, msg="Legs to HOME with the new knee / ankle / yaw zeros.")
        hips = np.zeros(14, bool)
        hips[[L["pitch"], L["roll"], R["pitch"], R["roll"]]] = True
        for n in (1, 2):
            if n == 2:
                self.ask("stand_lift", "C. Lift it (feet free) and keep holding it. Enter: hips powered, legs to HOME.")
                self.torque_on(hips)
                self.glide(self.home, msg="Legs to HOME.")
            self.ask(f"stand_{n}", ("C. Put it on its feet on the table, BOTH SOLES FLAT (press each foot flat with a "
                                    "finger if needed), hold the trunk by its back / hips (keep the top edge of the trunk "
                                    "visible), roughly upright; let it stand on its own weight, do not press down. Enter."
                                    if n == 1 else
                                    "C. Turn it 180 deg on the same spot, soles flat, hold it the same way. Enter."))
            self.heads_up("Hip pitch and hip roll go LIMP now; keep holding the trunk, soles flat.")
            self.io.torque(False, hips)
            self.settle(1.5)
            self.say("Reading 5 s. PHOTO now: phone at table height, ~1 m away, square to the robot's side, "
                     "table edge and the whole trunk in the picture.")
            s, a = self.read_mean(5.0)
            self.rec["stand"].append(dict(steps=s.tolist(), acc=a.tolist()))
            self.say("Got it.")
        self.ask("stand_lift", "C. Lift it (feet free) and keep holding it. Enter: hips powered again.")
        self.torque_on(hips)
        self.glide(self.home, msg="Legs to HOME.")
        ans = self.ask("photo", "D. From each photo: the angle of the trunk's straight TOP EDGE against the table line, "
                                f"front end DOWN = positive (deg), minus {TOP_EDGE_FRONT_DOWN_DEG:.2f} (CAD). Two numbers "
                                "'a,b' in stand order, or Enter to skip (hip pitch then stays tied to the IMU pitch; "
                                "re-solve later with selfcal.py resolve).")
        self.set_photo(ans)
        self.say("Hands-on part done.")

    def set_photo(self, ans):
        try:
            v = [float(x) for x in str(ans or "").replace(" ", "").split(",") if x]
        except ValueError:
            v = []
        self.rec["photo_pitch"] = v if len(v) == len(self.rec["stand"]) else []

    def run(self, steps=("stops", "hand", "stand")):
        t0 = self.io.now()
        for s in steps:
            getattr(self, "step_" + s)()
        self.rec["meta"]["duration_s"] = self.io.now() - t0
        return self.solve()

    # ------------------------------------------------------------------ solving
    def use_map(self, rmap):
        self.jm = harness.JointMap(rmap, self.c, use_head=self.jm0.use_head)
        if self.target is not None:
            self.target = np.where(self.mask, self.jm.steps_to_rad(self.steps()), self.target)

    def stop_center(self, name):
        st = self.rec["stops"].get(name)
        if not st or "travel" in st["reasons"]:
            return None
        return (st["lo_deg"] + st["hi_deg"]) / 2

    def _hand_rows(self, k, n):
        rows = []
        for i, side in ((1, "left"), (2, "right")):
            if k in HAND_REF and side in self.rec["hand"]:
                co = [0.0] * n
                co[i] = 1.0
                rows.append((co, self.rec["hand"][side][k] - HAND_REF[k] * (1 if side == "left" else -1), SIGMA[k]))
        return rows

    def _stop_rows(self, k, n):
        cl, cr = self.stop_center(joint_name("left", k)), self.stop_center(joint_name("right", k))
        if cl is None or cr is None:
            return [], None
        a, b = [0.0] * n, [0.0] * n
        a[0], a[1], b[0], b[2] = 1, 1, -1, 1
        return [(a, cl, SIGMA["stop"]), (b, cr, SIGMA["stop"])], cl + cr

    def solve_all(self):
        """All unknowns [deg, start-map frame]. Per pair (c = true left stop centre, e_left, e_right); hip pitch
        (e_left, e_right, b_pitch); hip roll (c, e_left, e_right, b_roll). b = what the untrimmed IMU frame reads
        with the trunk level (pitch, roll)."""
        res = {}
        for k in ("knee", "ankle", "yaw"):
            sr, lr = self._stop_rows(k, 3)
            rows = sr + self._hand_rows(k, 3)
            if rows:
                x, s = wls(rows, 3)
                res[k] = dict(left=x[1], right=x[2], s_left=s[1], s_right=s[2], stops_LplusR=lr)
        stands = []
        for st in self.rec["stand"]:
            q = np.degrees(self.q0(np.asarray(st["steps"])))
            g = self.base_frame.to_body(-np.asarray(st["acc"], float))
            th, ph = harness.pitch_roll_deg(g / np.linalg.norm(g))
            stands.append((q, th - STAND_REF_DEG[0], ph - STAND_REF_DEG[1]))
        home = np.degrees(self.home)
        if stands and "knee" in res and "ankle" in res:
            rows = []
            for q, th, ph in stands:
                for i, side, sg in ((0, "left", 1), (1, "right", -1)):
                    J = SIDES[side]
                    k_t = q[J["knee"]] - res["knee"][side]
                    a_t = q[J["ankle"]] - res["ankle"][side]
                    hs = home[J["pitch"]] - home[J["knee"]] + home[J["ankle"]]
                    co = [0.0, 0.0, 0.0]
                    co[i], co[2] = 1.0, float(sg)
                    rows.append((co, q[J["pitch"]] + sg * th - hs - k_t + a_t, SIGMA["stand"]))
            photo = self.rec.get("photo_pitch") or []
            for (q, th, ph), p in zip(stands, photo):
                rows.append(([0, 0, 1.0], th - p, SIGMA["photo"]))
            if not photo:
                rows.append(([0, 0, 1.0], 0.0, SIGMA["no_photo"]))
            x, s = wls(rows, 3)
            sk = {sd: math.hypot(res["knee"]["s_" + sd], res["ankle"]["s_" + sd]) for sd in SIDES}
            res["pitch"] = dict(left=x[0], right=x[1], s_left=math.hypot(s[0], sk["left"]),
                                s_right=math.hypot(s[1], sk["right"]), b=x[2], s_b=s[2], photo=bool(photo),
                                sum_left=x[0] + x[2], sum_right=x[1] - x[2])
            # roll: sole roll = trunk roll - (hip roll - HOME) = 0 per leg
            sr, lr = self._stop_rows("roll", 4)
            rows = list(sr)
            for q, th, ph in stands:
                for i, side, sg in ((1, "left", 1), (2, "right", -1)):
                    J = SIDES[side]
                    h_t = q[J["pitch"]] - res["pitch"][side]
                    cdp = math.cos(math.radians(h_t - home[J["pitch"]]))
                    co = [0.0] * 4
                    co[i], co[3] = 1.0, -cdp
                    rows.append((co, q[J["roll"]] - home[J["roll"]] - ph * cdp, SIGMA["stand_roll"]))
            x, s = wls(rows, 4)
            res["roll"] = dict(left=x[1], right=x[2], s_left=s[1], s_right=s[2], b=x[3], s_b=s[3], stops_LplusR=lr)
            res["tilts"] = [(th, ph) for q, th, ph in stands]
        else:
            sr, lr = self._stop_rows("roll", 3)
            if sr:  # stops alone: e_left + e_right, split evenly (provisional)
                res["roll"] = dict(left=lr / 2, right=lr / 2, s_left=np.inf, s_right=np.inf, stops_LplusR=lr)
        self.sol = res
        return res

    def imu_level(self):
        p = self.sol.get("pitch", {}).get("b")
        r = self.sol.get("roll", {}).get("b")
        if p is None or r is None:
            return None
        g_old = np.array([math.tan(math.radians(p)), math.tan(math.radians(r)), -1.0])
        g_old /= np.linalg.norm(g_old)
        level_accel = self.base_frame.R.T @ (-g_old)  # chip reading with the trunk level
        return dict(level_accel=level_accel.tolist(), pitch=p, roll=r, s_pitch=self.sol["pitch"]["s_b"],
                    s_roll=self.sol["roll"]["s_b"], photo=self.sol["pitch"]["photo"])

    def errors(self):
        """{joint: (e_deg, sigma_deg, reference)} against the map the run started with."""
        p = self.solve_all()
        photo = p.get("pitch", {}).get("photo")
        refs = dict(knee="mirror stops + knee straight by hand (+31/-31)",
                    ankle="mirror stops + sole square to the shin by hand (0)",
                    yaw="mirror stops + foot straight ahead by hand (0)",
                    roll="mirror stops (L+R) + flat-soled held stand (L-R)",
                    pitch=("flat-soled held stand through knee + ankle; common part from the side photo" if photo else
                           "flat-soled held stand; common part ASSUMES the IMU pitch bias is 0 (no photo)"))
        out = {}
        for k, ref in refs.items():
            if k in p:
                for side in SIDES:
                    e = float(p[k][side])
                    if np.isfinite(e):
                        out[joint_name(side, k)] = (e, float(p[k]["s_" + side]), ref)
        return out

    def provisional_map(self):
        """Knee, ankle, yaw (and the roll stop sum, split evenly) corrected; hip pitch untouched."""
        err = self.errors()
        return new_map(self.rmap0, {n: e for n, (e, s, r) in err.items() if "pitch" not in n})

    def solve(self):
        err = self.errors()
        rmap = new_map(self.rmap0, {n: e for n, (e, s, r) in err.items()})
        date = self.rec["meta"]["date"]
        lv = self.imu_level()
        if lv:
            rmap["imu"]["level_accel"] = [round(float(v), 6) for v in lv["level_accel"]]
            rmap["imu"]["level_source"] = (f"harness.py calibrate {date}: roll from mirror hip-roll stops + flat-soled "
                                           "stand; pitch from " + ("the side photo" if lv["photo"] else
                                                                   "NOTHING (assumed 0: no photo)"))
        names = [j["name"] for j in rmap["joints"]]
        for n, (e, s, ref) in err.items():
            rmap["joints"][names.index(n)]["zero_source"] = f"harness.py calibrate {date}: {ref}, 1-sigma {s:.1f} deg"
        limits = {n: [round(st["lo_deg"] - err.get(n, (0.0,))[0], 1), round(st["hi_deg"] - err.get(n, (0.0,))[0], 1)]
                  for n, st in self.rec["stops"].items() if "travel" not in st["reasons"]}
        self.result = dict(map=rmap, errors=err, limits=limits, level=lv, rec=self.rec)
        return self.result

    def report(self):
        r, p = self.result, self.sol
        lines = [f"Microduck self-calibration {self.rec['meta']['date']} (harness.py calibrate)", "",
                 "joint            correction  1-sigma  reference   (correction = true - old reading, deg)"]
        for n in self.jm0.names:
            if n in r["errors"]:
                e, s, ref = r["errors"][n]
                lines.append(f"{n:16s} {-e:+8.2f}    {s:5.2f}   {ref}")
        lv = r["level"]
        if lv:
            lines += ["", f"IMU level: with the trunk level the untrimmed IMU frame reads pitch {lv['pitch']:+.2f} "
                          f"(+-{lv['s_pitch']:.1f}) / roll {lv['roll']:+.2f} (+-{lv['s_roll']:.1f}) deg -> imu.level_accel. "
                          "IMU yaw is not measured (gravity does not need it)."]
        if "pitch" in p:
            pp = p["pitch"]
            lines.append(f"From the robot's own sensors the sagittal chain and the IMU pitch bias are identifiable only "
                         f"as a sum: left (hip - knee + ankle) error + IMU pitch bias = {pp['sum_left']:+.2f}, right "
                         f"{pp['sum_right']:+.2f} deg. " + ("The side photo fixed the split." if pp["photo"] else
                                                            "NO PHOTO: the split assumes bias 0; re-solve with the photo."))
        lines += ["", "consistency: mirror stops alone (e_left + e_right) vs final:"]
        for k in ("knee", "ankle", "yaw", "roll"):
            if k in p and p[k].get("stops_LplusR") is not None:
                lines.append(f"  {k:6s} stops {p[k]['stops_LplusR']:+6.2f}   final {p[k]['left'] + p[k]['right']:+6.2f}")
        if "tilts" in p:
            lines.append("  held stands, untrimmed IMU pitch/roll: " + ", ".join(f"{a:+.1f}/{b:+.1f}" for a, b in p["tilts"]))
        lines += ["", "measured limits (new frame, deg): " + ", ".join(f"{n} {v[0]:+.1f}..{v[1]:+.1f}" for n, v in r["limits"].items()),
                  "", "Not measured: hip pitch limits (no stops), IMU yaw, backlash.",
                  "Pass test: harness.py hold at HOME, hands off: IMU pitch/roll within 1.5 deg of the sim."]
        return "\n".join(lines)

    @classmethod
    def from_record(cls, rec, constants):
        """Re-solve a saved run (no robot): MapCal.from_record(json.load(..)['rec'], c)."""
        rmap0 = rec["meta"]["rmap0"]
        jm = harness.JointMap(rmap0, constants)
        self = cls.__new__(cls)
        self.jm0 = self.jm = jm
        self.c, self.rmap0, self.rec = constants, rmap0, rec
        self.home = np.array(constants["home_rad"], float)
        self.base_frame = harness.ImuFrame(rmap0["imu"]["up"], rmap0["imu"]["fwd"])
        return self


def wls(rows, n):
    """Weighted least squares: rows (coeffs[n], value, sigma). x, sigma(x) (inf where not determined)."""
    A = np.array([r[0] for r in rows], float).reshape(-1, n)
    b = np.array([r[1] for r in rows], float)
    w = 1.0 / np.array([r[2] for r in rows], float)
    used = np.flatnonzero(np.abs(A).sum(0) > 0)
    Aw = A[:, used] * w[:, None]
    x_u, *_ = np.linalg.lstsq(Aw, b * w, rcond=None)
    x, s = np.full(n, np.nan), np.full(n, np.inf)
    x[used] = x_u
    if np.linalg.matrix_rank(Aw) == len(used):
        s[used] = np.sqrt(np.diag(np.linalg.inv(Aw.T @ Aw)))
    return x, s


def new_map(rmap, err_deg: dict):
    """robot_map with zero_steps moved by the errors (e = believed - true, deg)."""
    m = copy.deepcopy(rmap)
    for j in m["joints"]:
        if j["name"] in err_deg and j["zero_steps"] is not None:
            t = m["servo_types"][j["servo"]]
            rps = math.radians(float(t["range_deg"])) / float(t["steps_per_rev"])
            j["zero_steps"] = round(float(j["zero_steps"]) + math.radians(err_deg[j["name"]]) / (j["sign"] * rps), 2)
    return m


def write_facts(path, limits, date, note=""):
    """Measured stop limits into robot_facts_nobatt.json joint_limits_deg (with source and date)."""
    f = json.load(open(path)) if os.path.exists(path) else {"joint_limits_deg": {}}
    jl = f.setdefault("joint_limits_deg", {})
    for n, v in limits.items():
        jl[n] = v
    jl["_source_powered_stops"] = (f"{date}: harness.py calibrate, powered stops (friend's finder: |load| > 20 % or "
                                   f"45 steps of lag), robot held in the air, in the self-calibrated frame, for "
                                   f"{', '.join(sorted(limits))}. {note}").strip()
    json.dump(f, open(path, "w"), indent=2)
    return path


def hold_log_implication(pitch_deg, roll_deg, sim_pitch_deg=1.0, sim_roll_deg=0.0, bias=(0.0, 0.0)):
    """A hands-off HOME hold reading -> correction to ADD to each hip reading (deg). bias = (pitch, roll) the
    IMU frame used for the reading shows with the trunk level (from this calibration). Assumes knee and ankle
    zeros are right. Pitch: the trunk-pitch (mirror) mode only, e.g. both hips moved oppositely in our frame.
    Roll: the trunk-roll mode (both hip rolls the same way)."""
    d_p = (pitch_deg - bias[0]) - sim_pitch_deg
    d_r = (roll_deg - bias[1]) - sim_roll_deg
    return {"left_hip_pitch": -d_p, "right_hip_pitch": +d_p, "left_hip_roll": d_r, "right_hip_roll": d_r}


# ============================================================================ CAD constants (Mac only)
def cad_constants(xml=None):
    """TOP_EDGE_FRONT_DOWN_DEG, STAND_REF_DEG, the sole chain and the ankle-square angle from the CAD model
    (MuJoCo + scipy). Test-locked against the constants above."""
    import mujoco
    from scipy.optimize import brentq
    from scipy.spatial import ConvexHull
    root = os.path.dirname(HERE)
    xml = xml or os.path.join(root, "src/mjlab_microduck/robot/microduck/robot_walk_nobatt.xml")
    m = mujoco.MjModel.from_xml_path(xml)
    d = mujoco.MjData(m)
    c = json.load(open(os.path.join(HERE, "policy_constants_nobatt.json")))
    names, home = c["joint_names"], np.array(c["home_rad"])
    qadr = [m.jnt_qposadr[m.joint(n).id] for n in names]

    def fk(q, Rwt=np.eye(3)):
        d.qpos[:] = 0
        qq = np.zeros(4)
        mujoco.mju_mat2Quat(qq, np.asarray(Rwt, float).reshape(9))
        d.qpos[3:7] = qq
        d.qpos[qadr] = q
        mujoco.mj_kinematics(m, d)

    def face(P, keep):
        H = ConvexHull(P)
        n = H.equations[:, :3]
        area = np.array([np.linalg.norm(np.cross(P[s[1]] - P[s[0]], P[s[2]] - P[s[0]])) / 2 for s in H.simplices])
        i = int(np.argmax(area * keep(n)))
        grp = (n @ n[i] > math.cos(math.radians(0.5))) & (np.abs(H.equations[:, 3] - H.equations[i, 3]) < 1e-3)
        v = (n[grp] * area[grp, None]).sum(0)
        return v / np.linalg.norm(v), float(area[grp].sum())

    def pts(gs):
        out = []
        for g in gs:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            out.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
        return np.concatenate(out)

    fk(home)
    out = {}
    tb = m.body("trunk_base").id
    Rt, pt = d.xmat[tb].reshape(3, 3).copy(), d.xpos[tb].copy()
    shell = [g for g in range(m.ngeom) if m.geom_bodyid[g] == tb and m.geom_type[g] == 7
             and "hull" not in m.mesh(m.geom_dataid[g]).name and "elec" not in m.mesh(m.geom_dataid[g]).name]
    xz = ((pts(shell) - pt) @ Rt)[:, [0, 2]]
    H = ConvexHull(xz)
    best = None
    for sx, eq in zip(H.simplices, H.equations):
        a, b = xz[sx[0]], xz[sx[1]]
        if eq[1] > 0.9 and (best is None or np.linalg.norm(b - a) > best[2]):  # upward-facing outline edge
            best = (a, b, np.linalg.norm(b - a))
    a, b = sorted(best[:2], key=lambda v: v[0])
    out["top_edge_front_down_deg"] = math.degrees(math.atan2(a[1] - b[1], b[0] - a[0]))
    out["top_edge_len_mm"] = best[2] * 1e3
    soles = {}
    for side in SIDES:
        g = m.geom(f"{side}_foot_collision").id
        n_out, _ = face(pts([g]), lambda n: n[:, 2] < -0.9)
        b = m.geom_bodyid[g]
        soles[side] = (b, d.xmat[b].reshape(3, 3).copy().T @ -n_out)
    nav = np.mean([d.xmat[b].reshape(3, 3) @ nf for b, nf in soles.values()], 0)
    Rref = rot_between(nav, [0, 0, 1.0])
    out["stand_ref_deg"] = harness.pitch_roll_deg(Rref.T @ np.array([0, 0, -1.0]))

    def sole_tilt(q, Rwt, side):
        b, _ = soles[side]
        fk(home, Rref)
        Rfs = d.xmat[b].reshape(3, 3).copy().T
        fk(q, Rwt)
        return np.array(harness.pitch_roll_deg((d.xmat[b].reshape(3, 3) @ Rfs).T @ np.array([0, 0, -1.0])))
    for side in SIDES:
        J = []
        for k in ("yaw", "roll", "pitch", "knee", "ankle"):
            j = names.index(joint_name(side, k))
            qp, qm = home.copy(), home.copy()
            qp[j] += 0.5 * DEG
            qm[j] -= 0.5 * DEG
            J.append((sole_tilt(qp, Rref, side) - sole_tilt(qm, Rref, side)) / 1.0)
        out[f"sole_chain_{side}"] = np.array(J).T.round(4).tolist()  # rows: sole pitch, roll; cols: yaw..ankle
    for side, sg in (("left", 1), ("right", -1)):
        jk, ja = names.index(f"{side}_knee"), names.index(f"{side}_ankle")
        b, nf = soles[side]

        def f(a):
            q = home.copy()
            q[jk], q[ja] = sg * math.radians(HAND_REF["knee"]), sg * math.radians(a)
            fk(q)
            ka, aa = d.xanchor[m.joint(f"{side}_knee").id], d.xanchor[m.joint(f"{side}_ankle").id]
            shin = (ka - aa) / np.linalg.norm(ka - aa)
            nw = d.xmat[b].reshape(3, 3) @ nf
            return math.degrees(math.atan2(shin[0] * nw[2] - shin[2] * nw[0], shin @ nw))
        out[f"ankle_square_{side}_deg"] = brentq(f, -30, 30)
    return out


# ============================================================================ harness entry
def mode_selfcal(io, jm, c, rmap, args, ui, h):
    """harness.py calibrate (default): the whole map from the robot. Writes the map (the old one kept as
    <map>.bak_<time>), a report and a json record in the log dir, and the measured limits (--facts)."""
    mask = np.isin(np.arange(14), ST_JOINTS) & jm.active
    harness._need(jm, mask)
    h.mask = mask
    h.startup()
    h.check_gains(set_kp=args.set_kp)
    hook = getattr(ui, "stage_hook", None)

    def ask(stage, text):
        if hook:
            hook(stage)
        return ui.ask(text + "  [Enter]", "")
    cal = MapCal(io, jm, c, rmap, say=ui.say, ask=ask, stop_file=STOP_FILE, headsup_s=0.3 if args.yes else 2.0)
    try:
        cal.run()
    except Stop as e:
        ui.say(f"STOPPED: {e}.")
        h.stop_sequence(str(e), choice="r" if args.yes else None)
        return 3
    res = cal.result
    rep = cal.report()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    os.makedirs(args.log_dir, exist_ok=True)
    rep_path = os.path.join(args.log_dir, f"selfcal_{stamp}.txt")
    open(rep_path, "w").write(rep + "\n")
    json.dump(dict(rec=cal.rec, errors={k: list(v) for k, v in res["errors"].items()}, limits=res["limits"]),
              open(os.path.join(args.log_dir, f"selfcal_{stamp}.json"), "w"), indent=1, default=float)
    ui.say(rep)
    if (ui.ask("Write the new map? [Y/n]", "y") or "y").strip().lower() != "n":
        if os.path.exists(args.map):
            os.replace(args.map, f"{args.map}.bak_{stamp}")
        json.dump(res["map"], open(args.map, "w"), indent=1)
        ui.say(f"map written: {args.map}")
    if getattr(args, "facts", None):
        write_facts(args.facts, res["limits"], cal.rec["meta"]["date"], f"Report {os.path.basename(rep_path)}.")
        ui.say(f"limits written: {args.facts}")
    ui.say(f"report: {rep_path}. Next: harness.py hold (pass: IMU pitch/roll within 1.5 deg of the sim at HOME).")
    h.stop_sequence("calibration done", choice="r" if args.yes else None)
    return 0


def _main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="re-solve a saved harness.py calibrate run (no robot)")
    ap.add_argument("cmd", choices=("resolve", "cad"))
    ap.add_argument("record", nargs="?")
    ap.add_argument("--photo", default="", help="trunk pitch from the side photos, 'a,b' (deg, stand order)")
    ap.add_argument("--constants", default=harness.CONSTANTS_PATH)
    ap.add_argument("--out-map", default=None, help="write the re-solved map here")
    args = ap.parse_args(argv)
    if args.cmd == "cad":
        print(json.dumps(cad_constants(), indent=1))
        return 0
    c = json.load(open(args.constants))
    rec = json.load(open(args.record))["rec"]
    cal = MapCal.from_record(rec, c)
    if args.photo:
        cal.set_photo(args.photo)
    cal.solve()
    print(cal.report())
    if args.out_map:
        json.dump(cal.result["map"], open(args.out_map, "w"), indent=1)
        print(f"map written: {args.out_map}")
    return 0


if __name__ == "__main__":
    sys.exit(_main())

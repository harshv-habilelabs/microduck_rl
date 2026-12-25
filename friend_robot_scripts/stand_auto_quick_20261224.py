"""Stand up from a hand-placed upright/folded pose, using servo positions, loads and the IMU.
Usage: stand_auto.py [dry] [crouch] [slow]   dry = read + print the plan, no motion; crouch = stop in the crouch.
Order (user, 2026-12-23): FEET flat with the ankles -> HIPS finish what the ankles cannot (they stop at -44)
-> check the soles really are flat -> NECK/HEAD up on their own, slowly -> crouch 62 -> ankle tilt fix -> balanced rise.
If the soles are already flat, all leg joints go to the crouch together instead (feet stay flat all the way).
Meant to work with NO hand support: with flat soles the body pitch must equal hip+knee+ankle-5.5.
Any tilt guard trip freezes the legs. One retry, only if the body has settled near the crouch tilt.
Lying on front/back/side is NOT handled: it says so and moves nothing."""
import sys, time, json, math, subprocess
RS = '/home/radxa/robot_scripts/'
sys.path.insert(0, RS)
from st3215 import ST3215
from scs0009 import SCS0009
import stand, gait, watch, csv, os

T0 = time.monotonic()
DRY = 'dry' in sys.argv[1:]
CROUCH_ONLY = 'crouch' in sys.argv[1:]
V = 1.0 if 'slow' in sys.argv[1:] else 2.0      # speed of the get-up (user 2026-12-23: faster); 'slow' = the proven slow timing
VL = 1.5 * V if V > 1 else 1.0                # leg motors 3x (user 2026-12-23: faster legs, head and neck unchanged)
LEGS_FROM = 0.45                              # part of the neck lift after which the legs start towards the crouch
VN = 1.5 if V > 1 else 1.0                    # neck lift 1.5x (user 2026-12-24: quicker); the 1.5x fall of 12-23 was before the legs followed the neck
VF = 1.4 if V > 1 else 1.0                    # face push 1.4x, slowing down at the end
D = 4096 / 360
IDS = list(range(1, 11))
STAND = {int(k): v for k, v in json.load(open(RS + 'stand_pose_sym.json'))['pose'].items()}
CROUCH = {int(k): v for k, v in json.load(open(RS + 'getup_poses.json'))['poses'][62]['servos'].items()}
NECK = json.load(open(RS + 'head_pose_centered.json'))['pose']['15']
LEGS = {'R': ((7, -1), (6, 1), (10, -1)), 'L': ((9, 1), (2, -1), (8, 1))}   # hip, knee, ankle
STAND_PITCH, CROUCH_PITCH = -5.5, -7.0
ANKLE_MAX, SOLE_TOL = 42.0, 6.0          # ankle stop is ~-44; sole counts as flat within 6 deg


class Stop(Exception):
    pass


class Log:
    """Every IMU sample plus one servo per control tick (round robin) -> motion_logs/auto_*.csv; also while a person helps
    or catches it. View: watch.py show. A logging problem must never stop a move, so all errors are ignored."""
    w = f = None; tag = 'start'; k = n = 0

    def open(self):
        try:
            os.makedirs(watch.LOGS, exist_ok=True)
            self.f = open(watch.LOGS + time.strftime('auto_%Y%m%d_%H%M%S.csv'), 'w', newline=''); self.w = csv.writer(self.f); self.w.writerow(watch.HEAD)
        except Exception: self.w = None

    def row(self, p, r, bus=None):
        if not self.w: return
        try:
            q = [''] * (2 * len(watch.ALL))
            self.n += 1
            if bus and self.n % 3 == 0:                        # a servo reading takes 13 ms of the 20 ms step
                j = self.k % len(watch.ALL); self.k += 1; s = bus.status(watch.ALL[j])
                if s: q[j] = s['pos']; q[j + len(watch.ALL)] = round(watch.load_pct(s))
            self.w.writerow([round(time.time(), 3), self.tag, round(p, 1), round(r, 1)] + q)
        except Exception: pass


log = Log()


def deg(P, sid, sg):
    return (P[sid] - STAND[sid]) * sg / D


def feet(P, pitch):
    return {s: sum(deg(P, *j) for j in js) - (pitch - STAND_PITCH) for s, js in LEGS.items()}


def read(b):
    return {i: stand.read_pos(b, i) for i in IDS}


def imu(n=40, full=False):
    if V > 1 and not full: n = max(8, n // 3)                  # shorter averaging; full=True where it can still tip
    for _ in range(n):
        p, r, _ = tilt.update(); log.row(p, r); time.sleep(0.01)
    return p, r


def loads(b, force=False):
    if V > 1 and not force: return 'loads in the log'
    out = []
    for i in IDS:
        s = b.status(i)
        if s:
            v = s['load'] & 1023
            out.append(f"{i}:{(-v if s['load'] & 1024 else v) / 10:+.0f}%")
    return ' '.join(out)


def glide(b, A, B, secs, guard, tag):
    n = max(1, int(secs * 50)); t = time.monotonic(); log.tag = tag
    for k in range(1, n + 1):
        f = 0.5 - 0.5 * math.cos(math.pi * k / n)
        b.sync_move({i: round(A[i] + (B[i] - A[i]) * f) for i in B}, speed=4000, acc=0)
        p, r, _ = tilt.update(); log.row(p, r, b)
        msg = guard(p, r)
        if msg:
            b.sync_move({i: stand.read_pos(b, i) for i in B}, speed=1000, acc=0)
            raise Stop(f"{tag}: {msg} - frozen")
        t += 0.02; time.sleep(max(0, t - time.monotonic()))


def rel(P):
    """hip+knee+ankle per side; body pitch with flat soles = rel + STAND_PITCH"""
    return {s: sum(deg(P, *j) for j in js) for s, js in LEGS.items()}


def level(P, use_hip):
    """joint targets that make hip+knee+ankle = 0 (soles flat, body at the stand tilt)"""
    T = dict(P)
    for js in LEGS.values():
        hip, knee, ank = (deg(P, *j) for j in js)
        a = max(-ANKLE_MAX, min(60.0, -(hip + knee)))
        T[js[2][0]] = round(STAND[js[2][0]] + js[2][1] * a * D)
        if use_hip:
            T[js[0][0]] = round(STAND[js[0][0]] + js[0][1] * (-(knee + a)) * D)
    return T


def leg_step(b, P, T, tag):
    p0, r0 = imu(20); top = max(p0, max(rel(P).values()) + STAND_PITCH, max(rel(T).values()) + STAND_PITCH) + 10
    low = min(p0, min(rel(T).values()) + STAND_PITCH, min(rel(P).values()) + STAND_PITCH) - 12
    secs = max(1.5, max(abs(T[i] - P[i]) for i in IDS) / D / 15) / VL
    guard = lambda p, r: f"pitch {p:+.1f} roll {r:+.1f}" if p > min(top, 40) or p < low or abs(r - r0) > 15 else None
    glide(b, P, T, secs, guard, tag)
    for _ in range(round(60 / VL)):                             # keep watching after the move: it once tipped here
        p, r, _g = tilt.update(); time.sleep(0.01)
        if guard(p, r):
            b.sync_move(read(b), speed=1000, acc=0)
            raise Stop(f"{tag}: tipping after the move, {guard(p, r)} - legs frozen")
    P = read(b); f = feet(P, p)
    print(f"{tag}: pitch {p:+.1f} roll {r:+.1f} sole R {f['R']:+.0f} L {f['L']:+.0f} deg | {loads(b)}", flush=True)
    return P, p, r, f


def lean(p, r):
    """Real sideways lean in deg. On its face (pitch near 90) the roll number blows up: 79/-33 is only 6 deg to the side."""
    return math.degrees(math.asin(math.sin(math.radians(r)) * math.cos(math.radians(p))))


def fold_legs(b):
    """Propped on its head with the legs partly straight: fold them under it. The tilt barely changes (hand log 2026-12-23)."""
    stand.hold_here(b, [15]); P = read(b); p0, r0 = imu(20); c = [0]
    def guard(p, r):                                           # tilt, and every 5th step one knee's load
        c[0] += 1
        if abs(p - p0) > 25 or p > 88 or p < -20 or abs(lean(p, r)) > (12 if p0 > 35 else 18): return f"pitch {p:+.1f} roll {r:+.1f} side lean {lean(p, r):+.0f}"
        if c[0] % 5 == 0:
            i = (2, 6, 1, 5, 7, 9)[c[0] // 5 % 6]; s = b.status(i)
            if s and (s['load'] & 1023) > (500 if i in (2, 6) else 400): return f"motor {i} load {(s['load'] & 1023) / 10:.0f}%"
    inward = max(CROUCH[1] - P[1], P[5] - CROUCH[5]) / D       # legs turned in can catch on each other when folding
    wide = {i: round(CROUCH[i] + o * 13 * D) for s, i, o in (('R', 5, -1), ('L', 1, 1)) if deg(P, *LEGS[s][0]) < -95}
    # a leg swung up past the body: bring it back opened 13 deg, the way the user moved it by hand past the head (2026-12-23)
    if wide or inward > 12 or min(deg(P, *js[1]) for js in LEGS.values()) < 0 or max(abs(CROUCH[i] - P[i]) for i in IDS) / D > 95:
        T = dict(P); T.update({i: CROUCH[i] for i in (1, 3, 4, 5)})     # a knee bent backwards: slowly past straight, legs in line
        T.update(wide)
        for js in LEGS.values():
            if deg(P, *js[1]) < 15: T[js[1][0]] = round(STAND[js[1][0]] + js[1][1] * 15 * D)
        glide(b, P, T, max(1.5, max(abs(T[i] - P[i]) for i in IDS) / D / 15), guard, 'straighten legs')
        time.sleep(0.2); P = read(b); p, r = imu(30); miss = max(abs(T[i] - P[i]) for i in IDS) / D
        print(f"0a LEGS IN LINE: pitch {p0:+.1f}->{p:+.1f} roll {r0:+.1f}->{r:+.1f}, off by {miss:.0f} deg", flush=True)
        if miss > 8: raise Stop('legs are blocked, not straightened')
        p0, r0 = p, r
    glide(b, P, {**CROUCH, **wide}, max(2.5, max(abs(CROUCH[i] - P[i]) for i in IDS) / D / 18) / (VL if p0 > 35 else 1),
          guard, 'fold legs')
    if wide: glide(b, {**CROUCH, **wide}, dict(CROUCH), 1.0, guard, 'close legs')
    time.sleep(0.4 / VL); P = read(b); p, r = imu(round(50 / VL)); miss = max(abs(CROUCH[i] - P[i]) for i in IDS) / D
    print(f"0a LEGS FOLDED: pitch {p0:+.1f}->{p:+.1f} roll {r0:+.1f}->{r:+.1f}, off by {miss:.0f} deg | {loads(b)}", flush=True)
    if miss > 8: raise Stop('legs are blocked, not folded')


def face_push(b):
    """Fallen forward on its face, legs still folded: the neck pushes the head down and lifts the body (70 -> ~0 deg)."""
    stand.hold_here(b, [15]); n = n0 = b.position(15); p0, r0 = imu(20); t = time.monotonic(); k, best, top = 0, p0, 0
    while n < 3410:
        n = min(3410, n + 18 * V * D * 0.02 * (max(1.0, min(VF, VF * (3410 - n) / 300)))); b.sync_move({15: round(n)}, speed=2000, acc=0); k += 1
        p, r, _g = tilt.update(); log.tag = 'face push'; log.row(p, r, b); best = min(best, p); why = None
        if k % 5 == 0:
            s = b.status(15); load = (s['load'] & 1023) / 10 if s else 0; top = max(top, load)
            if load > 45: why = f'neck load {load:.0f}%'
            if s and n - s['pos'] > 150: why = f"neck blocked at {s['pos']}"
        if p > p0 + 8 or p > best + 15 or p < -30 or abs(lean(p, r)) > 14: why = f'pitch {p:+.1f} roll {r:+.1f} side lean {lean(p, r):+.0f}'
        if why:
            b.sync_move({15: b.position(15)}, speed=1000, acc=0); raise Stop(f'face push: {why} - frozen')
        if k % 60 == 0: print(f"   neck {round(n)} pitch {p:+.1f} roll {r:+.1f} load {load:.0f}%", flush=True)
        t += 0.02; time.sleep(max(0, t - time.monotonic()))
    time.sleep(0.4 / V); p, r = imu(round(60 / V))
    print(f"0 HEAD PUSHED THE BODY UP: pitch {p0:+.1f}->{p:+.1f} roll {r:+.1f} most neck load {top:.0f}%", flush=True)
    if p > 25: raise Stop('body did not come up')


def legs_at(h, k, a):
    return {j[0]: round(STAND[j[0]] + j[1] * v * D) for js in LEGS.values() for j, v in zip(js, (h, k, a))}


def head_first():
    """The robot pushes itself up on its head: head pitch 14 released and 49 deg off left the body 22 deg too low (2026-12-24).
    Hold all head motors, then turn them to the normal pose; 14 slowly, stops if it strains."""
    H = json.load(open(RS + 'head_pose_centered.json'))['pose']; p0, r0 = imu(10); log.tag = 'head first'
    with SCS0009('/dev/ttyS5') as h:
        N = {i: h.position(i) for i in (14, 12, 13, 11)}
        if None in N.values(): raise Stop(f'a head motor does not answer {N}')
        for i, v in N.items(): h.move(i, v, speed=120); h.torque(i, True)
        for i in (12, 13, 11): h.move(i, H[str(i)], speed=120)
        a, z = N[14], H['14']; n = max(1, round(abs(z - a) / 2)); hard = 0; t = time.monotonic()      # 100 steps/s = 29 deg/s
        for k in range(1, n + 1):
            h.move(14, round(a + (z - a) * k / n), speed=200); p, r, _g = tilt.update(); log.row(p, r); why = None
            if k % 4 == 0:
                st = h.status(14); hard = hard + 1 if st and abs(st['load']) > 600 else 0
                if hard >= 3: why = f"head motor 14 strains at {st['pos']} (load {abs(st['load']) / 10:.0f}%)"
            if p < min(p0, 0) - 12 or p > p0 + 15 or abs(lean(p, r) - lean(p0, r0)) > 14: why = f'pitch {p:+.1f} roll {r:+.1f}'
            if why:
                h.move(14, h.position(14) or a, speed=120); raise Stop(f'head first: {why} - stopped')
            t += 0.02; time.sleep(max(0, t - time.monotonic()))
        if n > 5: time.sleep(0.3)
        e = h.position(14)
        if n > 5: print("HEAD FIRST: motor 14 %d -> %s (want %d), pitch %+.1f -> %+.1f" % (a, e, z, p0, imu(20)[0]), flush=True)
        if e is None or abs(e - z) > 35: raise Stop(f'head pitch did not get there ({e}, want {z})')


UPRIGHT, LEG_GAIN, LEG_MAX = 2.2, 0.35, 6.0   # roll reading when level; deg roll per deg leg change (measured 0.24..0.46)


def legs_d(q, d):
    """legs_at, but one leg longer: d > 0 right, d < 0 left, by d deg of knee; hip and ankle share it so the sole stays flat"""
    G = {}
    for s, js in LEGS.items():
        x = max(0.0, d if s == 'R' else -d)
        for j, v in zip(js, (q[0] + x / 2, q[1] - x, q[2] + x / 2)): G[j[0]] = round(STAND[j[0]] + j[1] * v * D)
    return G


def rock_up(b):
    """Head on the floor props the body, weight just ahead of the toes (lifting the head there = it falls forward).
    Body lowered on the head with the feet flat -> one fast head push, ankles following -> it lands on flat feet ->
    at once lean back (hips + ankles) so the head can be lifted. Not enough = it settles on its head: push harder."""
    stand.hold_here(b, [15]); LOW, TOP, H, K = 3107, 3414, -57.0, 91.5
    p0, r0 = imu(20)
    def guard(p, r): return f"pitch {p:+.1f} roll {r:+.1f}" if p > 34 or p < -30 or abs(r - r0) > 14 else None
    def now():
        q = read(b); q[15] = b.position(15); return q
    # user's idea 2026-12-23: no fast push, let the hips do it. Head at its limit, feet flat, hips slowly back, then lean.
    d = float(os.environ.get('TILT_TEST', 0))                  # test only: start tipped sideways on purpose
    for go in (1, 2, 3):                                       # it tips past the balance point or not ~0.8 s in: 15 of 17 did; retry
        A = now(); B = dict(A); B.update(legs_at(H, K, 0.5 + 5.5 - H - K)); B[15] = TOP
        glide(b, A, B, max(1.5 / VL, abs(TOP - A[15]) / D / 15 / V), guard, 'slow: ready'); time.sleep(0.3 / VL)
        for name, q, secs in (('hips back', (-44.0, 91.0, -40.5), 2.0 / VL), ('lean back', (-61.0, 91.5, -41.0), 1.5 if V == 1 else 1.2)):
            A = now(); B = dict(A); B.update(legs_d(q, d)); glide(b, A, B, secs, guard, 'slow: ' + name); time.sleep(0.3 if name == 'lean back' else 0.4 / VL)
            p, r = imu(30, name == 'lean back'); f = feet(read(b), p)
            print(f"2 SLOW {name.upper()}: pitch {p:+.1f} roll {r:+.1f} sole R {f['R']:+.0f} L {f['L']:+.0f}", flush=True)
            if name == 'hips back' and p > 12: raise Stop(f'body too low on its head (pitch {p:+.1f}, normal 0..4): head bent or something under it')
            # tipped sideways the lean back misses (0 of 4), levelled first it works (4 of 4, lean_test 2026-12-24)
            for _ in range(3 if name == 'hips back' else 0):
                if abs(r - UPRIGHT) <= 0.4: break
                d = max(-LEG_MAX, min(LEG_MAX, d - (r - UPRIGHT) / LEG_GAIN)); r1 = r
                A = now(); B = dict(A); B.update(legs_d(q, d)); glide(b, A, B, 0.4, guard, 'level sides'); time.sleep(0.13)
                p, r = imu(30); print(f"  LEVEL SIDES: roll {r1:+.1f} -> {r:+.1f} (leg {d:+.1f} deg)", flush=True)
        if p < -5 and max(abs(v) for v in f.values()) <= SOLE_TOL + 2:
            print("  hips alone were enough, no fast push", flush=True); return f
        print(f"  try {go}: weight still on the head", flush=True)
    print("  using the fast push", flush=True)
    for speed in (2600, 2600, 3000):        # 1200 and 1800 fell just short, 2600 landed it (2026-12-23)
        A = now(); B = dict(A); B.update(legs_at(H, K, 21 + 5.5 - H - K)); B[15] = LOW       # flat feet at the 21 deg it rests at
        glide(b, A, B, 2.5, guard, 'get ready'); time.sleep(0.4)
        p, r = imu(40); f = feet(read(b), p)
        print(f"2a FEET FLAT, HEAD LOW: pitch {p:+.1f} roll {r:+.1f} sole R {f['R']:+.0f} L {f['L']:+.0f}", flush=True)
        G = {i: v for i, v in legs_at(H, K, -35).items() if i in (8, 10)}; G[15] = TOP
        b.sync_move(G, speed=speed, acc=0); t0 = time.monotonic(); lo, tr, landed = p, [], False
        while time.monotonic() - t0 < 0.9:
            p, r, _g = tilt.update(); log.tag = 'fast push'; log.row(p, r); lo = min(lo, p); tr.append(round(p)); time.sleep(0.008)
            if guard(p, r) and p < 0: break
            if p < -3.5: landed = True; break
        print(f"2b FAST PUSH speed {speed}: furthest back {lo:+.1f}, {time.monotonic() - t0:.2f} s, pitch {tr[::6]}", flush=True)
        if landed:
            A = now(); B = dict(A); B.update(legs_at(H - 2, K, -41))   # reading takes 0.2 s; without that wait it held 0 of 3
            glide(b, A, B, 0.4, guard, 'lean back'); time.sleep(0.5)   # 11 servos took 0.2 s and it swung forward again (log)
            p, r = imu(50); f = feet(read(b), p)
            print(f"2c HIPS BACK: pitch {p:+.1f} roll {r:+.1f} sole R {f['R']:+.0f} L {f['L']:+.0f}", flush=True)
            if p < -5 and max(abs(v) for v in f.values()) <= SOLE_TOL + 2: return f
        time.sleep(0.5)
    raise Stop('did not get its weight back over the feet, resting on its head')


def neck_lift(b, legs=False):
    """Head hanging on the floor props the body up: lift the neck slowly under the tilt guard, body rocks back on its feet."""
    stand.hold_here(b, [15]); n0 = b.position(15); P0 = read(b); p0, r0 = imu(20)
    guard = lambda p, r: f"pitch {p:+.1f} roll {r:+.1f}" if p > p0 + (16 if legs else 10) or p < -23 or abs(r - r0) > 15 else None
    n = round(max(2.0, abs(NECK - n0) / D / 22) / VN * 50); t = time.monotonic(); log.tag = 'neck lift'
    for k in range(1, n + 1):                                  # legs=True: from half way the legs ease into the crouch, else the
        f = 0.5 - 0.5 * math.cos(math.pi * k / n)              # body leans back to -20 as the head comes up and can fall (2026-12-23)
        G = {15: round(n0 + (NECK - n0) * f)}
        if legs:
            g = max(0.0, (f - LEGS_FROM) / (1 - LEGS_FROM)); g = g * g * (3 - 2 * g)
            G.update({i: round(P0[i] + (CROUCH[i] - P0[i]) * g) for i in IDS})
        b.sync_move(G, speed=4000, acc=0)
        p, r, _g = tilt.update(); log.row(p, r, b)
        if guard(p, r):
            b.sync_move({i: stand.read_pos(b, i) for i in G}, speed=1000, acc=0); raise Stop(f'neck lift: {guard(p, r)} - frozen')
        t += 0.02; time.sleep(max(0, t - time.monotonic()))
    log.tag = 'neck settle'
    for _ in range(80 if V == 1 else 50):                      # it fell back 0.5 s AFTER the lift, so keep watching
        p, r, _g = tilt.update(); log.row(p, r); time.sleep(0.01)
        if guard(p, r): raise Stop(f'tipping after the neck lift, {guard(p, r)}')
    P = read(b); f = feet(P, p)
    print(f"2b HEAD OFF THE FLOOR: pitch {p:+.1f} roll {r:+.1f} sole R {f['R']:+.0f} L {f['L']:+.0f} deg", flush=True)
    return f


def neck_up(b):
    n = b.position(15)
    if n is None or abs(n - NECK) > 40:
        neck_lift(b)                                           # guarded; an unguarded lift here dropped it on its face 2026-12-23
    b.torque(15, True); b.move(15, NECK, speed=300, acc=20)     # same moves as headpose.py 1, without starting a new python
    H = json.load(open(RS + 'head_pose_centered.json'))['pose']
    with SCS0009('/dev/ttyS5') as h:
        for i in (14, 12, 13, 11): h.torque(i, True); h.move(i, H[str(i)], speed=120)
    time.sleep(0.5 if V == 1 else 0.1)
    n = b.position(15)
    if n is None or abs(n - NECK) > 60:
        raise Stop(f"neck did not come up ({n}, want {NECK})")
    print("3 NECK/HEAD up: pitch %+.1f roll %+.1f" % imu(60), flush=True)


def to_crouch(b):
    """feet flat -> hips -> neck/head -> crouch -> tilt fix; raises Stop if it tips or is not balanced"""
    p = imu(30)[0]; far = max(abs(CROUCH[i] - v) for i, v in read(b).items()) / D
    back = p < -8 and max(abs(v) for v in feet(read(b), p).values()) <= SOLE_TOL + 3
    if p <= 35 and not back and far > 25 and (b.position(15) or NECK) - NECK > 300:
        fold_legs(b)                                           # body level on its head, a leg out: fold slowly, rock_up would snap it round
    elif p > 35:
        if max(abs(CROUCH[i] - v) for i, v in read(b).items()) / D > 6: fold_legs(b)
        if imu(20)[0] > 25: face_push(b)
    P = read(b)
    if max(abs(P[i] - STAND[i]) for i in IDS) / D < 4:         # standing: same 1.0 s move as situps.py "down"
        neck_up(b); P = read(b); p1, r1 = imu()
        glide(b, P, CROUCH, 1.0, lambda p, r: f"tipping: pitch {p:+.1f} roll {r:+.1f}"
              if abs(p - p1) > 12 or abs(r - r1) > 12 else None, 'sit down')
        time.sleep(0.5); p, r = imu()
        print(f"SAT DOWN: pitch {p:+.1f} roll {r:+.1f} | {loads(b)}", flush=True)
        return
    if abs((b.position(15) or NECK) - NECK) > 300 and imu(30)[0] < -8 and max(abs(v) for v in feet(P, imu(10)[0]).values()) <= SOLE_TOL + 3:
        neck_lift(b, legs=True); P = read(b)                   # leaning back for real rests at -12; at -3 the weight was still on the head (2026-12-23)
    if (b.position(15) or NECK) - NECK > 300:                  # head still down: feet, hips back, and only then the neck
        rock_up(b); neck_lift(b, legs=True); P = read(b)
    p1, r1 = imu(30); f = feet(P, p1)
    if V > 1 and max(abs(v) for v in f.values()) <= SOLE_TOL and max(abs(CROUCH[i] - P[i]) for i in IDS) / D < 3:
        print(f"1+2 legs already in the crouch: pitch {p1:+.1f} roll {r1:+.1f}", flush=True)      # the neck lift brought them there
    elif max(abs(v) for v in f.values()) <= SOLE_TOL:      # soles already flat: turning only the ankles
        P, p1, r1, f = leg_step(b, P, dict(CROUCH), "1+2 LEGS TOGETHER (feet already flat)")   # tipped it 2026-12-23
    else:
        P, p1, r1, f = leg_step(b, P, level(P, False), "1 FEET (ankles)")
        P, p1, r1, f = leg_step(b, P, level(P, True), "2 HIPS")
    if max(abs(v) for v in f.values()) > SOLE_TOL:
        raise Stop(f"soles not flat (R {f['R']:+.0f} L {f['L']:+.0f} deg): weight is not on the feet, or it is being held")
    neck_up(b)
    P = read(b); p1, r1 = imu()
    far = max(abs(CROUCH[i] - P[i]) for i in IDS) / D; secs = 0.3 if far < 3 else max(2.5, far / 25)     # already there: no wait
    glide(b, P, CROUCH, secs, lambda p, r: f"tipping: pitch {p:+.1f} roll {r:+.1f}"
          if p > max(p1, CROUCH_PITCH) + 6 or p < min(p1, CROUCH_PITCH) - 18 or abs(r - r1) > 15 else None, 'to crouch')
    p, r = imu(); off = 0.0; C = dict(CROUCH)
    print(f"4 CROUCH: pitch {p:+.1f} roll {r:+.1f} | {loads(b)}", flush=True)
    for _ in range(4):
        if abs(p - CROUCH_PITCH) <= 2.5:
            break
        off = max(-8.0, min(8.0, off + 0.8 * (p - CROUCH_PITCH)))
        N = dict(CROUCH); N[8] = round(CROUCH[8] + off * D); N[10] = round(CROUCH[10] - off * D)
        glide(b, C, N, 0.5, lambda p, r: f"pitch {p:+.1f}" if abs(p - CROUCH_PITCH) > 25 else None, 'tilt fix')
        C = N; p, r = imu()
    print(f"5 BALANCE: pitch {p:+.1f} roll {r:+.1f} (ankles {off:+.1f} deg)", flush=True)
    if abs(p - CROUCH_PITCH) > 4 or abs(r) > 8:
        raise Stop(f"crouch not balanced (pitch {p:+.1f} roll {r:+.1f})")


if not DRY:
    watch.stop(); log.open()                                   # take over from the hand recorder
mpu = stand.MPU6050(4); _avg = mpu.average
if V > 1: mpu.average = lambda n=90: _avg(n)                   # gyro bias from 0.6 s instead of 1.4 s
tilt = gait.Tilt(mpu, stand.need(stand.load(), 'imu', 'imu'), 0.3)
cpu = int(open('/sys/class/thermal/thermal_zone0/temp').read()) / 1000
busy = subprocess.run(['fuser', '/dev/ttyS3', '/dev/ttyS5'], capture_output=True, text=True).stdout.strip()
with ST3215('/dev/ttyS3') as b:
    P = read(b); p, r = imu(60); f = feet(P, p)
    off = max(abs(P[i] - STAND[i]) for i in IDS) / D
    print(f"now: pitch {p:+.1f} roll {r:+.1f} | foot R {f['R']:+.0f} L {f['L']:+.0f} deg | CPU {cpu:.0f} C | {loads(b, True)}")
    for s, js in LEGS.items():
        print(f"  {s}: hip {deg(P, *js[0]):+.0f} knee {deg(P, *js[1]):+.0f} ankle {deg(P, *js[2]):+.0f} (from standing)")
    print("  to crouch: " + ' '.join(f"{i}:{(CROUCH[i] - P[i]) / D:+.0f}" for i in IDS), flush=True)
    why = None
    if busy: why = f"servo port in use by process {busy}"
    elif cpu > 80: why = f"Radxa too hot ({cpu:.0f} C)"
    elif p < -35 or p > 85 or abs(lean(p, r) if p > 35 else r) > (12 if p > 35 else 25) or (p > 35 and max(abs(P[i] - CROUCH[i]) for i in IDS) / D > 125): why = "body is not upright (lying or on its side)"
    elif off < 4 and p <= 35 and not CROUCH_ONLY: why = "already standing"
    if why:
        print("NOTHING MOVED:", why); sys.exit(0)
    print("plan: feet, hips, neck/head, crouch, balance, stand", flush=True)
    if DRY:
        sys.exit(0)
    stand.hold_here(b, IDS); time.sleep(0.2)

with ST3215('/dev/ttyS3') as b:
    for attempt in (1, 2):
        try:
            head_first(); to_crouch(b); break
        except Stop as e:
            print(f"try {attempt} STOPPED: {e}", flush=True)
            time.sleep(1.0); pa, ra = imu(100); pb, rb = imu(50)
            settled = abs(pb - pa) < 1 and -15 < pb < 4 and abs(rb) < 10
            print(f"  now pitch {pb:+.1f} roll {rb:+.1f}, {'settled' if settled else 'not safe to retry'}", flush=True)
            if attempt == 2 or not settled:
                print("NOT STANDING UP. Legs holding, torque on."); sys.exit(1)

if CROUCH_ONLY:
    print('DONE: in crouch, torque on')
    if 'risecheck' not in sys.argv[1:]: sys.exit(0)            # risecheck: also write the rise script, do not run it
s = open(RS + 'situps.py').read(); m = "STAND, up_s, 'to stand')"
if s.count(m) != 1:
    print("STOPPED in crouch: situps.py has changed, rise not run"); sys.exit(1)
s = s.replace(m, "STAND, up_s, 'up')")
c = "tilt = gait.Tilt(stand.MPU6050(4), axes, 0.3)\nfor _ in range(50):"
if V > 1 and s.count(c) == 1:                                  # reuse this run's gyro calibration instead of 2 s more
    json.dump({k: v for k, v in tilt.__dict__.items() if k != 'imu'}, open('/tmp/rise_tilt.json', 'w'))
    s = s.replace(c, "tilt = gait.Tilt.__new__(gait.Tilt); tilt.__dict__.update(json.load(open('/tmp/rise_tilt.json')))\n"
                     "tilt.imu = stand.MPU6050(4); tilt.t = time.monotonic()\nfor _ in range(20):")
open('/tmp/rise_balanced.py', 'w').write(s)
if 'risecheck' in sys.argv[1:]: sys.exit(0)
sys.argv = ['/tmp/rise_balanced.py', '0']                      # same process: a new python cost ~1 s
exec(compile(s, '/tmp/rise_balanced.py', 'exec'), {'__name__': '__main__'})
print(f"TOTAL {time.monotonic() - T0:.1f} s", flush=True)

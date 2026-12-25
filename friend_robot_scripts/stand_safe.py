"""Stand up safely from ANY folded pose, in the user's order, watching the IMU the whole time:
  1. FEET FLAT   - ankles only, using the foot angle worked out from hip/knee/ankle + IMU body tilt
  2. LEGS        - to crouch key pose 62 (feet stay flat), neck + head go up at the same time
  3. TILT        - body pitch corrected with the ankles to the normal crouch (-7 deg) before rising
  4. RISE        - crouch -> stand_pose_sym in 1.0 s, freezes if pitch/roll move > 12 deg
Usage: stand_safe.py [dry]     dry = only read + print the plan, no motion.
Joint maths (checked on crouch 62): foot angle vs body = hip + knee + ankle (deg from stand, toe-up +);
foot angle on the table = that - (IMU pitch + 5.5)."""
import sys, time, json, math, subprocess
sys.path.insert(0, '/home/radxa/robot_scripts')
from st3215 import ST3215
import stand, gait

DRY = len(sys.argv) > 1 and sys.argv[1] == 'dry'
RS = '/home/radxa/robot_scripts/'
D = 4096 / 360
STAND = {int(k): v for k, v in json.load(open(RS + 'stand_pose_sym.json'))['pose'].items()}
CROUCH = {int(k): v for k, v in json.load(open(RS + 'getup_poses.json'))['poses'][62]['servos'].items()}
LEGS = {'R': dict(h=(7, -1), k=(6, 1), a=(10, -1)), 'L': dict(h=(9, 1), k=(2, -1), a=(8, 1))}
IDS = list(range(1, 11))
STAND_PITCH, CROUCH_PITCH = -5.5, -7.0

axes = stand.need(stand.load(), 'imu', 'imu')
tilt = gait.Tilt(stand.MPU6050(4), axes, 0.3)


def imu(n=30):
    for _ in range(n):
        p, r, _ = tilt.update(); time.sleep(0.01)
    return p, r


def deg(P, sid, sg):
    return (P[sid] - STAND[sid]) * sg / D


def feet(P, pitch):
    out = {}
    for s, j in LEGS.items():
        rel = deg(P, *j['h']) + deg(P, *j['k']) + deg(P, *j['a'])
        out[s] = rel - (pitch - STAND_PITCH)
    return out


class Stop(Exception):
    pass


def glide(b, A, B, secs, guard=None, tag=''):
    """move all servos in A->B (dicts of counts) with a cosine profile at 50 Hz; guard(p,r) raises Stop"""
    n = max(1, int(secs * 50))
    for k in range(1, n + 1):
        f = 0.5 - 0.5 * math.cos(math.pi * k / n)
        b.sync_move({i: round(A[i] + (B[i] - A[i]) * f) for i in B}, speed=4000, acc=0)
        p, r, _ = tilt.update()
        if guard:
            msg = guard(p, r)
            if msg:
                here = {i: b.position(i) or A[i] for i in B}
                b.sync_move(here, speed=1000, acc=0)
                raise Stop(f"{tag}: {msg} - FROZEN where it is")
        time.sleep(0.015)


with ST3215('/dev/ttyS3') as b:
    P = {i: b.position(i) for i in IDS}
    p0, r0 = imu(60)
    f0 = feet(P, p0)
    print(f"now: IMU pitch {p0:+.1f} roll {r0:+.1f} | foot on table R {f0['R']:+.0f} L {f0['L']:+.0f} deg (toe-up +)", flush=True)
    for s, j in LEGS.items():
        print(f"  {s}: hip {deg(P, *j['h']):+.0f}  knee {deg(P, *j['k']):+.0f}  ankle {deg(P, *j['a']):+.0f}")
    # step 1 plan: ankles turn so each foot is flat
    T1 = dict(P)
    for s, j in LEGS.items():
        sid, sg = j['a']
        want = max(-40.0, min(80.0, deg(P, sid, sg) - f0[s]))
        T1[sid] = round(STAND[sid] + sg * want * D)
    print("plan 1 FEET FLAT: ankle R %+.0f -> %+.0f, L %+.0f -> %+.0f deg" % (
        deg(P, 10, -1), deg(T1, 10, -1), deg(P, 8, 1), deg(T1, 8, 1)), flush=True)
    if DRY:
        sys.exit(0)

    try:
        b.sync_move(P, speed=500, acc=0)
        for i in IDS:
            b.torque(i, True)
        time.sleep(0.2)
        # 1. FEET FLAT (body may settle while the feet come down: allow big but not wild changes)
        glide(b, P, T1, 1.5, lambda p, r: f"pitch {p:+.1f}" if p > 60 or p < -35 else (f"roll {r:+.1f}" if abs(r - r0) > 20 else None), "1 feet")
        p1, r1 = imu()
        P1 = {i: b.position(i) for i in IDS}
        f1 = feet(P1, p1)
        print(f"1 FEET FLAT done: pitch {p1:+.1f} roll {r1:+.1f} | foot R {f1['R']:+.0f} L {f1['L']:+.0f}", flush=True)
        # 2. LEGS to crouch + neck/head up in parallel
        head = subprocess.Popen(['python3', RS + 'headpose.py', '2'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # going to the crouch should bring the body BACK toward -7; if it tips FORWARD more than 6 deg, the feet
        # are not carrying it (it pivots on knees/hips) -> freeze at once (2 falls taught this)
        glide(b, P1, CROUCH, 2.5, lambda p, r: f"pitch {p:+.1f} (tipping forward)" if p > max(p1, CROUCH_PITCH) + 6 or p < -25 else (f"roll {r:+.1f}" if abs(r - r1) > 15 else None), "2 legs")
        head.wait(timeout=10)
        p2, r2 = imu()
        print(f"2 CROUCH done: pitch {p2:+.1f} roll {r2:+.1f}  (normal crouch {CROUCH_PITCH:+.1f})", flush=True)
        # 3. TILT: ankles move the body back/forward with the feet flat (toe-up = body back)
        C3 = dict(CROUCH); off = 0.0
        for _ in range(4):
            p3, r3 = imu()
            err = p3 - CROUCH_PITCH
            if abs(err) <= 2.5:
                break
            off = max(-8.0, min(8.0, off + 0.8 * err))
            new = dict(CROUCH); new[8] = round(CROUCH[8] + off * D); new[10] = round(CROUCH[10] - off * D)
            glide(b, C3, new, 0.5, lambda p, r: f"pitch {p:+.1f}" if abs(p - CROUCH_PITCH) > 25 else None, "3 tilt")
            C3 = new
        p3, r3 = imu()
        print(f"3 TILT done: pitch {p3:+.1f} roll {r3:+.1f} (ankle offset {off:+.1f} deg)", flush=True)
        if abs(p3 - CROUCH_PITCH) > 4 or abs(r3) > 8:
            raise Stop(f"crouch not balanced (pitch {p3:+.1f} roll {r3:+.1f}) - NOT rising")
        # 4. RISE with guard
        glide(b, C3, STAND, 1.0, lambda p, r: f"pitch {p:+.1f}" if abs(p - p3) > 12 or abs(r - r3) > 12 else None, "4 rise")
        time.sleep(1.0)
        p4, r4 = imu()
        print(f"4 STANDING: pitch {p4:+.1f} roll {r4:+.1f}  (normal stand {STAND_PITCH:+.1f})", flush=True)
    except Stop as e:
        print("STOPPED:", e, flush=True)

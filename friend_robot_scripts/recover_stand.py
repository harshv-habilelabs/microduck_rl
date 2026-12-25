"""Bring a robot that leans FORWARD (weight on its toes) back onto its feet, then crouch, then rise.
Small steps, IMU read after every step, undo + stop if it tips the wrong way.
  A. ankles toe-up 2 deg per step (max +16) until pitch <= +1  (moves the body back over the heels)
  B. legs to crouch 62 in 10 % steps, each step must not tip forward by more than 2 deg
  C. tilt check (crouch ~ -7) and 1.0 s rise to stand_pose_sym with 12 deg guard
Usage: recover_stand.py"""
import sys, time, json, math
sys.path.insert(0, '/home/radxa/robot_scripts')
from st3215 import ST3215
import stand, gait

RS = '/home/radxa/robot_scripts/'
D = 4096 / 360
STAND = {int(k): v for k, v in json.load(open(RS + 'stand_pose_sym.json'))['pose'].items()}
CROUCH = {int(k): v for k, v in json.load(open(RS + 'getup_poses.json'))['poses'][62]['servos'].items()}
IDS = list(range(1, 11))
ANK = {8: +1, 10: -1}                      # + = toe up
axes = stand.need(stand.load(), 'imu', 'imu')
tilt = gait.Tilt(stand.MPU6050(4), axes, 0.3)


def imu(n=25):
    for _ in range(n):
        p, r, _ = tilt.update(); time.sleep(0.01)
    return p, r


def glide(b, A, B, secs):
    n = max(1, int(secs * 50))
    for k in range(1, n + 1):
        f = 0.5 - 0.5 * math.cos(math.pi * k / n)
        b.sync_move({i: round(A[i] + (B[i] - A[i]) * f) for i in B}, speed=4000, acc=0)
        tilt.update(); time.sleep(0.015)


with ST3215('/dev/ttyS3') as b:
    P = {i: b.position(i) for i in IDS}
    for i in IDS:
        b.torque(i, True)
    p, r = imu(60)
    print(f"start pitch {p:+.1f} roll {r:+.1f}", flush=True)
    # A. ankles toe-up
    up = 0.0
    while p > 1.0 and up < 16:
        Q = dict(P)
        for i, sg in ANK.items():
            Q[i] = round(P[i] + sg * 2.0 * D)
        glide(b, P, Q, 0.3)
        p2, r = imu()
        print(f"A ankles +{up + 2:.0f}: pitch {p2:+.1f}", flush=True)
        if p2 > p + 1.5:
            glide(b, Q, P, 0.3); print("A: tipped forward -> undone, STOP", flush=True); sys.exit(1)
        P, p, up = Q, p2, up + 2
    if p > 4:
        print(f"A: pitch still {p:+.1f} - STOP (not safe to go on)", flush=True); sys.exit(1)
    # B. legs to crouch in 10 % steps
    start = dict(P)
    for k in range(1, 11):
        f = k / 10
        Q = {i: round(start[i] + (CROUCH[i] - start[i]) * f) for i in IDS}
        glide(b, P, Q, 0.25)
        p2, r = imu(15)
        print(f"B crouch {k * 10:3d}%: pitch {p2:+.1f} roll {r:+.1f}", flush=True)
        if p2 > p + 2.0 or abs(r) > 12:
            glide(b, Q, P, 0.25); print("B: tipped -> undone, STOP", flush=True); sys.exit(1)
        P, p = Q, min(p, p2) if p2 < p else p2
    # C. tilt fix + rise
    p, r = imu()
    off = 0.0
    for _ in range(4):
        err = p - (-7.0)
        if abs(err) <= 2.5:
            break
        off = max(-8.0, min(8.0, off + 0.8 * err))
        Q = dict(CROUCH); Q[8] = round(CROUCH[8] + off * D); Q[10] = round(CROUCH[10] - off * D)
        glide(b, P, Q, 0.5); P = Q; p, r = imu()
    print(f"C crouch: pitch {p:+.1f} roll {r:+.1f} (ankle offset {off:+.1f})", flush=True)
    if abs(p + 7.0) > 4 or abs(r) > 8:
        print("C: crouch not balanced - NOT rising", flush=True); sys.exit(1)
    p0, r0 = p, r
    n = 50
    for k in range(1, n + 1):
        f = 0.5 - 0.5 * math.cos(math.pi * k / n)
        b.sync_move({i: round(P[i] + (STAND[i] - P[i]) * f) for i in IDS}, speed=4000, acc=0)
        pp, rr, _ = tilt.update()
        if abs(pp - p0) > 12 or abs(rr - r0) > 12:
            here = {i: b.position(i) or P[i] for i in IDS}
            b.sync_move(here, speed=1000, acc=0)
            print(f"RISE: pitch {pp:+.1f} roll {rr:+.1f} - FROZEN", flush=True); sys.exit(1)
        time.sleep(0.015)
    time.sleep(1.0)
    p, r = imu()
    print(f"STANDING: pitch {p:+.1f} roll {r:+.1f} (normal -5.5)", flush=True)

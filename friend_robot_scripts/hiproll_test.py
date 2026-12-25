"""Shift both hip-roll servos (1, 5) by D degrees from stand_pose_sym.json, measure loads + tilt.
Usage: hiproll_test.py D   (D -2 = pelvis toward robot's right). Other servos untouched. Saves nothing."""
import sys, time, json, math
sys.path.insert(0, '/home/radxa/robot_scripts')
import stand, gait
from st3215 import ST3215
D = float(sys.argv[1])
SPD = 4096 / 360
STAND = {int(k): v for k, v in json.load(open('/home/radxa/robot_scripts/stand_pose_sym.json'))['pose'].items()}
goal = {1: round(STAND[1] + D * SPD), 5: round(STAND[5] + D * SPD)}
axes = stand.need(stand.load(), 'imu', 'imu')
tilt = gait.Tilt(stand.MPU6050(4), axes, 0.3)
for _ in range(30): tilt.update(); time.sleep(0.01)
p0, r0, _ = tilt.update()
def ld(s):
    v = s['load'] & 1023; return (-v if s['load'] & 1024 else v) / 10
with ST3215('/dev/ttyS3') as b:
    start = {i: stand.read_pos(b, i) for i in (1, 5)}
    print(f"hip roll 1: {start[1]} -> {goal[1]}, 5: {start[5]} -> {goal[5]}  (D {D:+.1f} deg); tilt before {p0:+.1f}/{r0:+.1f}", flush=True)
    n = 25
    for k in range(1, n + 1):
        f = 0.5 - 0.5 * math.cos(math.pi * k / n)
        b.sync_move({i: round(start[i] + (goal[i] - start[i]) * f) for i in (1, 5)}, speed=2000, acc=0)
        p, r, _ = tilt.update()
        if abs(p - p0) > 8 or abs(r - r0) > 8:
            here = {i: stand.read_pos(b, i) for i in (1, 5)}
            b.sync_move(here, speed=1000, acc=0)
            raise SystemExit(f"STOPPED: tilt {p:+.1f}/{r:+.1f}, hip rolls frozen at {here}")
        time.sleep(0.02)
    t_end = time.monotonic() + 1.0
    while time.monotonic() < t_end: tilt.update(); time.sleep(0.02)
    acc = {i: [] for i in range(1, 11)}; ps = []; rs = []
    for _ in range(15):
        for i in range(1, 11):
            s = b.status(i)
            if s: acc[i].append(ld(s))
        p, r, _ = tilt.update(); ps.append(p); rs.append(r)
    a = {i: sum(v) / len(v) for i, v in acc.items()}
    print(f"tilt after pitch {sum(ps)/len(ps):+.1f} roll {sum(rs)/len(rs):+.1f}")
    print(f"knee     R6 {a[6]:+5.1f}%  L2 {a[2]:+5.1f}%")
    print(f"hip roll R1 {a[1]:+5.1f}%  L5 {a[5]:+5.1f}%   pos 1:{stand.read_pos(b,1)} 5:{stand.read_pos(b,5)}")
    print(f"hip pit  R7 {a[7]:+5.1f}%  L9 {a[9]:+5.1f}%")
    print(f"ankle    R10 {a[10]:+5.1f}% L8 {a[8]:+5.1f}%")
    print(f"hip yaw  R4 {a[4]:+5.1f}%  L3 {a[3]:+5.1f}%")
    print(f"total |load| R {sum(abs(a[i]) for i in (1,4,6,7,10)):.1f}%  L {sum(abs(a[i]) for i in (2,3,5,8,9)):.1f}%")

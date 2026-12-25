"""Stand pose (stand_pose_sym.json) with the LEFT foot raised LU mm (= left leg shorter), right RU mm.
Usage: leglen_test.py LU [RU=0]   Hip rolls go back to the stand pose. Measures loads + tilt. Saves nothing."""
import sys, time, json, math
sys.path.insert(0, '/home/radxa/robot_scripts')
import stand, gait
from st3215 import ST3215
LU = float(sys.argv[1]); RU = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
STAND = {int(k): v for k, v in json.load(open('/home/radxa/robot_scripts/stand_pose_sym.json'))['pose'].items()}
geo = gait.load_settings()
goal = gait.targets(STAND, geo, 0, {"left": (0, LU), "right": (0, RU)}, {"left": 0, "right": 0})
goal = {i: goal[i] for i in STAND}
axes = stand.need(stand.load(), 'imu', 'imu')
tilt = gait.Tilt(stand.MPU6050(4), axes, 0.3)
for _ in range(30): tilt.update(); time.sleep(0.01)
p0, r0, _ = tilt.update()
def ld(s):
    v = s['load'] & 1023; return (-v if s['load'] & 1024 else v) / 10
with ST3215('/dev/ttyS3') as b:
    start = {i: stand.read_pos(b, i) for i in STAND}
    print(f"left up {LU:+.1f} mm, right up {RU:+.1f} mm; changes vs stand:",
          {i: goal[i] - STAND[i] for i in STAND if goal[i] != STAND[i]}, f"tilt before {p0:+.1f}/{r0:+.1f}", flush=True)
    n = 25
    for k in range(1, n + 1):
        f = 0.5 - 0.5 * math.cos(math.pi * k / n)
        b.sync_move({i: round(start[i] + (goal[i] - start[i]) * f) for i in STAND}, speed=2000, acc=0)
        p, r, _ = tilt.update()
        if abs(p - p0) > 8 or abs(r - r0) > 8:
            here = {i: stand.read_pos(b, i) for i in STAND}
            b.sync_move(here, speed=1000, acc=0)
            raise SystemExit(f"STOPPED: tilt {p:+.1f}/{r:+.1f}, legs frozen")
        time.sleep(0.02)
    t_end = time.monotonic() + 1.0
    while time.monotonic() < t_end: tilt.update(); time.sleep(0.02)
    acc = {i: [] for i in STAND}; ps = []; rs = []; pos = {}
    for _ in range(15):
        for i in STAND:
            s = b.status(i)
            if s: acc[i].append(ld(s)); pos[i] = s['pos']
        p, r, _ = tilt.update(); ps.append(p); rs.append(r)
    a = {i: sum(v) / len(v) for i, v in acc.items()}
    print(f"tilt after pitch {sum(ps)/len(ps):+.1f} roll {sum(rs)/len(rs):+.1f}")
    for r_, l_, n_ in ((6, 2, 'knee'), (1, 5, 'hip roll'), (7, 9, 'hip pitch'), (10, 8, 'ankle'), (4, 3, 'hip yaw')):
        print(f"{n_:9s} R{r_:<2d} {a[r_]:+5.1f}% ({pos[r_]-goal[r_]:+d})  L{l_:<2d} {a[l_]:+5.1f}% ({pos[l_]-goal[l_]:+d})")
    print(f"total |load| R {sum(abs(a[i]) for i in (1,4,6,7,10)):.1f}%  L {sum(abs(a[i]) for i in (2,3,5,8,9)):.1f}%")

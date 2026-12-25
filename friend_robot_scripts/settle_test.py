"""Settle step: quickly lift one foot a few mm and set it back down (stand_pose_sym.json), then measure.
Usage: settle_test.py [side=left] [lift_mm=3] [up_s=0.12]   IMU guard 8 deg. Saves nothing."""
import sys, time, json, math
sys.path.insert(0, '/home/radxa/robot_scripts')
import stand, gait
from st3215 import ST3215
side = sys.argv[1] if len(sys.argv) > 1 else 'left'
LIFT = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
UP = float(sys.argv[3]) if len(sys.argv) > 3 else 0.12
STAND = {int(k): v for k, v in json.load(open('/home/radxa/robot_scripts/stand_pose_sym.json'))['pose'].items()}
geo = gait.load_settings()
def pose_up(mm):
    feet = {"left": (0, mm if side == 'left' else 0), "right": (0, mm if side == 'right' else 0)}
    g = gait.targets(STAND, geo, 0, feet, {"left": 0, "right": 0}); return {i: g[i] for i in STAND}
axes = stand.need(stand.load(), 'imu', 'imu')
tilt = gait.Tilt(stand.MPU6050(4), axes, 0.3)
for _ in range(30): tilt.update(); time.sleep(0.01)
p0, r0, _ = tilt.update()
def ld(s):
    v = s['load'] & 1023; return (-v if s['load'] & 1024 else v) / 10
def measure(b, tag):
    acc = {i: [] for i in STAND}
    for _ in range(10):
        for i in STAND:
            s = b.status(i)
            if s: acc[i].append(ld(s))
        tilt.update()
    a = {i: sum(v) / len(v) for i, v in acc.items()}
    print(f"{tag:7s} knee R6 {a[6]:+5.1f} L2 {a[2]:+5.1f} | hip roll R1 {a[1]:+5.1f} L5 {a[5]:+5.1f} | "
          f"total R {sum(abs(a[i]) for i in (1,4,6,7,10)):.1f} L {sum(abs(a[i]) for i in (2,3,5,8,9)):.1f} | "
          f"tilt {tilt.pitch:+.1f}/{tilt.roll:+.1f}", flush=True)
with ST3215('/dev/ttyS3') as b:
    # first go back to the saved stand pose (from the 2 mm test), gently
    start = {i: stand.read_pos(b, i) for i in STAND}
    for k in range(1, 26):
        f = 0.5 - 0.5 * math.cos(math.pi * k / 25)
        b.sync_move({i: round(start[i] + (STAND[i] - start[i]) * f) for i in STAND}, speed=2000, acc=0)
        tilt.update(); time.sleep(0.02)
    time.sleep(0.8)
    measure(b, 'before')
    lo = STAND; hi = pose_up(LIFT); n = max(3, int(UP * 50)); pmin = pmax = tilt.pitch; rmin = rmax = tilt.roll
    for seg in ((lo, hi), (hi, hi), (hi, lo)):
        a_, b_ = seg
        for k in range(1, n + 1):
            f = 0.5 - 0.5 * math.cos(math.pi * k / n)
            b.sync_move({i: round(a_[i] + (b_[i] - a_[i]) * f) for i in STAND}, speed=4000, acc=0)
            p, r, _ = tilt.update(); pmin, pmax, rmin, rmax = min(pmin, p), max(pmax, p), min(rmin, r), max(rmax, r)
            if abs(p - p0) > 8 or abs(r - r0) > 8:
                b.sync_move(STAND, speed=1500, acc=0)
                raise SystemExit(f"STOPPED: tilt {p:+.1f}/{r:+.1f}, back to stand pose")
            time.sleep(0.02)
    t_end = time.monotonic() + 1.0
    while time.monotonic() < t_end:
        p, r, _ = tilt.update(); pmin, pmax, rmin, rmax = min(pmin, p), max(pmax, p), min(rmin, r), max(rmax, r); time.sleep(0.02)
    print(f"settle  {side} foot up {LIFT} mm for {3*UP:.2f} s: tilt range pitch {pmin:+.1f}..{pmax:+.1f} roll {rmin:+.1f}..{rmax:+.1f}", flush=True)
    measure(b, 'after')

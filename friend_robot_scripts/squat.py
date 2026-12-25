"""Squats from the standing pose. Usage: squat.py [reps=3] [depth_mm=15] [down_s=1.5] [com=2] [fwd_mm=0]
Body lowers by depth_mm (both feet 'up'), feet stay at x=-com. Aborts back to standing if tilt
moves more than 12 deg from start. Torque stays ON."""
import sys, time
sys.path.insert(0, '/home/radxa/robot_scripts')
import gait, stand, getup
from st3215 import ST3215
reps = int(sys.argv[1]) if len(sys.argv) > 1 else 3
depth = float(sys.argv[2]) if len(sys.argv) > 2 else 15.0
dur = float(sys.argv[3]) if len(sys.argv) > 3 else 1.5
com = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0
fwd = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0   # mm feet move forward at full depth
pose = stand.target_pose(stand.load()); pose.pop(11, None); pose.pop(15, None)
geo = gait.load_settings(); imu = stand.MPU6050(4)
def goal(d):
    x = -com + fwd * d / max(depth, 1e-6)
    return gait.targets(pose, geo, 0, {"left": (x, d), "right": (x, d)}, {"left": 0, "right": 0})
def tilt():
    return getup.tilt_of(imu.read()[0])
def load_of(bot, i):
    r = bot.read(i, 60, 2)
    if not r: return 0
    v = r[0] | r[1] << 8
    return (v & 1023) / 10
with ST3215('/dev/ttyS3') as bot:
    stand.ramp(bot, goal(0), 1.5); time.sleep(0.5)
    p0, r0 = getup.tilt_of(imu.average(60)[0])
    print(f"start pitch {p0:+.1f} roll {r0:+.1f}  fwd {fwd} mm  depth {depth} mm, {reps} reps, {dur}s down/up")
    cur, ok, bad = 0.0, True, 0
    for rep in range(1, reps + 1):
        pmin = pmax = rmin = rmax = 0.0
        for a, b in ((0.0, depth), (depth, 0.0)):
            n = int(dur * 50)
            for k in range(1, n + 1):
                s = k / n; s = s * s * (3 - 2 * s)
                cur = a + (b - a) * s
                bot.sync_move(goal(cur), speed=gait.SPEED, acc=gait.ACC)
                p, r = tilt(); dp, dr = p - p0, r - r0
                bad = bad + 1 if (abs(dp) > 12 or abs(dr) > 12) else 0
                if bad != 1:                 # one odd reading is ignored unless it repeats
                    pmin, pmax, rmin, rmax = min(pmin, dp), max(pmax, dp), min(rmin, dr), max(rmax, dr)
                if bad >= 3:
                    print(f"rep {rep}: tilt {dp:+.1f}/{dr:+.1f} too much -> back to standing"); ok = False; break
                time.sleep(0.02)
            if not ok: break
            if b == depth:
                time.sleep(0.4)
                print(f"rep {rep}: bottom loads knee6 {load_of(bot,6):.0f}% knee2 {load_of(bot,2):.0f}%", end="  ")
        print(f"pitch [{pmin:+.1f} {pmax:+.1f}] roll [{rmin:+.1f} {rmax:+.1f}]")
        if not ok: break
        time.sleep(0.4)
    stand.ramp(bot, goal(0), 1.5); time.sleep(0.5)
    p, r = getup.tilt_of(imu.average(60)[0])
    print(f"end pitch {p:+.1f} roll {r:+.1f}")

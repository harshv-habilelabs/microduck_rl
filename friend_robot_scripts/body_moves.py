"""Move the BODY over planted feet (feet never lift): sway left/right, forward/back, up/down, circle.
Uses gait.targets (same leg maths as the walk) from stand_pose_sym.json; soles stay flat.
Usage: body_moves.py [moves=sway,fb,updown,circle] [cycles=2] [period_s=2.0] [size=1.0]
IMU guard: if pitch/roll move > 8 deg from the start, it glides back to the stand pose and stops."""
import sys, time, json, math
sys.path.insert(0, '/home/radxa/robot_scripts')
import stand, gait
from st3215 import ST3215

MOVES = (sys.argv[1] if len(sys.argv) > 1 else "sway,fb,updown,circle").split(",")
CYC = int(sys.argv[2]) if len(sys.argv) > 2 else 2
PER = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
SIZE = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
SWAY, FB, DIP, W = 4.0 * SIZE, 12.0 * SIZE, 12.0 * SIZE, 60.0   # deg, mm, mm, hip width mm
STAND = {int(k): v for k, v in json.load(open('/home/radxa/robot_scripts/stand_pose_sym.json'))['pose'].items()}
geo = gait.load_settings()
axes = stand.need(stand.load(), 'imu', 'imu')
tilt = gait.Tilt(stand.MPU6050(4), axes, 0.3)


def pose(roll, x, lower):
    """roll deg (+ = body to its right), x mm (+ = body BACK: feet forward), lower mm (+ = body lower).
    gait 'up' mm + = that leg shorter."""
    dz = W / 2 * math.sin(math.radians(roll))
    g = gait.targets(STAND, geo, roll, {"left": (x, -dz + lower), "right": (x, dz + lower)},
                     {"left": 0, "right": 0})
    return {i: g[i] for i in STAND}


def shape(move, ph):
    """ph 0..1 within one cycle -> (roll, x, lower); the ease in/out ramp makes it start/end at 0"""
    s, c = math.sin(2 * math.pi * ph), math.cos(2 * math.pi * ph)
    if move == "sway":
        return SWAY * s, 0.0, 0.0
    if move == "fb":
        return 0.0, FB * s, 0.0
    if move == "updown":
        return 0.0, 0.0, DIP * (1 - c) / 2
    if move == "circle":
        return SWAY * s, FB * c, 0.0
    raise SystemExit(f"unknown move {move}")


for _ in range(40):
    tilt.update(); time.sleep(0.01)
p0, r0, _ = tilt.update()
print(f"start pitch {p0:+.1f} roll {r0:+.1f} | moves {MOVES} x{CYC}, {PER}s each, size {SIZE}", flush=True)
with ST3215('/dev/ttyS3') as b:
    stand.ramp(b, STAND, 1.0)                      # start exactly from the stand pose
    try:
        for mv in MOVES:
            pmin = pmax = p0; rmin = rmax = r0
            t0 = time.monotonic(); T = CYC * PER
            while (t := time.monotonic() - t0) < T:
                ramp = min(1.0, t / (PER / 2), (T - t) / (PER / 2))     # ease in / out
                roll, x, lower = shape(mv, (t / PER) % 1.0)
                b.sync_move(pose(roll * ramp, x * ramp, lower * ramp), speed=3000, acc=0)
                p, r, _ = tilt.update()
                pmin, pmax, rmin, rmax = min(pmin, p), max(pmax, p), min(rmin, r), max(rmax, r)
                if abs(p - p0) > 8 or abs(r - r0) > 8:
                    stand.ramp(b, STAND, 0.6)
                    raise SystemExit(f"STOPPED in {mv}: tilt {p:+.1f}/{r:+.1f} -> back to stand pose")
                time.sleep(0.02)
            b.sync_move(STAND, speed=1500, acc=0)
            print(f"  {mv:7s} done: pitch {pmin:+.1f}..{pmax:+.1f}  roll {rmin:+.1f}..{rmax:+.1f}", flush=True)
            time.sleep(0.5)
    finally:
        stand.ramp(b, STAND, 0.6)
p, r, _ = tilt.update()
print(f"done, standing: pitch {p:+.1f} roll {r:+.1f}", flush=True)

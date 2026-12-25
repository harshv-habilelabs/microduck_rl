"""Move ONLY servo 3 (left hip yaw) in a smooth sine around where it is now, print its readings live.
Usage: servo3_wave.py [amp_deg=8] [period_s=2] [seconds=20]
Prints 10x per second: time, goal count, present count (reading), error, load %, temp.
Ends by gliding back to the start count. Other servos are not touched (they keep holding)."""
import sys, time, math
sys.path.insert(0, '/home/radxa/robot_scripts')
from st3215 import ST3215

AMP = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0
PER = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
DUR = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0
SID = 3
STEPS = 4096 / 360
LO, HI = 1462 + 40, 2271 - 40          # measured stops of servo 3, kept 40 counts away

with ST3215('/dev/ttyS3') as b:
    c0 = b.position(SID)
    b.torque(SID, True)
    amp = AMP * STEPS
    print(f"servo 3 (left hip yaw): centre {c0}, +-{AMP} deg = +-{amp:.0f} counts, period {PER}s, {DUR}s", flush=True)
    print("   t(s)   goal  reading  error  load%  temp", flush=True)
    t0 = time.monotonic(); last = 0
    try:
        while (t := time.monotonic() - t0) < DUR:
            ramp = min(1.0, t / 1.0, (DUR - t) / 1.0)            # fade in/out over 1 s
            goal = round(max(LO, min(HI, c0 + ramp * amp * math.sin(2 * math.pi * t / PER))))
            b.move(SID, goal, speed=3000, acc=0)
            if t - last >= 0.1:
                last = t
                s = b.status(SID)
                if s:
                    ld = s['load'] & 1023; ld = -ld if s['load'] & 1024 else ld
                    print(f"{t:7.1f}  {goal:5d}  {s['pos']:6d}  {s['pos'] - goal:+5d}  {ld / 10:+5.1f}  {s['temp']}C", flush=True)
            time.sleep(0.02)
    finally:
        b.move(SID, c0, speed=500, acc=10)
        time.sleep(0.6)
        print(f"back at centre: reading {b.position(SID)} (start {c0})", flush=True)

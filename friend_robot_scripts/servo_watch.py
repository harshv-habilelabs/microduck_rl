"""Release ONE servo so you can turn it by hand, and show its count live with a direction bar.
Usage: servo_watch.py [sid=4] [seconds=60]    At the end it holds again (torque on) where you left it.
Ctrl+C ends early (also holds)."""
import sys, time
sys.path.insert(0, '/home/radxa/robot_scripts')
from st3215 import ST3215

SID = int(sys.argv[1]) if len(sys.argv) > 1 else 4
DUR = float(sys.argv[2]) if len(sys.argv) > 2 else 60.0
SPAN = 300          # bar full scale, counts

with ST3215('/dev/ttyS3') as b:
    c0 = b.position(SID)
    b.torque(SID, False)
    print(f"\n  SERVO {SID} is LIMP now - turn it by hand.   start count = {c0}\n", flush=True)
    last = c0
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < DUR:
            p = b.position(SID)
            if p is not None:
                d = p - last
                arrow = "UP   >>>" if d > 2 else "DOWN <<<" if d < -2 else "  still "
                off = max(-SPAN, min(SPAN, p - c0)); n = round(20 * off / SPAN)
                bar = (" " * 20 if n >= 0 else " " * (20 + n) + "#" * (-n)) + "|" + ("#" * n + " " * (20 - n) if n > 0 else " " * 20)
                print(f"  count {p:5d}   ({p - c0:+5d} from start)  {arrow}  [{bar}]", flush=True)
                last = p
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        p = b.position(SID) or c0
        b.move(SID, p, speed=500, acc=10)
        b.torque(SID, True)
        print(f"\n  time up - servo {SID} HOLDING again at count {p} (start was {c0})", flush=True)

"""Slow, clear direction check for ONE servo: count goes UP (hold), back, DOWN (hold), back. Shows only
the count, the direction and a bar.   Usage: servo_dir.py [sid=3] [counts=70] [rounds=2] [move_s=0.8] [hold_s=1.0]"""
import sys, time, math
sys.path.insert(0, '/home/radxa/robot_scripts')
from st3215 import ST3215

SID = int(sys.argv[1]) if len(sys.argv) > 1 else 3
D = int(sys.argv[2]) if len(sys.argv) > 2 else 70
ROUNDS = int(sys.argv[3]) if len(sys.argv) > 3 else 2
MV = float(sys.argv[4]) if len(sys.argv) > 4 else 0.8
HD = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0


def bar(pos, c0):
    off = max(-D, min(D, pos - c0))
    n = round(20 * off / D)
    left = " " * 20 if n >= 0 else " " * (20 + n) + "#" * (-n)
    right = "#" * n + " " * (20 - n) if n > 0 else " " * 20
    return f"[{left}|{right}]"


with ST3215('/dev/ttyS3') as b:
    c0 = b.position(SID)
    b.torque(SID, True)
    print(f"\n  SERVO {SID}   start count = {c0}\n", flush=True)

    def go(target, secs, label):
        start = b.position(SID) or c0
        n = max(2, int(secs * 20))
        for k in range(1, n + 1):
            f = 0.5 - 0.5 * math.cos(math.pi * k / n)
            b.move(SID, round(start + (target - start) * f), speed=4000, acc=0)
            if True:
                p = b.position(SID)
                if p is not None:
                    print(f"  {label:16s} count {p:5d}  {bar(p, c0)}", flush=True)
            time.sleep(0.05)

    try:
        for r in range(ROUNDS):
            go(c0 + D, MV, "COUNT UP   >>>")
            go(c0 + D, HD, "HOLD (higher)")
            go(c0, MV, "back to start")
            go(c0 - D, MV, "COUNT DOWN <<<")
            go(c0 - D, HD, "HOLD (lower)")
            go(c0, MV, "back to start")
    finally:
        b.move(SID, c0, speed=500, acc=10); time.sleep(0.5)
        print(f"\n  done, count {b.position(SID)} (start {c0})", flush=True)

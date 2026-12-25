"""Move head + neck to head_pose_centered.json and report positions/loads.
Usage: headpose.py [speed=1]  |  headpose.py readonly
  speed: 1 = slow/safe (neck 300 steps/s, head 120), 3 = fast, 5 = max allowed"""
import sys, time, json
sys.path.insert(0, '/home/radxa/robot_scripts')
from st3215 import ST3215
from scs0009 import SCS0009
P = json.load(open('/home/radxa/robot_scripts/head_pose_centered.json'))['pose']
P = {int(k): v for k, v in P.items()}
arg = sys.argv[1] if len(sys.argv) > 1 else '1'
move = arg != 'readonly'
k = 1.0 if not move else max(0.5, min(5.0, float(arg)))
with ST3215('/dev/ttyS3') as b, SCS0009('/dev/ttyS5') as h:
    if move:
        b.torque(15, True); b.move(15, P[15], speed=int(300 * k), acc=int(20 * k))
        for i in (14, 12, 13, 11):
            # 14 lifts the whole head: cap it at 180 (~53 deg/s) to keep its load low; others fast
            spd = min(int(120 * k), 180) if i == 14 else int(120 * k)
            h.torque(i, True); h.move(i, P[i], speed=spd)
        time.sleep(0.1)                        # no waiting: legs start right away
    names = {15: 'neck pitch', 14: 'head pitch', 12: 'head roll', 13: 'head yaw', 11: 'mouth'}
    for i in (15, 14, 12, 13, 11):
        s = b.status(i) if i == 15 else h.status(i)
        ld = s['load']
        if i == 15: ld = -(ld & 1023) if ld & 1024 else (ld & 1023)
        print(f"{i:2d} {names[i]:10s} pos {s['pos']:4d} target {P[i]:4d} load {ld/10:+5.1f}% temp {s['temp']} C")

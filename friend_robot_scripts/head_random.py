"""Random head + neck motion until stopped, then everything returns to the centre pose.
Usage: head_random.py      Stop: pkill -f head_random.py  (or Ctrl-C)
Each step moves the neck (15, +-5 deg) or one head axis: roll 12 +-10, pitch 14 +-8, yaw 13 +-15 deg.
Centre = head_pose_centered.json. Mouth (11) stays closed."""
import sys, time, json, random, signal
sys.path.insert(0, '/home/radxa/robot_scripts')
from st3215 import ST3215
from scs0009 import SCS0009
HD, ND = 1024 / 300, 4096 / 360
AMP = {12: 10, 14: 8, 13: 15}
NECK_AMP = 5
C = {int(k): v for k, v in json.load(open('/home/radxa/robot_scripts/head_pose_centered.json'))['pose'].items()}
run = True
def stop(*_):
    global run; run = False
signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
n = 0
with ST3215('/dev/ttyS3') as b, SCS0009('/dev/ttyS5') as h:
    b.torque(15, True)
    for i in (11, 12, 13, 14): h.torque(i, True)
    print("head + neck random", flush=True)
    while run:
        i = random.choice((15, 12, 13, 14, 12, 13))
        if i == 15:
            b.move(15, round(C[15] + random.uniform(-NECK_AMP, NECK_AMP) * ND), speed=random.randint(200, 400), acc=15)
        else:
            p = C[i] + random.uniform(-AMP[i], AMP[i]) * HD
            if i == 14: p = max(190, min(595, p))
            h.move(i, round(p), speed=random.randint(120, 260))
        n += 1
        end = time.monotonic() + random.uniform(0.5, 1.2)
        while run and time.monotonic() < end: time.sleep(0.05)
    for i in (12, 13, 14): h.move(i, C[i], speed=150)
    h.move(11, C[11], speed=150)
    b.move(15, C[15], speed=250, acc=15); time.sleep(1.0)
    print(f"stopped after {n} moves | back at centre:", {i: h.position(i) for i in (11, 12, 13, 14)},
          "15:", b.status(15)['pos'], flush=True)

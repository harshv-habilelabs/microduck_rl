"""Move the neck (servo 15) to random positions until stopped, then return to centre.
Usage: neck_random.py [amp_deg=5]      Stop: pkill -f neck_random.py  (or Ctrl-C)
Centre = head_pose_centered.json servo 15. Small amplitude: the robot is standing."""
import sys, time, json, random, signal
sys.path.insert(0, '/home/radxa/robot_scripts')
from st3215 import ST3215
ND = 4096 / 360
AMP = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
C15 = json.load(open('/home/radxa/robot_scripts/head_pose_centered.json'))['pose']['15']
run = True
def stop(*_):
    global run; run = False
signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
n = 0
with ST3215('/dev/ttyS3') as b:
    b.torque(15, True)
    print(f"neck random +-{AMP} deg around {C15}", flush=True)
    while run:
        t = round(C15 + random.uniform(-AMP, AMP) * ND)
        b.move(15, t, speed=random.randint(200, 400), acc=15)
        n += 1
        end = time.monotonic() + random.uniform(0.6, 1.4)
        while run and time.monotonic() < end: time.sleep(0.05)
    b.move(15, C15, speed=250, acc=15); time.sleep(1.0)
    print(f"stopped after {n} moves, neck back at {b.status(15)['pos']} (centre {C15})", flush=True)

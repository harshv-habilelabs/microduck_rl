"""Slowly into the saved standing pose (robot_pose.json legs), neck 15 + head to idle. Torque stays ON."""
import sys, time, json
sys.path.insert(0, '/home/radxa/robot_scripts')
import stand, getup
from st3215 import ST3215
from scs0009 import SCS0009
hp = json.load(open('/home/radxa/robot_scripts/head_pose.json'))
legs = {int(k): v for k, v in json.load(open('/home/radxa/robot_scripts/robot_pose.json'))['pose'].items()}
with ST3215('/dev/ttyS3') as b:
    target = dict(legs); target[15] = hp['servo_15']['ref']
    stand.ramp(b, target, 4.0)
with SCS0009('/dev/ttyS5') as h:
    for i, ref in hp['ref'].items():
        h.move(int(i), ref, speed=150); h.torque(int(i), True)
time.sleep(1.5)
print('IMU', getup.describe(stand.MPU6050(4).average(150)[0]))
with ST3215('/dev/ttyS3') as b:
    print({i: (stand.read_pos(b, i), b.read(i, 40, 1)[0]) for i in list(range(1, 11)) + [15]})
with SCS0009('/dev/ttyS5') as h:
    print({i: h.position(i) for i in (11, 12, 13, 14)})

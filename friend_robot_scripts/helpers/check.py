import sys; sys.path.insert(0, '/home/radxa/robot_scripts')
import stand, getup
from st3215 import ST3215
from scs0009 import SCS0009
with ST3215('/dev/ttyS3') as b:
    for i in list(range(1,11))+[15]:
        s = b.status(i); print('leg' if i<=10 else 'neck', i, s if s else 'NO ANSWER')
with SCS0009('/dev/ttyS5') as h:
    for i in (11,12,13,14):
        s = h.status(i); print('head', i, s if s else 'NO ANSWER')
try:
    a = stand.MPU6050(4).average(100)[0]; print('IMU', getup.describe(a), a)
except Exception as e: print('IMU fail', e)
with ST3215('/dev/ttyS3') as b:
    print('torque', {i: (b.read(i, 40, 1) or ['?'])[0] for i in list(range(1, 11)) + [15]})

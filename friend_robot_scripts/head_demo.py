"""Head demo: nod, shake, tilt, mouth, neck bow; back to idle. Directions from head_pose.json stab signs."""
import sys, json, time
sys.path.insert(0, '/home/radxa/robot_scripts')
import stand
from st3215 import ST3215
from scs0009 import SCS0009
d = json.load(open('/home/radxa/robot_scripts/head_pose.json'))
ref = {int(k): v for k, v in d['ref'].items()}; r15 = d['servo_15']['ref']
sg = {int(k): v for k, v in d['stab']['sign'].items()}
D = 1024 / 300
def at(sid, deg):   # deg in "nose up / to robot's left" convention
    p = ref[sid] + sg[sid] * deg * D
    return round(max(190, min(595, p)) if sid == 14 else p)
peak = {}
def note(h):
    for i in (11, 12, 13, 14):
        s = h.status(i)
        if s: peak[i] = max(peak.get(i, 0), abs(s['load']) / 10)
with ST3215('/dev/ttyS3') as b, SCS0009('/dev/ttyS5') as h:
    for i in ref: h.move(i, ref[i], speed=150); h.torque(i, True)
    time.sleep(0.8)
    print('nod', flush=True)
    for _ in range(3):
        h.move(14, at(14, -8), speed=400); time.sleep(0.35); note(h)
        h.move(14, at(14, +8), speed=400); time.sleep(0.35); note(h)
    h.move(14, ref[14], speed=300); time.sleep(0.6)
    print('shake', flush=True)
    for _ in range(3):
        h.move(13, at(13, +20), speed=600); time.sleep(0.35); note(h)
        h.move(13, at(13, -20), speed=600); time.sleep(0.35); note(h)
    h.move(13, ref[13], speed=400); time.sleep(0.6)
    print('tilt', flush=True)
    h.move(12, at(12, +10), speed=250); time.sleep(1.0); note(h)
    h.move(12, at(12, -10), speed=250); time.sleep(1.2); note(h)
    h.move(12, ref[12], speed=250); time.sleep(0.8)
    print('mouth', flush=True)
    for _ in range(4):
        h.move(11, 172, speed=500); time.sleep(0.3); note(h)
        h.move(11, 202, speed=500); time.sleep(0.3); note(h)
    print('neck bow', flush=True)
    b.move(15, r15 + sg[15] * round(-6 * 4096 / 360), speed=300, acc=20); time.sleep(1.2)
    l15 = b.status(15)
    b.move(15, r15, speed=300, acc=20); time.sleep(1.2)
    for i in ref: h.move(i, ref[i], speed=150)
    time.sleep(0.8)
    print('back at idle:', {i: h.position(i) for i in ref}, '15:', stand.read_pos(b, 15))
    print('peak loads %:', peak, ' 15 temp', l15['temp'] if l15 else '?')

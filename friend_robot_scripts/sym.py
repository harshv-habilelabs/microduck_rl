"""Ramp legs to stand_pose_sym.json, then report per-leg loads and IMU tilt (same angles as stand_ref).
Usage: sym.py [seconds=0.8]   |   sym.py readonly"""
import sys, time, json, math
sys.path.insert(0, '/home/radxa/robot_scripts')
import stand
from st3215 import ST3215
P = '/home/radxa/robot_scripts/stand_pose_sym.json'
pose = {int(k): v for k, v in json.load(open(P))['pose'].items()}
cfg = stand.load()
def lp(s):
    v = s['load'] & 1023; return (-v if s['load'] & 1024 else v) / 10
with ST3215('/dev/ttyS3') as b:
    arg = sys.argv[1] if len(sys.argv) > 1 else '0.8'
    if arg != 'readonly':
        secs = max(0.5, float(arg))                    # never faster than 0.5 s
        start = stand.hold_here(b, list(pose))         # smooth cosine ramp, servo speed cap 4000 steps/s
        n = max(1, int(secs * 50))
        for k in range(1, n + 1):
            f = 0.5 - 0.5 * math.cos(math.pi * k / n)
            b.sync_move({i: round(start[i] + (pose[i] - start[i]) * f) for i in pose}, speed=4000, acc=0)
            time.sleep(0.02)
        time.sleep(0.5)
    acc = {i: [] for i in pose}; pos = {}
    for _ in range(8):
        for i in pose:
            s = b.status(i)
            if s: acc[i].append(lp(s)); pos[i] = s['pos']
        time.sleep(0.05)
imu = stand.MPU6050(); a, _ = imu.average(100)
up, fwd = cfg['imu']['up'], cfg['imu']['fwd']; side = stand.cross(up, fwd); u = stand.dot(a, up)
pitch = math.degrees(math.atan2(stand.dot(a, fwd), u)); roll = math.degrees(math.atan2(stand.dot(a, side), u))
names = {1:'hip roll',5:'hip roll',3:'hip yaw',4:'hip yaw',7:'hip pitch',9:'hip pitch',6:'knee',2:'knee',10:'ankle',8:'ankle'}
tot = {'R': 0, 'L': 0}
for r, l in ((1,5),(4,3),(7,9),(6,2),(10,8)):
    ar = sum(acc[r])/len(acc[r]); al = sum(acc[l])/len(acc[l]); tot['R'] += abs(ar); tot['L'] += abs(al)
    print(f"{names[r]:9s} R{r:<2d} pos {pos[r]} (tgt {pose[r]}) load {ar:+5.1f}% | L{l:<2d} pos {pos[l]} (tgt {pose[l]}) load {al:+5.1f}%")
print(f"total |load| R {tot['R']:.1f}%  L {tot['L']:.1f}%")
print(f"IMU pitch {pitch:+.1f} roll {roll:+.1f}  (old stand ref -7.6 / +5.1)")

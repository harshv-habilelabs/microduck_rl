"""Usage: feet_go.py LEFT_X RIGHT_X [hip_bend]  foot x in mm (+ = foot forward; com 14 = -14). Torque stays ON."""
import sys, time
sys.path.insert(0, '/home/radxa/robot_scripts')
import gait, stand, getup
from st3215 import ST3215
lx, rx = float(sys.argv[1]), float(sys.argv[2]); LU = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0; RU = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
hb = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
pose = stand.target_pose(stand.load()); pose.pop(11, None); pose.pop(15, None)
geo = gait.load_settings(); imu = stand.MPU6050(4)
def load_of(bot, i):
    d = bot.read(i, 60, 2)
    if not d: return None
    r = d[0] | d[1] << 8
    return (-(r & 1023) if r & 1024 else (r & 1023)) / 10
tgt = gait.targets(pose, geo, 0, {"left": (lx, LU), "right": (rx, RU)}, {"left": 0, "right": 0}, hip_bend=hb)
with ST3215('/dev/ttyS3') as bot:
    stand.ramp(bot, tgt, 1.5); time.sleep(1.0)
    p, r = getup.tilt_of(imu.average(80)[0])
    L = " ".join(f"{i}:{load_of(bot, i):+.0f}" for i in sorted(pose))
    print(f"left x {lx:g} right x {rx:g} hip_bend {hb:g} up L{LU:g} R{RU:g}: pitch {p:+5.1f} roll {r:+5.1f} | {L}")
    print("targets", {i: tgt[i] for i in sorted(tgt)})

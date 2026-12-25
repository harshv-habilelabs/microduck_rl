"""Move slowly into the walking stance and hold it (torque stays on). No walking.
Usage: python3 /tmp/standpose.py [com_mm]   (default 6, same as forward.sh)"""
import sys
sys.path.insert(0, "/home/radxa/robot_scripts")
import gait, stand
from st3215 import ST3215

com = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
pose = stand.target_pose(stand.load())
with ST3215("/dev/ttyS3") as bot:
    if 11 in pose and not any(bot.ping(11) for _ in range(3)):
        pose.pop(11)
    stand.ramp(bot, gait.standing(pose, gait.load_settings(), com), 4.0)
print(f"Standing pose (com {com} mm) reached; torque left ON.")

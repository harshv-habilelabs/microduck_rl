"""Save where the legs are now (torque on or off) as the next get-up key pose.
Usage: python3 /tmp/savepose.py NAME      Moves nothing."""
import sys
sys.path.insert(0, "/home/radxa/robot_scripts")
import getup
import stand
from st3215 import ST3215

name = sys.argv[1] if len(sys.argv) > 1 else None
ids = getup.leg_ids()
poses = getup.load_poses()
with ST3215("/dev/ttyS3") as bot:
    servos = {str(i): stand.read_pos(bot, i) for i in ids}
missing = [i for i, v in servos.items() if v is None]
if missing:
    raise SystemExit(f"No position from servos {missing}; nothing saved.")
accel = getup.read_imu(4)
poses.append({"name": name or f"pose {len(poses)}", "servos": servos, "accel": accel})
getup.save_poses(poses)
sp = stand.target_pose(stand.load())
print(f"Saved key pose {len(poses) - 1} ({poses[-1]['name']}): {getup.describe(accel)}")
print("  degrees from standing: " + "  ".join(
    f"{i}:{(servos[str(i)] - sp[i]) / stand.STEPS_PER_DEG:+.0f}" for i in ids))

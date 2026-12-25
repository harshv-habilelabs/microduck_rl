"""Move named servos by some degrees from where they are now, slowly; torque stays on.
Usage: python3 /tmp/jog.py 7:+10,9:-10 [seconds]   (raw servo direction, degrees)
Prints each servo's position (degrees from the standing pose), load and miss after."""
import sys
import time
sys.path.insert(0, "/home/radxa/robot_scripts")
import stand
from st3215 import ST3215

MAX_DEG = 90                     # never jog one servo further than this in one call
moves = {}
for part in sys.argv[1].split(","):
    sid, deg = part.split(":")
    sid, deg = int(sid), float(deg)
    if abs(deg) > MAX_DEG:
        raise SystemExit(f"servo {sid}: {deg} deg is more than {MAX_DEG} in one go. Nothing moved.")
    moves[sid] = deg
seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
sp = stand.target_pose(stand.load())
ids = sorted(sp)
with ST3215("/dev/ttyS3") as bot:
    now = stand.hold_here(bot, ids)
    goal = dict(now)
    for sid, deg in moves.items():
        goal[sid] = int(max(0, min(4095, round(now[sid] + deg * stand.STEPS_PER_DEG))))
    stand.ramp(bot, goal, seconds)
    time.sleep(0.3)
    for sid in moves:
        s = bot.status(sid)
        if not s:
            print(f"servo {sid}: no reply")
            continue
        raw = s["load"]
        load = -(raw - 1024) if raw >= 1024 else raw
        print(f"servo {sid}: moved {moves[sid]:+g} deg -> {(s['pos'] - sp[sid]) / stand.STEPS_PER_DEG:+.0f}"
              f" from standing, load {load / 10:+.0f}%, miss {(goal[sid] - s['pos']) / stand.STEPS_PER_DEG:+.0f} deg,"
              f" {s['temp']} C")
print("Torque left ON.")

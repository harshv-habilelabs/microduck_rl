"""Smooth, organic random head motion (roll 12, yaw 13, pitch 14). Neck 15 and mouth stay still.
Usage: head_smooth.py [seconds=60] [speed=2]  (default 2 = user-approved speed; 1 = slower original)     Stop early: pkill -f '[h]ead_smooth'  (or Ctrl-C)
Streams targets at 50 Hz along minimum-jerk curves (gentle start + stop). Each 'glance' picks a
new gaze: yaw leads, pitch follows ~0.08 s later, roll (curious tilt) ~0.15 s later. Between
glances it holds with a tiny slow drift so it never freezes dead. Ends gliding back to centre."""
import sys, time, json, math, random, signal
sys.path.insert(0, '/home/radxa/robot_scripts')
from scs0009 import SCS0009

HD = 1024 / 300                       # steps per degree (SCS0009)
C = {int(k): v for k, v in json.load(open('/home/radxa/robot_scripts/head_pose_centered.json'))['pose'].items()}
# safe ranges in degrees from centre
RANGE = {13: (-22, 22), 14: (-12, 14), 12: (-10, 10)}
CLAMP = {14: (190, 595), 12: (300, 445), 13: (180, 990)}
LAG = {13: 0.0, 14: 0.08, 12: 0.15}  # scaled by speed below
DT = 0.02
total = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0
SPD = max(0.5, min(3.0, float(sys.argv[2]))) if len(sys.argv) > 2 else 2.0  # default x2 (user liked it 2026-12-22)

run = True
def stop(*_):
    global run; run = False
signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)

def mj(s):                             # minimum-jerk easing 0..1
    s = min(1.0, max(0.0, s)); return s * s * s * (10 - 15 * s + 6 * s * s)

class Axis:
    def __init__(self, i):
        self.i = i; self.a = self.b = 0.0; self.t0 = 0.0; self.T = 1.0
    def go(self, target, now, T):
        self.a = self.at(now); self.b = target; self.t0 = now + LAG[self.i]; self.T = T
    def at(self, now):
        return self.a + (self.b - self.a) * mj((now - self.t0) / self.T)

def steps(i, deg):
    lo, hi = CLAMP[i]; return round(max(lo, min(hi, C[i] + deg * HD)))

LAG = {i: v / SPD for i, v in LAG.items()}
ax = {i: Axis(i) for i in (13, 14, 12)}
n = 0
with SCS0009('/dev/ttyS5') as h:
    for i in (12, 13, 14): h.torque(i, True)
    t_start = time.monotonic()
    next_glance = t_start + 0.3
    nxt = t_start
    print(f"smooth head motion for {total:.0f} s, speed x{SPD}", flush=True)
    while run and time.monotonic() - t_start < total:
        now = time.monotonic()
        if now >= next_glance:
            yaw = random.uniform(*RANGE[13])
            # small glances sometimes, big ones sometimes
            if random.random() < 0.35: yaw = ax[13].b + random.uniform(-8, 8)
            yaw = max(RANGE[13][0], min(RANGE[13][1], yaw))
            pitch = random.uniform(*RANGE[14])
            roll = random.uniform(*RANGE[12]) * random.choice((0.3, 0.6, 1.0))
            dist = max(abs(yaw - ax[13].b), abs(pitch - ax[14].b) * 1.3, abs(roll - ax[12].b) * 1.5)
            T = max(0.6, min(2.2, 0.45 + dist / 22 + random.uniform(-0.1, 0.3))) / SPD
            for i, v in ((13, yaw), (14, pitch), (12, roll)): ax[i].go(v, now, T)
            next_glance = now + T + 0.1 + random.uniform(0.3, 1.6) / SPD    # hold before next glance
            n += 1
        # tiny slow drift so holds look alive
        drift = {13: 0.6 * math.sin(now * 0.9), 14: 0.5 * math.sin(now * 0.7 + 1), 12: 0.4 * math.sin(now * 0.5 + 2)}
        h.sync_move({i: steps(i, ax[i].at(now) + drift[i]) for i in ax}, speed=0)
        nxt += DT
        time.sleep(max(0.0, nxt - time.monotonic()))
    # glide home
    now = time.monotonic()
    for i in ax: ax[i].go(0.0, now - LAG[i], 1.2)
    end = now + 1.3
    while time.monotonic() < end:
        now = time.monotonic()
        h.sync_move({i: steps(i, ax[i].at(now)) for i in ax}, speed=0)
        time.sleep(DT)
    h.sync_move({i: C[i] for i in ax}, speed=0); time.sleep(0.3)
    print(f"done: {n} glances | back at centre:", {i: h.position(i) for i in (12, 13, 14)},
          "loads:", {i: (h.status(i) or {}).get('load', 0) / 10 for i in (12, 13, 14)}, flush=True)

"""Talk with mouth (servo 11) AND lively random head gestures while speaking.
Usage: talk_head.py file.wav [--builtin]
  Default = Bluetooth mini speaker at the bt_audio.py volume. --builtin = built-in I2S speaker (no volume control).
Gestures (only while the voice is loud enough): head roll 12 (+-8 deg), head pitch 14 (+-6 deg),
head yaw 13 (+-10 deg), small neck 15 nods (+-4 deg). Centre = head_pose_centered.json.
Everything returns to the centre pose at the end."""
import sys, wave, struct, math, subprocess, time, json, random
sys.path.insert(0, '/home/radxa/robot_scripts')
from scs0009 import SCS0009
from st3215 import ST3215
import bt_audio
CLOSED, OPEN = 202, 170
HD = 1024 / 300            # SCS0009 units per degree (head 11-14)
ND = 4096 / 360            # ST3215 units per degree (neck 15)
C = {int(k): v for k, v in json.load(open('/home/radxa/robot_scripts/head_pose_centered.json'))['pose'].items()}
AMP = {12: 8, 14: 6, 13: 10}   # degrees of random motion around the centre
NECK_AMP = 4

f = sys.argv[1]
w = wave.open(f); sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
x = struct.unpack("<%dh" % (n * ch), w.readframes(n))[::ch]
hop = sr // 50                                   # 20 ms frames
env = [math.sqrt(sum(v * v for v in x[i:i + hop]) / hop) for i in range(0, len(x), hop)]
pk = sorted(env)[int(len(env) * 0.95)] or 1
lvl, out = 0.0, []
for e in env:                                    # fast open, slower close
    t = min(1.0, e / pk)
    t = 0.0 if t < 0.12 else t
    lvl += (0.6 if t > lvl else 0.35) * (t - lvl)
    out.append(lvl)

def head_target(i):
    p = C[i] + random.uniform(-AMP[i], AMP[i]) * HD
    if i == 14: p = max(190, min(595, p))
    return round(p)

with ST3215('/dev/ttyS3') as b, SCS0009('/dev/ttyS5') as h:
    for i in (11, 12, 13, 14): h.torque(i, True)
    b.torque(15, True)
    p, delay, name = bt_audio.play(f, '--builtin' in sys.argv)
    time.sleep(delay)
    print("output:", name, flush=True)
    t0 = time.monotonic()
    next_head, next_neck, gestures = 0.3, 1.0, 0
    for k, l in enumerate(out):
        now = (k + 1) * 0.02
        h.move(11, round(CLOSED - l * (CLOSED - OPEN)), speed=0)
        talking = max(out[max(0, k - 15):k + 1]) > 0.2       # voice in the last 0.3 s
        if now >= next_head:
            if talking:                                       # one random gesture axis at a time
                i = random.choice((12, 12, 14, 13))           # roll most often
                h.move(i, head_target(i), speed=random.randint(150, 260))
                gestures += 1
            next_head = now + random.uniform(0.5, 1.1)
        if now >= next_neck:
            if talking:
                b.move(15, round(C[15] + random.uniform(-NECK_AMP, NECK_AMP) * ND), speed=250, acc=15)
            next_neck = now + random.uniform(1.5, 2.5)
        d = t0 + now - time.monotonic()
        if d > 0: time.sleep(d)
    p.wait()
    h.move(11, CLOSED, speed=200)
    for i in (12, 13, 14): h.move(i, C[i], speed=150)
    b.move(15, C[15], speed=250, acc=15)
    time.sleep(1.0)
    print("done | gestures", gestures, "| back at centre:",
          {i: h.position(i) for i in (11, 12, 13, 14)}, "15:", b.status(15)['pos'])

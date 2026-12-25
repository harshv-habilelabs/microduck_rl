"""Play a wav on the robot speaker and move the mouth (servo 11) with the loudness.
Usage: talk.py file.wav   (closed 202, open 170)
Default = Bluetooth mini speaker at the bt_audio.py volume; --builtin = built-in I2S speaker (no volume control)."""
import sys, wave, struct, math, subprocess, time
sys.path.insert(0, '/home/radxa/robot_scripts')
from scs0009 import SCS0009
import bt_audio
CLOSED, OPEN = 202, 170
f = sys.argv[1]
w = wave.open(f); sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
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
with SCS0009('/dev/ttyS5') as h:
    h.torque(11, True)
    p, delay, name = bt_audio.play(f, '--builtin' in sys.argv)
    time.sleep(delay)
    print("output:", name)
    t0 = time.monotonic()
    for k, l in enumerate(out):
        h.move(11, round(CLOSED - l * (CLOSED - OPEN)), speed=0)
        d = t0 + (k + 1) * 0.02 - time.monotonic()
        if d > 0: time.sleep(d)
    p.wait()
    h.move(11, CLOSED, speed=200); time.sleep(0.3)
    print("done, mouth closed:", h.position(11), "| frames", len(out), "| open time %.0f%%" % (100 * sum(1 for l in out if l > 0.2) / len(out)))

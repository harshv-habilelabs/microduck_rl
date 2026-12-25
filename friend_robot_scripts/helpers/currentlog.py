"""Walk with gait.py and log each servo's current, voltage and load.

Usage (from ~/robot_scripts):  python3 helpers/currentlog.py 8     (8 cycles, same as forward.sh 8)
gait.py is not changed: this only widens the one position read per tick that
gait.py --log already makes, so it also returns current (6.5 mA per unit).
Writes current_log.csv and prints a per-servo summary.
"""
import sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import st3215, gait

samples = []          # (t, sid, mA, volt, load%)
T0 = time.monotonic()

def position(self, sid):
    d = self.read(sid, 56, 15)
    if not d or len(d) < 15:
        return None
    raw = d[13] | d[14] << 8
    lv = d[4] | d[5] << 8
    load = (-(lv & 0x3FF) if lv & 0x400 else (lv & 0x3FF)) / 10.0   # bit 10 = direction
    samples.append((time.monotonic() - T0, sid, (raw & 0x7FFF) * 6.5, d[6] / 10.0, load))
    return d[0] | d[1] << 8

st3215.ST3215.position = position

cycles = sys.argv[1] if len(sys.argv) > 1 else "8"
out = HERE / "current_log.csv"
sys.argv = ["gait.py", "run", "--port", "/dev/ttyS3", "--com", "6", "--freq", "2.0",
            "--stride", "30", "--hold", "2.0", "--cycles", cycles, "--go", "--keep-torque",
            "--log", "/tmp/gait_log.csv"]
try:
    gait.main()
finally:
    with open(out, "w") as f:
        f.write("t,servo,current_mA,volt,load_pct\n")
        for s in samples:
            f.write("%.3f,%d,%.0f,%.1f,%.1f\n" % s)
    names = {1: "R hip roll", 2: "L knee", 3: "L hip yaw", 4: "R hip yaw", 5: "L hip roll",
             6: "R knee", 7: "R hip pitch", 8: "L ankle", 9: "L hip pitch", 10: "R ankle"}
    # only the walking part: the dense stretch of samples
    walk = samples
    if len(samples) > 50:
        ts = [s[0] for s in samples]
        gap = max(range(1, len(ts)), key=lambda i: ts[i] - ts[i - 1])   # pause before the walk
        walk = samples[gap:]
    print("\nCurrent while walking (%d samples, %.1f s):" % (len(walk), walk[-1][0] - walk[0][0] if walk else 0))
    print("servo  joint         avg mA  peak mA  min V   avg|load|%  peak|load|%")
    total = 0
    for sid in range(1, 11):
        r = [s for s in walk if s[1] == sid]
        if not r:
            print("%5d  %-12s  no samples" % (sid, names[sid])); continue
        avg = sum(s[2] for s in r) / len(r); total += avg
        print("%5d  %-12s  %6.0f  %7.0f  %5.1f   %5.1f" % (sid, names[sid], avg, max(s[2] for s in r),
              min(s[3] for s in r), sum(abs(s[4]) for s in r) / len(r)), "  %5.1f" % max(abs(s[4]) for s in r))
    print("Sum of averages: %.0f mA (about %.1f W at 12 V)" % (total, total * 12 / 1000))
    print("Saved %s" % out)

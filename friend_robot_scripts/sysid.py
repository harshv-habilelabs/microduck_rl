"""Servo step-response test (robot held in the AIR). For each leg servo: from the stand pose,
step +5 deg, back, -5 deg, back (x2), at the walking gait's speed settings (6800 steps/s, acc 0).
Samples position as fast as the bus allows. Saves servo_step_response.csv + prints a summary.
Usage: sysid.py [ids...]"""
import sys, time, json, math, csv
sys.path.insert(0, '/home/radxa/robot_scripts')
import stand
from st3215 import ST3215
D = 4096 / 360
pose = {int(k): v for k, v in json.load(open('/home/radxa/robot_scripts/stand_pose_sym.json'))['pose'].items()}
ids = [int(x) for x in sys.argv[1:]] or [1, 5, 4, 3, 7, 9, 6, 2, 10, 8]
OUT = '/home/radxa/robot_scripts/servo_step_response.csv'
rows, summary = [], {}
with ST3215('/dev/ttyS3') as b:
    stand.ramp(b, pose, 1.0); time.sleep(0.5)
    for sid in ids:
        base = pose[sid]; res = []
        for rep in range(2):
            for amp in (+5, 0, -5, 0):
                tgt = round(base + amp * D)
                p0 = b.position(sid)
                t0 = time.monotonic(); b.move(sid, tgt, speed=6800, acc=0)
                tr = []
                while (t := time.monotonic() - t0) < 0.35:
                    p = b.position(sid)
                    if p is not None:
                        tr.append((t, p)); rows.append((sid, rep, amp, round(t, 4), tgt, p))
                step = tgt - p0
                if abs(step) < 20 or len(tr) < 5: continue
                rel = [(t, (p - p0) / step) for t, p in tr]          # 0 -> 1
                dead = next((t for t, f in rel if f > 0.05), float('nan'))
                t10 = next((t for t, f in rel if f > 0.1), float('nan'))
                t90 = next((t for t, f in rel if f > 0.9), float('nan'))
                over = max(f for _, f in rel) - 1
                final = sum(f for t, f in rel if t > 0.25) / max(1, sum(1 for t, f in rel if t > 0.25))
                settle = next((t for i, (t, f) in enumerate(rel) if all(abs(g - final) < 0.1 for _, g in rel[i:])), float('nan'))
                res.append(dict(dead=dead, rise=t90 - t10, over=over * abs(step) / D,
                                err=(1 - final) * abs(step) / D, settle=settle, n=len(tr)))
        if res:
            avg = {k: sum(r[k] for r in res if not math.isnan(r[k])) / max(1, sum(1 for r in res if not math.isnan(r[k]))) for k in res[0]}
            summary[sid] = avg
            print(f"servo {sid:2d}: delay {avg['dead']*1000:4.0f} ms  rise(10-90%) {avg['rise']*1000:4.0f} ms  "
                  f"overshoot {avg['over']:+.2f} deg  final err {avg['err']:+.2f} deg  settle {avg['settle']*1000:4.0f} ms  "
                  f"(sample every {350/avg['n']:.0f} ms)", flush=True)
        b.move(sid, base, speed=2000, acc=0); time.sleep(0.2)
with open(OUT, 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['servo', 'rep', 'step_deg', 't_s', 'target', 'pos']); w.writerows(rows)
json.dump(summary, open(OUT.replace('.csv', '_summary.json'), 'w'), indent=1)
print('saved', OUT)

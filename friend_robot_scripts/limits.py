"""Find mechanical limits of one ST3215 servo, gently, robot held in the air.
Usage: limits.py SID [max_deg=120]
Sweeps + then -, ~10 deg/s. Stops a direction when: load > 20 %, servo lags target
(blocked), or /tmp/limit_stop exists (user STOP). Backs off 3 deg, never pushes.
Other leg servos hold their current position. Results -> joint_limits.json."""
import sys, time, json, os
sys.path.insert(0, '/home/radxa/robot_scripts')
from st3215 import ST3215
SID = int(sys.argv[1]); MAXDEG = float(sys.argv[2]) if len(sys.argv) > 2 else 120
STOP = '/tmp/limit_stop'; SPD = 4096 / 360            # steps per deg
STEP, DT = 5, 0.04                                    # 5 steps / 40 ms ~ 11 deg/s
LOAD_MAX, LAG_MAX, BACK = 20.0, 45, int(3 * SPD)
OUT = '/home/radxa/robot_scripts/joint_limits.json'

def load_pct(s):
    v = s['load'] & 1023
    return (-v if s['load'] & 1024 else v) / 10

with ST3215('/dev/ttyS3') as b:
    for i in list(range(1, 11)) + [15]:              # hold everything where it is
        p = b.position(i)
        if p is not None:
            b.move(i, p, speed=200, acc=20); b.torque(i, True)
    start = b.position(SID); res = {'start': start}
    print(f'servo {SID} start {start}', flush=True)
    for d in (+1, -1):
        if os.path.exists(STOP): os.remove(STOP)
        tgt, why, last = start, 'max range', start
        while abs(tgt - start) < MAXDEG * SPD:
            tgt += d * STEP
            b.move(SID, tgt, speed=600, acc=50)
            time.sleep(DT)
            s = b.status(SID)
            if not s: continue
            last, ld = s['pos'], load_pct(s)
            if os.path.exists(STOP): why = 'USER STOP'; break
            if abs(ld) > LOAD_MAX: why = f'load {ld:.0f}%'; break
            if abs(tgt - last) > LAG_MAX: why = f'blocked (lag {abs(tgt-last)})'; break
        b.move(SID, last - d * BACK, speed=300, acc=30)  # back off, do not push
        time.sleep(0.5)
        key = 'plus' if d > 0 else 'minus'
        res[key] = last; res[key + '_why'] = why
        print(f'  {"+" if d>0 else "-"} limit {last} ({(last-start)/SPD:+.0f} deg from start): {why}', flush=True)
        b.move(SID, start, speed=300, acc=30)
        t0 = time.time()
        while time.time() - t0 < 6 and abs((b.position(SID) or start) - start) > 15: time.sleep(0.05)
    if os.path.exists(STOP): os.remove(STOP)
    print(f'  back at start {b.position(SID)}', flush=True)
db = json.load(open(OUT)) if os.path.exists(OUT) else {}
db[str(SID)] = res; json.dump(db, open(OUT, 'w'), indent=1)

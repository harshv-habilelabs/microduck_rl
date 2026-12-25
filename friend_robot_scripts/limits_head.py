"""Find mechanical limits of one HEAD servo (SCS0009 on /dev/ttyS5: 11 mouth, 12 roll, 13 yaw, 14 pitch).
Usage: limits_head.py SID [max_deg=140] [lag_steps=12]
Sweeps + then -, ~10 deg/s. Stops a direction when: servo lags target (blocked),
load > 30 %, or /tmp/limit_stop exists (user STOP). Backs off 3 deg, never pushes.
Other head servos hold where they are. Results -> joint_limits.json (same file as legs).
For the neck servo 15 (STS3215 on ttyS3) use limits.py 15 instead."""
import sys, time, json, os
sys.path.insert(0, '/home/radxa/robot_scripts')
from scs0009 import SCS0009
SID = int(sys.argv[1]); MAXDEG = float(sys.argv[2]) if len(sys.argv) > 2 else 140
assert SID in (11, 12, 13, 14), "head servos are 11-14"
STOP = '/tmp/limit_stop'; SPD = 1024 / 300            # steps per deg
STEP, DT = 1, 0.03                                    # 1 step / 30 ms ~ 10 deg/s
LOAD_MAX, BACK = 30.0, round(3 * SPD)
LAG_MAX = int(sys.argv[3]) if len(sys.argv) > 3 else 12   # steps behind target = blocked
OUT = '/home/radxa/robot_scripts/joint_limits.json'

with SCS0009('/dev/ttyS5') as h:
    for i in (11, 12, 13, 14):                        # hold everything where it is
        p = h.position(i)
        if p is not None:
            h.move(i, p, speed=150); h.torque(i, True)
    time.sleep(0.3)
    start = h.position(SID); res = {'start': start}
    print(f'servo {SID} start {start}', flush=True)
    for d in (+1, -1):
        if os.path.exists(STOP): os.remove(STOP)
        tgt, why, last = start, 'max range', start
        while abs(tgt - start) < MAXDEG * SPD and 0 < tgt + d < 1023:
            tgt += d * STEP
            h.move(SID, tgt, speed=0)
            time.sleep(DT)
            s = h.status(SID)
            if not s: continue
            last, ld = s['pos'], s['load'] / 10
            if os.path.exists(STOP): why = 'USER STOP'; break
            if abs(ld) > LOAD_MAX: why = f'load {ld:.0f}%'; break
            if abs(tgt - last) > LAG_MAX: why = f'blocked (lag {abs(tgt-last)})'; break
        if why == 'max range' and not (0 < tgt + d < 1023): why = 'end of servo range'
        h.move(SID, last - d * BACK, speed=150)           # back off, do not push
        time.sleep(0.5)
        key = 'plus' if d > 0 else 'minus'
        res[key] = last; res[key + '_why'] = why
        print(f'  {"+" if d>0 else "-"} limit {last} ({(last-start)/SPD:+.0f} deg from start): {why}', flush=True)
        h.move(SID, start, speed=150)
        t0 = time.time()
        while time.time() - t0 < 5 and abs((h.position(SID) or start) - start) > 4: time.sleep(0.05)
    if os.path.exists(STOP): os.remove(STOP)
    print(f'  back at start {h.position(SID)}', flush=True)
db = json.load(open(OUT)) if os.path.exists(OUT) else {}
db[str(SID)] = res; json.dump(db, open(OUT, 'w'), indent=1)

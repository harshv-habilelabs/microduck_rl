"""Standing probe v2. Robot standing on the table, torque on, no other program driving.
Ramps slowly to HOME from wherever it is, then: slow squats, squat sines (servo response under
load), front/back ankle leans, side hip-roll leans. Logs IMU + every leg servo (cmd vs measured).
Aborts to HOME if tilt changes > 12 deg from the start or body rotation > 1.5 rad/s."""
import sys, time, json, math, csv
sys.path.insert(0, '/home/radxa/microduck_robot_harness')
import numpy as np
from st3215 import ST3215
from robot_io_hw import MPU6050
from harness import ImuFrame, pitch_roll_deg
D = '/home/radxa/microduck_robot_harness/'
m = json.load(open(D + 'robot_map.json')); c = json.load(open(D + 'policy_constants.json'))
names = c['joint_names']; H = np.array(c['home_rad']); J = {j['name']: j for j in m['joints']}
st = ST3215(m['ports']['st']); st.ser.flush = lambda: None
imu = MPU6050(m['imu']['i2c_bus'], m['imu']['address']); fr = ImuFrame(m['imu']['up'], m['imu']['fwd'], m['imu'].get('level_accel'))
legs = [n for n in names if J[n]['servo'] == 'st3215']  # all ST3215: legs AND neck_pitch (neck must stay powered)
HEAD = [n for n in names if J[n]['servo'] == 'scs0009']
def hold_head():
    """Power the head servos and send them slowly to HOME (servo-side speed limit)."""
    from scs0009 import SCS0009, RANGE_DEG, STEPS_PER_REV
    sc = SCS0009(m['ports']['scs']); sc.ser.flush = lambda: None
    rps_h = math.radians(RANGE_DEG) / STEPS_PER_REV
    sc.sync_move({J[n]['id']: int(round(J[n]['zero_steps'] + J[n]['sign'] * H[names.index(n)] / rps_h)) for n in HEAD}, speed=150)
    print('  head servos powered, gliding to HOME', flush=True)
LI = [names.index(n) for n in legs]
rps = 2 * math.pi / 4096
SQ = {int(k): np.array(v) for k, v in json.load(open('/home/radxa/squat_table.json')).items()}
def to_steps(n, q): return int(round(J[n]['zero_steps'] + J[n]['sign'] * q / rps))
def to_rad(n, s): return J[n]['sign'] * (s - J[n]['zero_steps']) * rps
def read_q():
    p = st.sync_read_positions([J[n]['id'] for n in legs]); out = []
    for n in legs:
        v = p.get(J[n]['id']); out.append(np.nan if v is None else to_rad(n, v))
    return np.array(out)
def imu_body():
    a, g = imu.read(); gb = -fr.to_body(a); gb /= np.linalg.norm(gb); p, r = pitch_roll_deg(gb)
    return p, r, fr.to_body(g)
def send(q): st.sync_move({J[n]['id']: to_steps(n, q[names.index(n)]) for n in legs}, speed=0, acc=0)
fn = f'/home/radxa/balance_probe_{time.strftime("%H%M%S")}.csv'
log = csv.writer(open(fn, 'w'))
log.writerow(['t', 'test', 'step', 'pitch', 'roll', 'gx', 'gy', 'gz'] + [f'cmd_{n}' for n in legs] + [f'q_{n}' for n in legs] + ['loop_ms'])
hold_head()
if 'sysid16' in sys.argv:
    for n in legs: st.write(J[n]['id'], 21, [16])
print('gyro bias: keep the robot still 1 s', flush=True); imu.calibrate(1.0)
t0 = time.time(); cur = H.copy(); q0 = read_q(); cur[LI] = np.where(np.isnan(q0), H[LI], q0)
p0 = r0 = 0.0; armed = False
class Abort(Exception): pass
W = []
def go(q, secs, test, step, hold=1.0, report=True):
    global cur
    a = cur.copy(); n = max(1, int(secs * 50)); P = []
    for k in range(n + int(hold * 50)):
        tk = time.time()
        s = min(1.0, (k + 1) / n); s = 0.5 - 0.5 * math.cos(math.pi * s)
        cur = a + (q - a) * s; send(cur); qm = read_q(); p, r, g = imu_body()
        log.writerow([round(tk - t0, 4), test, step, round(p, 2), round(r, 2)] + [round(x, 4) for x in g] + [round(x, 4) for x in cur[LI]] + [round(x, 4) for x in qm] + [round(1000 * (time.time() - tk), 1)])
        if k >= n: P.append((p, r, np.linalg.norm(g)))
        W.append((p, r, g[0], g[1])); W[:] = W[-15:]
        pf, rf = np.mean([w[0] for w in W[-5:]]), np.mean([w[1] for w in W[-5:]])
        po, ro = np.mean([w[0] for w in W[:5]]), np.mean([w[1] for w in W[:5]])
        # tipping = tilt growing AWAY from the start by > 1.5 deg within 0.3 s, once already > 4 deg off
        tipping = len(W) == 15 and ((abs(pf - p0) > 6 and abs(pf - p0) - abs(po - p0) > 1.5 and all(abs(w[3]) > 0.07 for w in W[-5:]))
                                    or (abs(rf - r0) > 6 and abs(rf - r0) - abs(ro - r0) > 1.5 and all(abs(w[2]) > 0.07 for w in W[-5:])))
        if armed and (abs(pf - p0) > 8 or abs(rf - r0) > 8 or tipping):
            raise Abort(f'{test} {step}: pitch {pf:+.1f} roll {rf:+.1f} rates x {g[0]:+.2f} y {g[1]:+.2f} rad/s' + (' (steady rotation = tipping)' if tipping else ''))
        time.sleep(max(0.0, 0.02 - (time.time() - tk)))
    if report and P:
        P = np.array(P); print(f'  {test:6s} {step:>16s}: pitch {P[:,0].mean():+5.1f} ({P[:,0].mean()-p0:+5.1f})  roll {P[:,1].mean():+5.1f} ({P[:,1].mean()-r0:+5.1f})  wobble {P[:,2].max():.2f}', flush=True)
def squat_q(mm_frac):
    # interpolate squat table in mm (0..8)
    ks = sorted(SQ); mm = float(np.clip(mm_frac, ks[0], ks[-1])); lo = max(k for k in ks if k <= mm); hi = min(k for k in ks if k >= mm)
    d = SQ[lo] if hi == lo else SQ[lo] + (SQ[hi] - SQ[lo]) * (mm - lo) / (hi - lo)
    q = H.copy()
    for side, sg in (('left', 1), ('right', -1)):
        for j, x in zip(('_hip_pitch', '_knee', '_ankle'), d): q[names.index(side + j)] += sg * x
    return q
def pose(**d):
    q = H.copy()
    for k, v in d.items(): q[names.index(k)] += math.radians(v)
    return q
tests = sys.argv[1:] or ['squat', 'sine', 'lean', 'side']
try:
    go(H.copy(), 3.0, 'home', 'ramp', hold=2.0, report=False)
    p0, r0, _ = np.mean([imu_body()[:2] + (0,) for _ in range(50)], 0); armed = True
    print(f'start tilt at HOME: pitch {p0:+.1f} roll {r0:+.1f}  (sim free-standing: +5.3 / 0.0)', flush=True)
    if 'deep' in tests:
        for rep in range(2):
            for mm in (4, 8, 9, 8, 4, 0): go(squat_q(mm), 1.8, 'deep', f'{mm} mm down #{rep+1}')
    if 'squat' in tests:
        for rep in range(2):
            for mm in (4, 8, 4, 0): go(squat_q(mm), 1.5, 'squat', f'{mm} mm down #{rep+1}')
    def set_p(v):
        for n in legs: st.write(J[n]['id'], 21, [int(v)])
        got = {n: st.read(J[n]['id'], 21, 1) for n in legs}
        print(f'  leg P gain set to {v}: ' + ('ok' if all(g and g[0] == v for g in got.values()) else f'CHECK {got}'), flush=True)
    if 'kpcmp' in tests:  # same slow small squat sines at P 16, 32, then back to 16
        try:
            for P in (16, 32, 16):
                set_p(P); go(H.copy(), 1.0, 'kpcmp', f'settle_P{P}', hold=1.0, report=False)
                for f in (0.5, 1.0):
                    go(squat_q(2), 1.5, 'kpcmp', f'to_start_P{P}', hold=0.5, report=False)  # glide to the sine's start point
                    for k in range(int(4.0 * 50)):
                        tk = time.time(); mm = 4 - 2 * math.cos(2 * math.pi * f * k / 50)
                        cur = squat_q(mm); send(cur); qm = read_q(); p, r, g = imu_body()
                        log.writerow([round(tk - t0, 4), 'kpcmp', f'{f}Hz_P{P}', round(p, 2), round(r, 2)] + [round(x, 4) for x in g] + [round(x, 4) for x in cur[LI]] + [round(x, 4) for x in qm] + [round(1000 * (time.time() - tk), 1)])
                        W.append((p, r, g[0], g[1])); W[:] = W[-15:]
                        pf, rf = np.mean([w[0] for w in W[-5:]]), np.mean([w[1] for w in W[-5:]])
                        if abs(pf - p0) > 8 or abs(rf - r0) > 8: raise Abort(f'kpcmp {f}Hz P{P}: pitch {pf:+.1f} roll {rf:+.1f}')
                        time.sleep(max(0.0, 0.02 - (time.time() - tk)))
                    print(f'  P {P}  {f} Hz squat sine done', flush=True)
                    go(H.copy(), 1.0, 'kpcmp', 'back', hold=1.0, report=False)
        finally:
            set_p(32)
    def sine_run(label, qfun, f, secs=5.0):
        """glide to the start point, then a sine of qfun(phase) for secs; logged as test 'sysid'."""
        global cur
        go(qfun(0.0), 1.2, 'sysid', f'to_{label}', hold=0.4, report=False)
        for k in range(int(secs * 50)):
            tk = time.time(); cur = qfun(2 * math.pi * f * k / 50); send(cur); qm = read_q(); p, r, g = imu_body()
            log.writerow([round(tk - t0, 4), 'sysid', label, round(p, 2), round(r, 2)] + [round(x, 4) for x in g] + [round(x, 4) for x in cur[LI]] + [round(x, 4) for x in qm] + [round(1000 * (time.time() - tk), 1)])
            W.append((p, r, g[0], g[1])); W[:] = W[-15:]
            pf, rf = np.mean([w[0] for w in W[-5:]]), np.mean([w[1] for w in W[-5:]])
            if abs(pf - p0) > 8 or abs(rf - r0) > 8: raise Abort(f'sysid {label}: pitch {pf:+.1f} roll {rf:+.1f}')
            time.sleep(max(0.0, 0.02 - (time.time() - tk)))
        go(H.copy(), 1.0, 'sysid', 'home', hold=0.6, report=False)
        print(f'  {label} done', flush=True)
    if 'sysid' in tests or 'sysid16' in tests:  # standing system-ID battery, slow and small
        try:
            for P in ((16,) if 'sysid16' in tests else (32, 16)):
                set_p(P); go(H.copy(), 1.0, 'sysid', f'settle_P{P}', hold=2.0, report=False)
                for f in (0.5, 1.0, 2.0):
                    sine_run(f'squat_{f}Hz_P{P}', lambda ph: squat_q(4 - 2 * math.cos(ph)), f)
                sine_run(f'sway_fb_0.5Hz_P{P}', lambda ph: pose(left_ankle=2.5 * math.sin(ph), right_ankle=-2.5 * math.sin(ph)), 0.5)
                for f in (0.5, 1.0):  # (front/back at 1 Hz rocked it over at P32: left out)
                    sine_run(f'sway_lr_{f}Hz_P{P}', lambda ph: pose(left_hip_roll=3 * math.sin(ph), right_hip_roll=3 * math.sin(ph)), f)
                for mm in (2, 6, 2, 6, 0):  # squat steps: step response under load
                    go(squat_q(mm), 0.25, 'sysid', f'step_{mm}mm_P{P}', hold=1.2)
        finally:
            set_p(32)
    if 'sine' in tests:  # servo response under the robot's weight: squat 2..6 mm
        for f in (0.5, 1.0, 2.0):
            go(squat_q(2), 1.5, 'sine', 'to_start', hold=0.5, report=False)
            n = int(4.0 * 50)
            for k in range(n):
                tk = time.time(); mm = 4 - 2 * math.cos(2 * math.pi * f * k / 50)
                cur = squat_q(mm); send(cur); qm = read_q(); p, r, g = imu_body()
                log.writerow([round(tk - t0, 4), 'sine', f'{f}Hz', round(p, 2), round(r, 2)] + [round(x, 4) for x in g] + [round(x, 4) for x in cur[LI]] + [round(x, 4) for x in qm] + [round(1000 * (time.time() - tk), 1)])
                if abs(p - p0) > 12 or abs(r - r0) > 12 or np.linalg.norm(g) > 1.5: raise Abort(f'sine {f}Hz pitch {p:+.1f} roll {r:+.1f}')
                time.sleep(max(0.0, 0.02 - (time.time() - tk)))
            print(f'  sine   {f}Hz squat done', flush=True)
            go(H.copy(), 1.0, 'sine', 'back', hold=1.0, report=False)
    if 'lean' in tests:
        for a in (3, 6, 9, 12, 0, -3, -6, -9, -12, 0): go(pose(left_ankle=a, right_ankle=-a), 1.0, 'lean', f'ankles {a:+d} deg')
    if 'fwd' in tests:
        for a in (-1, -2, -3, -4, -5, -6, -7, -8, -9, 0): go(pose(left_ankle=a, right_ankle=-a), 1.0, 'fwd', f'ankles {a:+d} deg')
    if 'back' in tests:
        for a in (1, 2, 3, 4, 5, 0): go(pose(left_ankle=a, right_ankle=-a), 1.0, 'back', f'ankles {a:+d} deg')
    if 'side' in tests:
        for s in (1, 2, 3, 4, 5, 6, 7, 8, 0, -1, -2, -3, -4, -5, -6, -7, -8, 0): go(pose(left_hip_roll=s, right_hip_roll=s), 1.0, 'side', f'hip rolls {s:+d} deg')
    print('DONE, every step held without tipping. Holding HOME.', flush=True)
except Abort as e:
    print('*** ABORT (tipping):', e, flush=True)
    armed = False; go(H.copy(), 0.6, 'return', 'HOME', hold=1.0, report=False); print('back at HOME, holding', flush=True)
except KeyboardInterrupt:
    print('*** STOPPED by key; holding where it is', flush=True)
print('log:', fn, flush=True)

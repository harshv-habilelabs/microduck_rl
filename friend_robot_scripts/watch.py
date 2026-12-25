"""Record motors + IMU while the robot is moved by hand. READ ONLY: never writes to a servo, never changes torque.
  watch.py [minutes]    record (default 10 min) to ~/robot_scripts/motion_logs/hand_*.csv; stops when stand_auto.py starts
  watch.py stop         stop a running recorder
  watch.py show [file]  newest log (hand_* or auto_*), one line each time the pose really changed
Opens the servo port only for each reading (~5/s) and skips it while another program is using it."""
import csv, glob, os, signal, subprocess, sys, time
RS = '/home/radxa/robot_scripts/'; LOGS = RS + 'motion_logs/'; PID = '/tmp/robot_watch.pid'
sys.path.insert(0, RS); ALL = list(range(1, 11)) + [15]
HEAD = ['t', 'src', 'pitch', 'roll'] + [f'p{i}' for i in ALL] + [f'l{i}' for i in ALL]


def load_pct(s):
    v = (s['load'] & 1023) / 10
    return -v if s['load'] & 1024 else v


def stop():
    try:
        pid = int(open(PID).read())
        if 'watch.py' not in open(f'/proc/{pid}/cmdline').read(): return False
        os.kill(pid, signal.SIGTERM)
        for _ in range(30):
            if not os.path.exists(f'/proc/{pid}'): break
            time.sleep(0.1)
        return True
    except (OSError, ValueError):
        return False


def record(minutes):
    import stand, gait
    from st3215 import ST3215
    stop(); os.makedirs(LOGS, exist_ok=True); open(PID, 'w').write(str(os.getpid()))
    run = [True]; signal.signal(signal.SIGTERM, lambda *a: run.__setitem__(0, False))
    tilt = gait.Tilt(stand.MPU6050(4), stand.need(stand.load(), 'imu', 'imu'), 0.3)
    name = LOGS + time.strftime('hand_%Y%m%d_%H%M%S.csv'); t0 = time.time(); n = 0
    with open(name, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(HEAD)
        while run[0] and time.time() - t0 < minutes * 60:
            for _ in range(8): p, r, _g = tilt.update(); time.sleep(0.01)
            if subprocess.run(['fuser', '-s', '/dev/ttyS3']).returncode == 0: continue      # someone else is using it
            try:
                with ST3215('/dev/ttyS3') as b: st = [b.status(i) for i in ALL]
            except Exception: continue
            w.writerow([round(time.time(), 2), 'hand', round(p, 1), round(r, 1)] + [s['pos'] if s else '' for s in st]
                       + [round(load_pct(s)) if s else '' for s in st]); f.flush(); n += 1
    print(f'{n} readings in {time.time() - t0:.0f} s -> {name}')


def show(name=None):
    name = name or max(glob.glob(LOGS + '*.csv'), key=os.path.getmtime); rows = list(csv.DictReader(open(name)))
    print(name, len(rows), 'readings'); last = {}; seen = None; t0 = float(rows[0]['t']) if rows else 0
    for r in rows:
        last.update({k: v for k, v in r.items() if v != ''}); cur = [float(last.get('pitch', 0)) * 11] + [float(last.get(f'p{i}', 0)) for i in ALL]
        if seen is None or max(abs(a - b) for a, b in zip(cur, seen)) > 60 or r is rows[-1]:       # ~5 deg
            seen = cur; print(f"{float(r['t']) - t0:6.1f}s {last['src']:12.12s} pitch {last['pitch']:>6} roll {last['roll']:>6} | " + ' '.join(f"{i}:{last.get(f'p{i}', '?')}" for i in ALL))


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[:1] == ['stop']: print('stopped' if stop() else 'was not running')
    elif a[:1] == ['show']: show(*a[1:2])
    else: record(float(a[0]) if a else 10)

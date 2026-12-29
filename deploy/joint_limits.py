"""Motors-off joint-limit test. NOTHING is commanded: the 10 leg servos get torque OFF and stay off.

The robot lies on its back (or someone holds it). For each joint in turn the person moves it by hand
to both mechanical stops and presses Enter; the program keeps the lowest and highest angle seen, in
the sim's joint frame (q = sign * (steps - zero_steps) * 2pi/4096, the harness JointMap formula),
prints them next to the CAD range, and writes ~/joint_limits_<time>.json.
'neck_pitch' and the head are not touched (they keep whatever state they are in).

Run on the robot:  PYTHONPATH=~/mdlibs python3 joint_limits.py [--only left_knee,right_knee]
"""
import json, math, os, select, sys, time

D = os.path.expanduser('~/microduck_robot_harness/')
RPS = 2 * math.pi / 4096
ORDER = ['left_knee', 'right_knee', 'left_hip_roll', 'right_hip_roll', 'left_ankle', 'right_ankle',
         'left_hip_pitch', 'right_hip_pitch', 'left_hip_yaw', 'right_hip_yaw']   # most important first
TORQUE_ENABLE = 40


class Tracker:
    """Min/max per joint in sim degrees. Unwraps the 0..4095 step counter around the first reading."""

    def __init__(self, joints: dict):
        self.j = joints          # name -> {'sign', 'zero_steps'}
        self.ref, self.lo, self.hi, self.now = {}, {}, {}, {}

    def deg(self, name, steps):
        if name not in self.ref:
            self.ref[name] = steps
        d = steps - self.ref[name]                       # unwrap: no single reading jumps > half a turn
        d -= 4096 * round(d / 4096)
        s = self.ref[name] + d
        return math.degrees(self.j[name]['sign'] * (s - self.j[name]['zero_steps']) * RPS)

    def update(self, readings: dict):
        for name, steps in readings.items():
            if steps is None:
                continue
            a = self.deg(name, steps)
            self.now[name] = a
            self.lo[name] = min(a, self.lo.get(name, a))
            self.hi[name] = max(a, self.hi.get(name, a))


def compare(name, lo, hi, cad_rad):
    clo, chi = (math.degrees(x) for x in cad_rad)
    return (f'{name:<16} measured {lo:+7.1f} .. {hi:+7.1f} deg   CAD {clo:+7.1f} .. {chi:+7.1f}   '
            f'real minus CAD: low {lo - clo:+6.1f}, high {hi - chi:+6.1f}')


def main(argv):
    sys.path.insert(0, D)
    from st3215 import ST3215
    m = json.load(open(D + 'robot_map.json')); c = json.load(open(D + 'policy_constants.json'))
    J = {j['name']: j for j in m['joints']}
    cad = dict(zip(c['joint_names'], c['joint_range_rad']))
    only = next((a.split('=', 1)[1] for a in argv if a.startswith('--only=')), None)
    if '--only' in argv:
        only = argv[argv.index('--only') + 1]
    todo = [n for n in ORDER if only is None or n in only.split(',')]
    legs = [n for n in ORDER if J[n]['servo'] == 'st3215']
    st = ST3215(m['ports']['st']); st.ser.flush = lambda: None
    ids = {J[n]['id']: n for n in legs}

    def read():
        p = st.sync_read_positions(list(ids))
        return {ids[i]: p.get(i) for i in ids}

    print('\nMOTORS-OFF LIMIT TEST. Lay the robot on its back (or hold it): the legs go limp now.')
    input('Press Enter when it is lying down / held: ')
    for n in legs:
        st.write(J[n]['id'], TORQUE_ENABLE, [0])
    off = {n: st.read(J[n]['id'], TORQUE_ENABLE, 1) for n in legs}
    if any(v != [0] for v in off.values()):
        print('Torque did not read back OFF on every leg servo:', off, '- stopping.'); return 1
    print('Leg torque is OFF (read back). Nothing will be commanded.\n')
    tr = Tracker({n: J[n] for n in legs}); results = {}
    try:
        for n in todo:
            tr.lo.pop(n, None); tr.hi.pop(n, None)
            print(f'>>> {n.upper().replace("_", " ")}: move it slowly to one stop, then the other. Enter = done.')
            last = 0
            while True:
                tr.update(read())
                if time.time() - last > 0.5 and n in tr.now:
                    print(f'\r   now {tr.now[n]:+7.1f}   min {tr.lo[n]:+7.1f}   max {tr.hi[n]:+7.1f} deg   ', end='', flush=True)
                    last = time.time()
                if select.select([sys.stdin], [], [], 0.05)[0]:
                    sys.stdin.readline(); break
            print()
            if n in tr.lo:
                results[n] = [round(tr.lo[n], 1), round(tr.hi[n], 1)]
                print('   ' + compare(n, *results[n], cad[n]) + '\n')
            else:
                print('   no readings from this servo\n')
    finally:
        fn = os.path.expanduser(f'~/joint_limits_{time.strftime("%Y%m%d_%H%M%S")}.json')
        json.dump({'joint_limits_deg': results, 'frame': 'sim joint frame, deg (sign*(steps-zero)*2pi/4096)',
                   'robot_map_zero_steps': {n: J[n]['zero_steps'] for n in legs}}, open(fn, 'w'), indent=1)
        print('saved', fn)
        print('Summary:'); [print('  ' + compare(n, *v, cad[n])) for n, v in results.items()]
        print('Leg torque is still OFF. Pick the robot up before starting anything else.')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))

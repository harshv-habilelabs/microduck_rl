"""Lean-back test (2026-12-23). Uses the functions of stand_auto.py, changes nothing in it.
lean_test.py probe          crouch -> head down, leaning back -> measure roll per deg of leg-length change -> one lean back
lean_test.py run GAIN MODES each letter one lean back: N natural+corrected, T tilted on purpose, C tilted then corrected"""
import sys
ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
src = open('/home/radxa/robot_scripts/stand_auto.py').read(); m = "if not DRY:\n    watch.stop(); log.open()"
assert src.count(m) == 1, 'stand_auto.py changed'
exec(compile(src[:src.index(m)], 'stand_auto.py', 'exec'))
TOP, UPRIGHT, MAXD = 3414, 2.2, 6.0
READY, BACK, LEAN = (-57.0, 91.5, 6 - (-57.0) - 91.5), (-44.0, 91.0, -40.5), (-61.0, 91.5, -41.0)

def legs_d(q, d):
    """d > 0: right leg longer by d deg of knee, d < 0: left leg; hip and ankle share it so the sole stays flat"""
    G = {}
    for s, js in LEGS.items():
        x = max(0.0, d if s == 'R' else -d)
        for j, v in zip(js, (q[0] + x / 2, q[1] - x, q[2] + x / 2)): G[j[0]] = round(STAND[j[0]] + j[1] * v * D)
    return G

def now(b):
    q = read(b); q[15] = b.position(15); return q

def go(b, q, d, secs, tag, wait=0.13):
    p0, r0 = imu(5); A = now(b); B = {**A, **legs_d(q, d), 15: TOP}
    glide(b, A, B, secs, lambda p, r: f"pitch {p:+.1f} roll {r:+.1f}" if p > 34 or p < -23 or abs(r - r0) > 14 else None, tag)
    time.sleep(wait); return imu(30)

def head_down(b):
    P = {i: CROUCH[i] for i in IDS}; L = legs_d(LEAN, 0); p0, r0 = imu(20); n = 280; t = time.monotonic(); log.tag = 'head down'
    for k in range(1, n + 1):                                  # neck_lift(legs=True) backwards
        f = 0.5 + 0.5 * math.cos(math.pi * k / n); g = max(0.0, (f - LEGS_FROM) / (1 - LEGS_FROM)); g = g * g * (3 - 2 * g)
        G = {15: round(TOP + (NECK - TOP) * f)}; G.update({i: round(L.get(i, P[i]) + (P[i] - L.get(i, P[i])) * g) for i in IDS})
        b.sync_move(G, speed=4000, acc=0); p, r, _ = tilt.update(); log.row(p, r, b)
        if p > 8 or p < -23 or abs(r - r0) > 12:
            b.sync_move({i: stand.read_pos(b, i) for i in G}, speed=1000, acc=0); raise Stop(f"head down: pitch {p:+.1f} roll {r:+.1f} - frozen")
        t += 0.02; time.sleep(max(0, t - time.monotonic()))
    time.sleep(0.4); print("HEAD DOWN, leaning back: pitch %+.1f roll %+.1f" % imu(40), flush=True)

def trial(b, n, mode, gain):
    go(b, READY, 0, 0.6, 'slow: ready'); p, r = go(b, BACK, 0, 0.67, 'slow: hips back'); first, d = r, 0.0
    if mode in 'TC':
        d = max(-MAXD, min(MAXD, 1.6 / gain)); p, r = go(b, BACK, d, 0.4, 'tilt')
    tilted = r
    if mode in 'NC':
        for _ in range(2):
            if abs(r - UPRIGHT) <= 0.25: break
            d = max(-MAXD, min(MAXD, d - (r - UPRIGHT) / gain)); p, r = go(b, BACK, d, 0.4, 'level sides')
    a, _ = go(b, LEAN, d, 1.2, 'slow: lean back', 0.3); ok = a < -5
    print(f"{n:2d} {mode}: roll {first:+.1f} -> {tilted:+.1f} -> {r:+.1f} (leg {d:+.1f} deg) lean back -> {a:+.1f} {'OK' if ok else 'MISS'}", flush=True)
    return ok

if __name__ == '__main__' and ARGS:
    cpu = int(open('/sys/class/thermal/thermal_zone0/temp').read()) / 1000
    if cpu > 78: sys.exit(f'too hot {cpu:.0f}')
    watch.stop(); log.open(); tilt = gait.Tilt(stand.MPU6050(4), stand.need(stand.load(), 'imu', 'imu'), 0.3)
    with ST3215('/dev/ttyS3') as b:
        stand.hold_here(b, IDS + [15]); p, r = imu(40); P = now(b); print(f"start pitch {p:+.1f} roll {r:+.1f} neck {P[15]} CPU {cpu:.0f}", flush=True)
        try:
            if ARGS[0] == 'probe':
                if abs(P[15] - NECK) > 60 or max(abs(P[i] - CROUCH[i]) for i in IDS) / D > 6 or not -12 < p < 0: raise Stop('not in the crouch')
                head_down(b); go(b, READY, 0, 0.8, 'slow: ready')
                out = {d: go(b, BACK, d, 0.67, 'probe', 0.4) for d in (0, 3, 0, -3, 0.001)}
                for d, (p, r) in out.items(): print(f"leg {d:+.0f} deg: pitch {p:+.1f} roll {r:+.1f}")
                print(f"GAIN {(out[3][1] - out[-3][1]) / 6:+.3f} deg roll per deg", flush=True)
                a, r = go(b, LEAN, 0, 1.2, 'slow: lean back', 0.3); print(f"lean back -> {a:+.1f} {'OK' if a < -5 else 'MISS'}")
            else:
                if P[15] < 3300 or not -16 < p < 5: raise Stop('head is not down')
                gain = float(ARGS[1]); res = [(x, trial(b, n + 1, x, gain)) for n, x in enumerate(ARGS[2])]
                for x in 'NTC': print(x, sum(o for m_, o in res if m_ == x), 'of', sum(m_ == x for m_, _ in res))
        except Stop as e:
            print('STOPPED:', e, flush=True); sys.exit(1)

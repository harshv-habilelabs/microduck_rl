"""Numbers of one try from its log alone (plain python). try_numbers.py play_..._full.csv...
growth = THE score of the 12-try sitting: straight-line slope of the front-back swing per cycle over the full cycles (deg per cycle, + = growing)."""
import csv, json, math, os, re, sys
from statistics import mean, median


def num(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def slope(y):
    n = len(y)
    if n < 2:
        return None
    a, b = (n - 1) / 2, mean(y)
    return sum((i - a) * (v - b) for i, v in enumerate(y)) / sum((i - a) ** 2 for i in range(n))


def numbers(full, ramp=None, n_try=1):
    R = [r for r in csv.DictReader(x.replace('\0', '') for x in open(full, errors='replace')) if None not in r.values()]      # a log cut off by a power loss ends in empty bytes and half a line
    o = dict(log=os.path.basename(full).replace('_full.csv', ''))
    gait = [r for r in R if re.match(rf'play stomp {n_try} T', r['label'] or '')]
    ev = full.replace('_full.csv', '_events.csv')
    E = list(csv.reader(open(ev))) if os.path.exists(ev) else []
    meta = full.replace('_full.csv', '_meta.json')
    if ramp is None and os.path.exists(meta):
        m = re.search(r'stomp_ramp=([\d.]+)', open(meta).read())
        ramp = float(m.group(1)) if m else 2.0
    ramp = int(math.ceil(ramp or 2))
    if not gait:
        return dict(o, state='the gait never started')
    T = float(re.search(r'T([\d.]+)', gait[0]['label']).group(1))
    t0 = num(gait[0]['t_read'])
    t9 = min([num(r['t_read']) for r in R if (num(r['t_read']) or 0) > t0 and re.match(rf'play stomp {n_try + 1} T', r['label'] or '')] or [1e12])      # several tries in one log: only this one's events
    cyc, base = {}, [r for r in R if r['label'] == 'play stomp settle' and (n_try == 1 or t0 - 3 < (num(r['t_read']) or 0) < t0)]
    pit = lambda r: math.degrees(math.atan2(num(r['g_body_x']), -num(r['g_body_z'])))
    rol = lambda r: math.degrees(math.atan2(num(r['g_body_y']), -num(r['g_body_z'])))
    ok = lambda r: num(r['g_body_x']) is not None and num(r['g_body_z']) is not None
    for r in gait:
        if ok(r):
            cyc.setdefault(int((num(r['t_read']) - t0) / T + 1e-6), []).append(r)
    n = int(round((num(gait[-1]['t_read']) - t0) / T))
    settled = any((r['label'] or '').startswith(f'play stomp {n_try} settle') for r in R)
    mine = lambda e: num(e[0]) is None or t0 <= num(e[0]) < min(t9, (num(gait[-1]['t_read']) + 6))
    guard = [e[2] for e in E if len(e) > 2 and e[1] == 'guard' and mine(e)]
    stop = [e[2] for e in E if len(e) > 2 and 'STOP' in e[2] and mine(e)]
    full_c = [k for k in range(ramp, n - ramp) if len(cyc.get(k, [])) > 0.7 * T * 50] if settled else [k for k in sorted(cyc) if k >= ramp and len(cyc[k]) > 0.7 * T * 50]
    sw = [max(map(pit, cyc[k])) - min(map(pit, cyc[k])) for k in full_c]
    ro = [max(map(rol, cyc[k])) - min(map(rol, cyc[k])) for k in full_c]
    g = slope(sw)
    f2 = lambda x: None if x is None else round(x, 2)
    o.update(state='finished' if settled and not guard and not stop else 'stopped early', seconds=round(num(gait[-1]['t_read']) - t0, 1), cycles=len(sw), growth=f2(g), swing=f2(mean(sw)) if sw else None,
             swing_per_cycle=[round(x, 1) for x in sw], sway=f2(median(ro)) if ro else None, most_back=f2(min(pit(r) for r in gait if ok(r))), stands_at=f2(median(pit(r) for r in base if ok(r))) if any(map(ok, base)) else None,
             guard=(guard or stop or [''])[0])
    late = sum((num(r['tick_dt_ms']) or 0) > 25 for r in gait)
    o.update(late=late, ticks=len(gait), late_pct=round(100.0 * late / len(gait), 1))
    # middle reading of each motor during the gait: single wild readings (150 C) do occur
    col = lambda k: {c[len(k):]: median(v) for c in gait[0] if c.startswith(k) for v in [[num(r[c]) for r in gait if num(r[c]) is not None]] if v}
    te, vo = col('temp_'), {k: v for k, v in col('volt_').items() if v > 9}       # the head's small servos have their own 5 V
    if te:
        h = max(te, key=te.get)
        o.update(motor_hot=te[h], motor_hot_name=h.replace('_', ' '), motor_temps={k: v for k, v in sorted(te.items())})
    if vo:
        low = [num(r[c]) for r in gait for c in r if c.startswith('volt_') and c[5:] in vo and num(r[c]) is not None and num(r[c]) > 9]
        low.sort()
        o.update(volt=round(median(vo.values()), 1), volt_low=low[len(low) // 100])       # 1 % point, for the same reason
    C = []
    for e in E:
        if len(e) > 2 and e[1] == 'cpu':
            try:
                C.append((float(e[0]), json.loads(e[2])))
            except ValueError:
                pass
    ends = num(gait[-1]['t_read'])
    G = [c for t, c in C if t0 - 5.5 <= t <= ends + 5.5 and c.get('mhz')]
    if G:
        o.update(cpu_in_try=min(min(c['mhz'].values()) for c in G), board_in_try=max(max(c['temp_c'].values()) for c in G if c.get('temp_c')))
    return o


if __name__ == '__main__':
    for p in sys.argv[1:]:
        print(json.dumps(numbers(p)))

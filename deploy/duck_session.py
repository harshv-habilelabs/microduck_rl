"""duck.sh : one start, many runs, one fold (user, 26 Dec).   duck.sh sitting : the same with the list of 12 tries (one ankle setting changed; plan: sitting12_plan_20261226.md).
Here on the Mac only: how it starts (from standing, or after the friend's get-up; never in the hand) and, after the fold, writing the notes. The menu itself runs on the robot (session.py).
There is no torque question. Off = it sits and the friend's fold lays it down and lets go, always, by itself (stomp_go.sh)."""
import base64, datetime, glob, json, os, re, signal, subprocess, sys, time
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
from try_numbers import numbers
try:
    import friend_walk                 # key f, another group's walk; not in the repository
except ImportError:
    friend_walk = None
LOGS = os.environ.get('SIT_LOGS') or os.path.join(H, '..', 'robot_logs')
GO = os.environ.get('SIT_GO') or os.path.join(H, 'stomp_go.sh')
CROUCH = 8                                             # mm: the ONE stance it stands and waits in; the walks run in it
CALM = 'back_gain=1,walk_kd=0.05,walk_rf=1,kp_ankle=0.05,kd_ankle=0.07'
BASE = f'stomp_crouch={CROUCH},{CALM}'
RUN22 = 'stomp_t=0.6,stomp_push=8,stomp_rock=-4,stomp_lift=8,stomp_duty=0.4,stomp_phase=0.03,stomp_guard=11'
WADDLE = RUN22 + ',stomp_ramp=2,stomp_cycles=8'
STRIDE = 10                                            # mm
JOINED = RUN22 + f',stomp_ramp=5,stomp_stride={STRIDE},stomp_sphase=0.03,walk_kp=0.1'
MIXWALK = JOINED + ',stomp_cycles=8'
MIXFULL = JOINED + ',stomp_seq=w16+c180+w16'          # 26 Dec, user: only the walks longer (8 -> 16 full cycles), nothing else
RIGHT = ',turn_shift=1.5,turn_shphase=0.66'       # right turns only: both feet 1.5 mm forward and back once per cycle, computed from the robot's own answer (log 20261226_120656)
MENU = [       # every run has its own key, always the same one
    dict(key='1', name='walk straight', opts=f'{BASE},{MIXWALK}'),                                          # Run 22's walk, with steps forward
    dict(key='2', name='full run: walk, turn 180, walk back', opts=f'{BASE},{MIXFULL}'),       # + Run 31's turn in short tries + the walk again
    dict(key='4', name='turn left 45 in one go', opts=f'{BASE},{JOINED},stomp_seq=o45'),            # the liked turn of 26 Dec without the planned stops:
    dict(key='5', name='turn left 90 in one go', opts=f'{BASE},{JOINED},stomp_seq=o90'),            # the gyro ends it; it pauses only when the swing grows
    dict(key='6', name='turn left 180 in one go', opts=f'{BASE},{JOINED},stomp_seq=o180'),
    dict(key='7', name='turn right 90 in one go', opts=f'{BASE},{JOINED},stomp_seq=o-90{RIGHT}'),     # the mirror of 5 and 6, same rhythm
    dict(key='8', name='turn right 180 in one go', opts=f'{BASE},{JOINED},stomp_seq=o-180{RIGHT}'),
    # left-right tests (26 Dec): as now against stomp_even=2, both legs mirrored (feet level, equally far out, neither ahead). Hips only (=1) did not help.
    dict(key='s', name='measure left-right, as now then matched', opts=f'{BASE},{JOINED},stomp_seq=o45,stomp_even=2', stand=[0, 2]),      # no gait: feet down, a slow sway
    dict(key='t', name='measure left-right, matched then as now', opts=f'{BASE},{JOINED},stomp_seq=o45,stomp_even=2', stand=[2, 0]),
    dict(key='u', name='turn right 45, as now', opts=f'{BASE},{JOINED},stomp_seq=o-45'),
    dict(key='w', name='turn right 45, swing cancel 2 mm', opts=f'{BASE},{JOINED},stomp_seq=o-45,turn_shift=2,turn_shphase=0.73'),      # both feet 2 mm forward and back once per cycle, timed against the measured swing
    dict(key='9', name='full run, the 180 in one go', opts=f'{BASE},{JOINED},stomp_seq=w16+o180+w16'),
]
# Walk sitting (27 Dec, duck.sh walks): the 15 mm walk of 26 Dec and one change at a time. The measured knee loads say the step comes about 3/16 of a cycle too early.
STEER = -1.5                                           # deg, foot turn that cancels the left turn of walks 2 and 3 (about +1 deg per cycle). Real logs of 25 Dec: 6 and 10 deg gave
                                                       # about 0.6 to 0.7 deg per cycle for each deg, with the step at 0.05; at 0.155 and 0.28 not measured
WALK = f'{BASE},{RUN22},stomp_ramp=5,stomp_stride=15,walk_kp=0.1,stomp_cycles=10'
# Keys 2 and 3 are the walks the user liked on 27 Dec: never change WALK or these two lines; a new variant gets a new key. Test: play_work/good_walk_20261227/check.py
# 28 Dec, the user's idea: weight on one leg, that knee bends a little (sdip) while both hip rolls tilt the body onto it, so the other foot rises. EXPLORATION, not run yet.
# When the tilt should come is the open question; the robot decides (good_walk_20261227/WHY.md).
LEAN_AT = 0.27      # THE timing of walks b and c: when the body leans most to its left, in cycles, exactly as lean_read.py prints it ("leans most to its left at"). 0.27 = walk 3 on the robot, 27 Dec; after walk d has run, put d's number here
# The real hip rolls and the stance dip then peak at that moment: the joints follow 0.107 of a cycle late and the log clock runs 0.067 behind the gait's (both measured, 7 walks of 27 Dec); 0.25 = where the roll peaks with rphase 0
# Tilt 2 deg (walk 3 has -4, so 6 more) and dip 0.3 mm per degree: with 6 deg at this timing the simulator hit the 11 deg sideways limit in 4 of 4 runs, 28 Dec
TILT = 'at the lean'      # the one switch for b and c: 'at the lean' (2 deg, dip 0.6 mm, at LEAN_AT) or 'later' (the first version: 6 deg, dip 2 mm, a quarter cycle later; command peak 0.46 of the gait's cycle = real peak 0.50 in lean_read.py's clock)
TILT_SET = {'at the lean': f'stomp_rock=2,stomp_rphase={LEAN_AT - 0.25 + 0.067 - 0.107:.3f},stomp_sdip=0.6', 'later': 'stomp_rock=6,stomp_rphase=0.21,stomp_sdip=2'}
LEAN = f'stomp_sphase=0.28,{TILT_SET[TILT]},stomp_phase=0.11,stomp_duty=0.5,stomp_push=6'
WALKS = [dict(key=k, name=n, opts=f'{WALK},{o}', tape=True) for k, n, o in (
    ('1', 'walk, baseline', 'stomp_sphase=0.03'),
    ('2', 'walk, step 1/8 cycle later', 'stomp_sphase=0.155'),
    ('3', 'walk, step 1/4 cycle later', 'stomp_sphase=0.28'),
    ('4', 'walk, body rises 8 mm, lightest when the feet move', 'stomp_sphase=0.03,stomp_bounce=4,stomp_bphase=0.03'),      # dips 8 mm below the stance and back up; 5 would pass the 220 deg/s guard
    ('5', 'walk, head rolls with the hips', 'stomp_sphase=0.03,stomp_head=-8'),      # the hips roll by stomp_rock = -4: the same sign is with them
    ('6', 'walk, head rolls against the hips', 'stomp_sphase=0.03,stomp_head=8'),
    ('7', 'walk 2, turn corrected', f'stomp_sphase=0.155,stomp_turn={STEER}'),
    ('8', 'walk 3, turn corrected', f'stomp_sphase=0.28,stomp_turn={STEER}'),
    ('9', 'soft walk, 5 mm steps', 'stomp_stride=5,stomp_sphase=0.24,stomp_seq=s10'),       # the soft gait of the liked turn (0.75 s, push 4, hips +6, no lift, 12 mm lower);
    ('a', 'soft walk, 10 mm steps', 'stomp_stride=10,stomp_sphase=0.24,stomp_seq=s10'),
    ('d', 'walk 3, foot lifted later', 'stomp_sphase=0.28,stomp_phase=0.11,stomp_duty=0.5'),      # only the lift of b; its longer duty is needed: with 0.4 a knee would need 227 deg/s (limit 220)
    ('b', f'lean and lift walk, tilt {TILT}, 15 mm steps', LEAN),
    ('c', f'lean and lift walk, tilt {TILT}, 20 mm steps', f'{LEAN},stomp_stride=20'))]      # step while the other knee carries most (phase 0.50 to 0.54 in the logs of 26 Dec)
_k, _n, _o = 'u', 'one foot: rocks on the spot, then one short try on its left foot', 'stomp_stride=0,stomp_rock=0,stomp_guard=15,stomp_cycles=6,stomp_hold=1'      # one foot up (28 Dec): needs the new play.py; no tape. o would mean off
WALKS.append(dict(key=_k, name=_n, opts=f'{WALK},{_o}'))
# 29 Dec, the user's hint that the lifted leg's yaw is idle, EXPLORATION: walk 3 twists the whole body 15 deg left-right in every cycle (gyro, 27 and 28 Dec), which eats the
# step (gain seen only in the simulator, UNPROVEN: it fails for strides; the robot run of y decides). y = walk 3 with both hips yawing against that twist, nothing else changed; v = the same yaw with one long smooth foot curve (lifted for 0.6 of the cycle, 10 mm, 20 mm steps)
for _k, _n, _o in ('y', 'walk 3, hips yaw against the body twist', 'stomp_ystep=-12'), ('v', 'one big smooth foot curve, 20 mm steps, yaw against the twist', 'stomp_ystep=-12,stomp_duty=0.6,stomp_phase=0.11,stomp_lift=10,stomp_stride=20'):
    WALKS.append(dict(key=_k, name=_n, opts=f'{WALK},stomp_sphase=0.28,{_o}', tape=True))
# 29 Dec, for the simulator match: walk 3 with nothing but the step size changed (it has 15 mm). Settings only: they also run with the files of 28 Dec on the duck
for _k, _s in ('j', 0), ('k', 5), ('l', 10):
    WALKS.append(dict(key=_k, name=f'walk 3, {_s} mm steps' + (' (on the spot)' if not _s else ''), opts=f'{WALK},stomp_sphase=0.28,stomp_stride={_s}', tape=True))
# 29 Dec, the user's ideas, EXPLORATION: e = it measures itself (reader: play_work/feel_read.py), h = tipping only, no push, the right foot stays touching
for _k, _n, _h in ('e', 'measure how it stands: slow small moves, both feet down, 2.5 min', 2), ('h', 'tip over the left foot, slowly, right foot stays touching, 18 s', 3):
    WALKS.append(dict(key=_k, name=_n, opts=f'{WALK},stomp_stride=0,stomp_rock=0,stomp_guard=15,stomp_cycles=6,stomp_hold={_h}'))
SHOWN = 'jkl23dbc' if os.path.exists(os.path.join(H, 'lean_is_on_the_duck.txt')) else 'jkl23'      # keys of the present sitting (key f before the menu). d is only settings; b and c need the new play.py and stomp.py on
                                                       # the duck: with the old ones the whole menu would not start. play_work/lean/copy_when_free.sh writes that file after its copy
if os.path.exists(os.path.join(H, 'onefoot_is_on_the_duck.txt')):
    SHOWN = 'ejkly32hu'                                 # needs the play.py, stomp.py and session.py of 29 Dec, play_work/lean/copy_onefoot.sh writes the file; d, b, c felt poor on 28 Dec: not shown any more. The order is the order of the sitting: e sets the rest. v is not shown: in the simulator its feet slide
LEVEL = dict(A=0.1, B=0.2, C=0.3)                      # A = today's setting (baseline)
ORDER = 'ABCCBAACBBCA'                                 # every level sits at place 6.5 on average: slow drift of the robot cannot look like a level
HOT, HOT_SITTING = 77, 72                              # C


def now():
    return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def read(p):
    return [json.loads(l) for l in open(p, encoding='utf-8')] if os.path.exists(p) else []


def write(p, d):
    with open(p, 'a', encoding='utf-8') as f:
        f.write(json.dumps(d, ensure_ascii=False) + '\n')
        f.flush(); os.fsync(f.fileno())


def plan(sitting, book, walks=False):
    if walks:
        return dict(crouch=CROUCH, hot=HOT, menu=[next(w for w in WALKS if w['key'] == k) for k in SHOWN])
    if not sitting:
        return dict(crouch=CROUCH, hot=HOT, menu=MENU)
    done = {b['n'] for b in book if b['kind'] == 'try' and b.get('counts')}
    tips = {}
    for b in book:
        if b['kind'] == 'try' and b.get('counts') and b.get('guard'):
            tips[b['level']] = tips.get(b['level'], 0) + 1
    L = [dict(n=n, level=a, walk_kp=LEVEL[a], name=f'try {n}', opts=f'{BASE},{WADDLE},walk_kp={LEVEL[a]:g}') for n, a in enumerate(ORDER, 1) if n not in done]
    return dict(crouch=CROUCH, hot=HOT_SITTING, list=L, total=len(ORDER), tips=tips)


def collect(path, book, setup):
    """The robot's own notes of one session + the numbers of each run from its log -> the book. -> why the session ended"""
    R, log = read(path), path.replace('_tries.jsonl', '_full.csv')
    if R and R[0]['kind'] == 'start':
        write(book, dict(kind='start', when=R[0]['when'], log=os.path.basename(log).replace('_full.csv', '')))      # a new block of the list starts with every start
    old, eyes = read(book), {}
    tape, walk = {d['run']: d['mm'] for d in R if d['kind'] == 'tape'}, {d['run']: {k: v for k, v in d.items() if k not in ('kind', 'run')} for d in R if d['kind'] == 'walk'}
    for d in R:
        if d['kind'] == 'eye':
            eyes.setdefault(d['run'], []).append(d['eye'])
    for d in R:
        if d['kind'] != 'try':
            continue
        r = {}
        try:
            r = numbers(log, ramp=float(re.search(r'stomp_ramp=([\d.]+)', d['opts'] + ',stomp_ramp=2').group(1)), n_try=d['first'])
        except Exception as e:
            d.update(counts=False, why='the log could not be read: ' + repr(e)[:80])
        if r.get('state') == 'the gait never started':
            d.update(counts=False, why='the gait never started')
        keep = {k: d[k] for k in ('state', 'late_pct', 'guard')}
        d = dict(d, **r)
        d.update(keep, log=os.path.basename(log).replace('_full.csv', ''), ntry=d['first'], eye=' | '.join(eyes.get(d['run'], [])), **setup)
        if d.get('tape'):
            d.update(tape_mm=tape.get(d['run']), walk=walk.get(d['run']))
        m = re.match(r'(good|okay|ok|bad)\b', d['eye'], re.I)
        d['mark'] = m.group(1).lower().replace('okay', 'ok').replace('ok', 'okay') if m else ''
        if 'n' in d:
            d['extra'] = any(b['kind'] == 'try' and b.get('n') == d['n'] and b.get('counts') for b in old)      # asked for again after a fair try: kept, but the first fair one is the score
        write(book, d); old.append(d)
    return next((d['why'] for d in reversed(R) if d['kind'] == 'end'), '')


def ask_setup(old):
    print('  Three things about the table' + (' (Enter = same as before)' if old else '') + ':')
    d = {}
    for k, q in (('pads', 'Rubber pads on the feet? '), ('surface', 'What surface (table, cloth...)? '), ('cord', 'How does the cord lie (straight back, slack...)? ')):
        d[k] = input('    ' + q + (f'[{old[k]}] ' if old else '')).strip() or (old or {}).get(k, '')
    return d


def how_it_lies(first=True):
    """The friend's 'status': it only looks. -> standing | locked | limp | unsafe | down | back | nomotors | busy | taken (their program is open elsewhere) | '' (no answer)"""
    if first:
        print('Looking at how the duck is...', flush=True)
    try:
        t = subprocess.run([os.path.join(H, 'friend_call.sh'), 'status'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=25).stdout
    except subprocess.TimeoutExpired:
        return ''
    if 'OURS RUNS' in t:                               # after a WiFi drop: it still sits down and folds by itself
        if first:
            print('The duck is still finishing its last run and folding by itself, wait...', flush=True)
        time.sleep(3)
        return how_it_lies(False)
    if "friend's program is already open" in t:       # it holds the lock their fold needs: our closing fold would be refused (26 Dec, 17:20)
        return 'taken'
    m = re.search(r'DONE status .*: OK (\w+)', t)
    return m.group(1) if m else ''


def main():
    if not os.path.exists(os.path.join(H, 'friend_call.sh')):
        sys.exit('Not started: friend_call.sh (looks how the duck is, stands it up, folds it; another group\'s program) is not in this folder.\nAsk the project owner for it. Without a robot, use play_sim.py: see docs/onboarding/START_HERE.md.')
    sitting, walks = sys.argv[1:] == ['sitting'], sys.argv[1:] == ['walks']
    if walks:
        print('Walk sitting, by the tape: f = the friend\'s walk, then Enter for the menu: ' + ', '.join(SHOWN) + ', then 0. The same once more if you like.\nOur walks: m, put the toes on the start mark, Enter. After every walk: read the tape at the toes, type the mm.\n')
    book = os.path.join(LOGS, 'sitting12.jsonl' if sitting else 'sessions.jsonl')
    old = next((b for b in reversed(read(book)) if b['kind'] == 'setup'), None)
    setup = {k: old[k] for k in ('pads', 'surface', 'cord')} if old and not sitting else {}
    if sitting:
        setup = ask_setup(old)
        write(book, dict(kind='setup', when=now(), **setup))
    ran, on, low = False, False, False             # on: the friend's walk has run, so its motors are on: leaving means folding. low: supply under the limit, no more walks
    while True:
        p = plan(sitting, read(book), walks)
        if sitting and not p['list']:
            print('All 12 tries are done.')
            break
        lies = how_it_lies()
        if lies == 'taken':
            print('\nNot started: the friend\'s program is open on the duck, so our closing fold would not work and the motors would stay on.\nClose that program on the computer where it is open.')
            if input('\n   s = look again\n   0 = quit\n> ').strip().lower() in ('0', 'o', 'off', 'q', '\u092c\u0902\u0926'):
                break
            continue
        # No hands anywhere (user, 29 Dec): it looks how it is. Standing = ours takes over from there; lying on its front = the friend's stand-up, unchanged, then ours.
        # Anything else cannot be solved by a program: it says so and looks again. The start itself checks tilt, stillness and every joint once more (play.py take_over).
        stands, up = lies == 'standing', lies in ('down', 'locked')
        say = {'standing': 'The duck is standing. It starts from there.', 'down': 'The duck is down. It first stands up by itself.', 'locked': 'The duck is down. It first stands up by itself.',
               'back': 'It lies on its back or side: the stand-up only works from its front. Turn it over once, then Enter.', 'nomotors': 'The motors do not answer: check the motor power, then Enter.',
               'unsafe': 'The legs are bent oddly, so the stand-up refuses. Lay it on its front, then Enter.', '': 'Could not tell how the duck is: another program may be connected.'}.get(lies, f'It is neither standing nor lying on its front ({lies}). Lay it on its front, then Enter.')
        try:
            a = input(f'\n{say}' + (' Its motors may be ON.' if on and not stands else '') + '\n\n   Enter = ' + ('start' if stands or up else 'look again') + ("\n   f = the friend's walk" + (' (first put its toes on the start mark)' if stands else ' (it stands up first)') if walks and (stands or up) else '')
                      + '\n   0 = ' + ('off (it folds by itself)' if stands or on else 'quit') + '\n> ').strip().lower()
        except (KeyboardInterrupt, EOFError):
            if not (stands or on):
                raise
            a = '0'                                    # its motors are on: leaving means folding
        if a in ('0', 'o', 'off', 'q', '\u092c\u0902\u0926'):
            if stands or on:
                print('Folding.', flush=True)
                if subprocess.run([os.path.join(H, 'friend_call.sh'), 'fold']).returncode:
                    print('*** Fold not confirmed: the motors may be ON. ***')
                    on = True
                    continue
                print('Folded, motors off.')
            break
        if a not in ('', 'f') or not (stands or up) or (a == 'f' and not walks):
            continue
        if low:
            print('  Not run: the supply voltage was low. 0 = off, then check the supply and its cable.')
            continue
        if a == 'f' and not friend_walk:
            print('  The friend\'s walk is not in this folder.')
            continue
        if a == 'f' and stands:
            on = True
            low = friend_walk.walk() == 'lowvolt'
            continue
        if a == 'f':                                   # it only gets up here; the walk is started from the question that follows, with the toes on the mark
            print('Standing up by itself.', flush=True)
            on = True
            if subprocess.run([os.path.join(H, 'friend_call.sh'), 'getup'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT).returncode:
                print('*** It could not stand up. Its motors may be ON. ***')
            continue
        env = dict(os.environ, HOT_OK='')
        env.pop('GETUP', None)
        env.pop('STANDING', None)
        env.pop('HELD', None)
        env['STANDING' if stands else 'GETUP'] = '1'
        seen = set(glob.glob(os.path.join(LOGS, 'play_*_tries.jsonl')))
        text = base64.b64encode(json.dumps(p, ensure_ascii=False).encode()).decode()
        q = subprocess.Popen([GO, f'{BASE},session={text}', 'sitting of 12' if sitting else 'session with the menu'], env=env)
        while True:                                   # Ctrl+C belongs to the robot program (it sits) and to stomp_go.sh (it folds): wait for both
            try:
                q.wait()
                break
            except KeyboardInterrupt:
                pass
        why, on = '', False                            # stomp_go.sh always ends with the fold
        for f in sorted(set(glob.glob(os.path.join(LOGS, 'play_*_tries.jsonl'))) - seen):
            why, ran = collect(f, book, setup), True
        if why in ('user', 'list finished') or why.startswith('nobody answered') or 'is hot' in why or why == 'connection lost' or q.returncode == 130:
            break                                     # it was switched off on purpose; after a fall or a failed start the question comes again
    if ran and not os.environ.get('SIT_NOBOOK') and os.path.exists(os.path.join(H, '..', '..', 'play_work', 'sitting_book.sh')):
        print('Writing the notes and the sheet, up to 2 minutes...', flush=True)
        r = subprocess.run([os.path.join(H, '..', '..', 'play_work', 'sitting_book.sh')], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        print('Sheet written: stomp_experiments.xlsx' if r.returncode == 0 else 'Sheet not made yet (all notes are safe): ' + r.stdout[-200:])


if __name__ == '__main__':
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        main()
    except (KeyboardInterrupt, EOFError):              # only while a question of this file is open: the duck is folded, the motors are off
        print('\nDone.')

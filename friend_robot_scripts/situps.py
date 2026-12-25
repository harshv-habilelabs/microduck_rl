"""Sit-ups with IMU watch: stand <-> crouch sitting (key pose 62), N times.
Usage: situps.py [reps=4] [down_s=1.0] [up_s=0.8] [limit_deg=12]
Env options: PROFILE=cos|mj (mj = minimum-jerk, gentler start/stop), LEAN=deg (upper body bends
forward during the rise, peaking mid-move, back to 0 at the end; hip 9 +, 7 -).
KP=, KD= ankle damping during the last 25% of each rise + the 1 s hold after it.
NK=, NKD=, HR= neck/head counterbalance in the same window: neck 15 deg per deg of pitch / per deg/s, head
pitch 14 counter-turns so the face stays level, HR = head roll 12 per deg of roll. Works through REACTION
(a quick head flick pushes the body the other way), so the signs are negative.
DEFAULTS (best result 2026-12-22, 10 reps: rise wobble 3.0 -> ~0.9 deg): KP -0.3 KD -0.05 NK -1 NKD -0.05 HR -0.5.
Turn off: KP=0 KD=0 (ankles), NK=0 NKD=0 HR=0 (neck/head).
Every 20 ms: read IMU (pitch/roll via gait.Tilt). If pitch or roll moves more than limit_deg from the
starting value, the legs FREEZE where they are (torque stays on) and it stops. Prints min/max per move."""
import sys, time, json, math
sys.path.insert(0, '/home/radxa/robot_scripts')
import stand, gait
from st3215 import ST3215

reps = int(sys.argv[1]) if len(sys.argv) > 1 else 4
down_s = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
up_s = float(sys.argv[3]) if len(sys.argv) > 3 else 0.8
LIMIT = float(sys.argv[4]) if len(sys.argv) > 4 else 12.0
HOLD = 1.0
import os
PROFILE = os.environ.get('PROFILE', 'cos')
LEAN = float(os.environ.get('LEAN', '0'))
KP = float(os.environ.get('KP', '-0.3'))       # ankle deg per deg of lean (vs start pitch)
KD = float(os.environ.get('KD', '-0.05'))       # ankle deg per deg/s of tip speed (damping)
ANKLE = {8: +1, 10: -1}                     # walk.py: + = toe up (left 8, right 10)
rate_f = 0.0
NK = float(os.environ.get('NK', '-1')); NKD = float(os.environ.get('NKD', '-0.05')); HR = float(os.environ.get('HR', '-0.5'))
HEAD_ON = bool(NK or NKD or HR)
HC = {int(k): v for k, v in json.load(open('/home/radxa/robot_scripts/head_pose_centered.json'))['pose'].items()}
HD = 1024 / 300                             # SCS0009 steps per degree
STEPS_DEG = 4096 / 360
RS = '/home/radxa/robot_scripts/'
STAND = {int(k): v for k, v in json.load(open(RS + 'stand_pose_sym.json'))['pose'].items()}
CROUCH = {int(k): v for k, v in json.load(open(RS + 'getup_poses.json'))['poses'][62]['servos'].items()}
IDS = sorted(STAND)

axes = stand.need(stand.load(), 'imu', 'imu')
tilt = gait.Tilt(stand.MPU6050(4), axes, 0.3)
for _ in range(50):
    tilt.update(); time.sleep(0.01)
p0, r0, _ = tilt.update()
print(f"start pitch {p0:+.1f} roll {r0:+.1f}  limit +-{LIMIT}  profile {PROFILE} lean {LEAN} kp {KP} kd {KD} nk {NK} nkd {NKD} hr {HR}", flush=True)


class Fall(Exception):
    pass


def watch(tag, st):
    p, r, rate = tilt.update()
    st['pmin'] = min(st['pmin'], p); st['pmax'] = max(st['pmax'], p)
    st['rmin'] = min(st['rmin'], r); st['rmax'] = max(st['rmax'], r)
    if abs(p - p0) > LIMIT or abs(r - r0) > LIMIT:
        raise Fall(f"{tag}: pitch {p:+.1f} roll {r:+.1f} (start {p0:+.1f}/{r0:+.1f})")


def damp(cmd, on):
    """Ankle damping like gait.py stand: lean back -> toes up. Returns commands with ankle offset."""
    global rate_f
    rate_f += 0.3 * (tilt.rate - rate_f)
    if not on or not (KP or KD):
        return cmd, 0.0
    r_in = math.copysign(max(0.0, abs(rate_f) - 5.0), rate_f)
    fix = max(-6.0, min(6.0, KP * (tilt.pitch - p0) + KD * r_in))
    out = dict(cmd)
    for sid, sign in ANKLE.items():
        out[sid] = round(cmd[sid] + sign * (-fix) * STEPS_DEG)
    return out, fix


def head_cb(on):
    """Neck/head counterbalance targets: ({15: steps}, {14: steps, 12: steps}, neck_deg)."""
    if not on or not HEAD_ON:
        return {15: HC[15]}, {14: HC[14], 12: HC[12]}, 0.0
    e = tilt.pitch - p0                                  # - = tipped back
    r_in = math.copysign(max(0.0, abs(rate_f) - 5.0), rate_f)
    nd = max(-10.0, min(10.0, -NK * e - NKD * r_in))     # + = nose down / head forward (15 +)
    rd = max(-8.0, min(8.0, HR * (tilt.roll - r0)))      # roll + = leans to its left -> head to its right (12 +)
    return ({15: round(HC[15] + nd * STEPS_DEG)},
            {14: round(max(190, min(595, HC[14] + nd * HD))), 12: round(max(300, min(445, HC[12] + rd * HD)))}, nd)


def move(b, start, goal, secs, tag):
    st = dict(pmin=99, pmax=-99, rmin=99, rmax=-99)
    hp = []; hr = []; fixes = []; necks = []
    n = max(1, int(secs * 50)); t = time.monotonic()
    cur = dict(start)
    try:
        for k in range(1, n + 1):
            s_ = k / n
            f = s_**3 * (10 - 15 * s_ + 6 * s_ * s_) if PROFILE == 'mj' else 0.5 - 0.5 * math.cos(math.pi * s_)
            cur = {i: round(start[i] + (goal[i] - start[i]) * f) for i in IDS}
            if LEAN and tag == 'up':
                bump = LEAN * STEPS_DEG * math.sin(math.pi * s_) ** 2
                cur[9] = round(cur[9] + bump); cur[7] = round(cur[7] - bump)
            send, fx = damp(cur, tag == 'up' and s_ > 0.75)
            if HEAD_ON:
                nk, hdc, nd = head_cb(tag == 'up' and s_ > 0.75); send.update(nk); H.sync_move(hdc, speed=0)
                if tag == 'up' and s_ > 0.75: necks.append(nd)
            b.sync_move(send, speed=4000, acc=0)
            watch(tag, st)
            t += 0.02; time.sleep(max(0, t - time.monotonic()))
        end = time.monotonic() + HOLD
        while time.monotonic() < end:
            watch(tag + ' hold', st); hp.append(tilt.pitch); hr.append(tilt.roll)
            send, fx = damp(goal, tag == 'up')
            if HEAD_ON:
                nk, hdc, nd = head_cb(tag == 'up'); send.update(nk); H.sync_move(hdc, speed=0)
                if tag == 'up': necks.append(nd)
            if tag == 'up' and (KP or KD or HEAD_ON):
                b.sync_move(send, speed=4000, acc=0); fixes.append(fx)
            time.sleep(0.02)
        if tag == 'up' and (KP or KD or HEAD_ON):   # ease ankles (and neck/head) back to the plain pose
            g2 = dict(goal)
            if HEAD_ON:
                g2[15] = HC[15]; H.sync_move({14: HC[14], 12: HC[12]}, speed=120)
            b.sync_move(g2, speed=300, acc=0)
    except Fall:
        here = {i: stand.read_pos(b, i) or cur[i] for i in IDS}
        b.sync_move(here, speed=1000, acc=0)          # freeze where it is
        raise
    finally:
        print(f"  {tag:7s} pitch {st['pmin']:+6.1f}..{st['pmax']:+6.1f}  roll {st['rmin']:+6.1f}..{st['rmax']:+6.1f}"
              + (f"  | hold wobble p-p pitch {max(hp)-min(hp):.1f} roll {max(hr)-min(hr):.1f}" if hp else "")
              + (f" ankle fix {min(fixes):+.1f}..{max(fixes):+.1f}" if fixes else "")
              + (f" neck {min(necks):+.1f}..{max(necks):+.1f}" if necks else ""), flush=True)
    return goal


from scs0009 import SCS0009
H = SCS0009('/dev/ttyS5')
with ST3215('/dev/ttyS3') as b:
    if HEAD_ON:
        b.torque(15, True)
        for i in (12, 14): H.torque(i, True)
    now = {i: stand.read_pos(b, i) for i in IDS}
    for i in IDS:
        b.torque(i, True)
    pos = now
    try:
        # if not already standing, stand first
        if max(abs(now[i] - STAND[i]) for i in IDS) > 40:
            pos = move(b, now, STAND, up_s, 'to stand')
        for r in range(1, reps + 1):
            print(f"situp {r}/{reps}", flush=True)
            pos = move(b, pos, CROUCH, down_s, 'down')
            pos = move(b, pos, STAND, up_s, 'up')
        print(f"DONE {reps} situps, standing, torque on", flush=True)
    except Fall as e:
        print(f"STOPPED (tilt limit) - {e}; legs frozen, torque on", flush=True)
    loads = []
    for i in IDS:
        s = b.status(i)
        if s:
            v = s['load'] & 1023; loads.append(f"{i}:{(-v if s['load'] & 1024 else v) / 10:+.0f}%/{s['temp']}C")
    print("loads/temps " + " ".join(loads), flush=True)

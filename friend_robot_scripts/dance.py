"""Dance on the spot, feet planted, NO backward body shift (robot tips back easily):
knee bounce every beat + side sway (one side per beat) + head groove (tilt with the sway,
small nod up on each bounce, slow look left/right). IMU guard 8 deg -> glide to stand and stop.
Usage: dance.py [beats=16] [beat_s=0.7] [size=1.0]
Sing along: SONG=~/audio/jingle_bells.wav python3 dance.py 34
  plays the song on the Bluetooth mini speaker at the bt_audio.py volume (BUILTIN=1 = built-in speaker) and opens the mouth (servo 11) on every note
  (note times from the matching *_notes.json); the bounce falls on every 2nd note."""
import sys, time, json, math, os, subprocess
sys.path.insert(0, '/home/radxa/robot_scripts')
import stand, gait
from st3215 import ST3215
from scs0009 import SCS0009
import bt_audio

BEATS = int(sys.argv[1]) if len(sys.argv) > 1 else 16
BEAT = float(sys.argv[2]) if len(sys.argv) > 2 else 0.7
SIZE = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
BOB, SWAY, W = 6.0 * SIZE, 3.5 * SIZE, 60.0            # mm, deg, hip width mm
FWD = 0.0 * SIZE        # mm forward at the bottom of each bounce: TESTED 5 mm = WORSE (pitch -10.4..-0.4 vs -8.9..-2.2), so off
H_ROLL, H_NOD, H_YAW = 8.0 * SIZE, 5.0 * SIZE, 18.0 * SIZE   # head degrees
RS = '/home/radxa/robot_scripts/'
STAND = {int(k): v for k, v in json.load(open(RS + 'stand_pose_sym.json'))['pose'].items()}
HC = {int(k): v for k, v in json.load(open(RS + 'head_pose_centered.json'))['pose'].items()}
HD = 1024 / 300
geo = gait.load_settings()
axes = stand.need(stand.load(), 'imu', 'imu')
tilt = gait.Tilt(stand.MPU6050(4), axes, 0.3)


def legs(roll, lower, x=0.0):
    """x mm: + = body back (feet forward), - = body forward"""
    dz = W / 2 * math.sin(math.radians(roll))
    g = gait.targets(STAND, geo, roll, {"left": (x, -dz + lower), "right": (x, dz + lower)},
                     {"left": 0, "right": 0})
    return {i: g[i] for i in STAND}


SONG = os.environ.get("SONG")
NOTES = []
if SONG:
    SONG = os.path.expanduser(SONG)
    NOTES = json.load(open(SONG.rsplit(".", 1)[0] + "_notes.json"))["notes"]
MOUTH_SHUT, MOUTH_OPEN = 202, 172                          # servo 11 (open stop ~164)


def mouth(t):
    """0..1 open: opens at each note start, closes over the note (max 0.3 s)"""
    for st, d in NOTES:
        if st <= t < st + d:
            return max(0.0, 1 - (t - st) / min(d, 0.3))
    return 0.0


def head(roll, nod, yaw, m=0.0):
    """degrees: roll + = robot's right, nod + = nose up, yaw + = robot's right (raw servo + directions)"""
    return {12: round(HC[12] + roll * HD), 14: round(min(595, max(190, HC[14] + nod * HD))),
            13: round(HC[13] + yaw * HD),
            11: round(MOUTH_SHUT + (MOUTH_OPEN - MOUTH_SHUT) * m) if SONG else HC[11]}


for _ in range(40):
    tilt.update(); time.sleep(0.01)
p0, r0, _ = tilt.update()
print(f"start pitch {p0:+.1f} roll {r0:+.1f} | {BEATS} beats of {BEAT}s, size {SIZE}", flush=True)
with ST3215('/dev/ttyS3') as b, SCS0009('/dev/ttyS5') as h:
    stand.ramp(b, STAND, 0.8)
    for i in (11, 12, 13, 14):
        h.torque(i, True)
    T = BEATS * BEAT
    pmin = pmax = p0; rmin = rmax = r0
    player = None
    if SONG:
        player, delay, name = bt_audio.play(SONG, bool(os.environ.get("BUILTIN")))
        time.sleep(delay)                                  # so mouth and bounce match the sound
        print("output:", name, flush=True)
    t0 = time.monotonic()
    try:
        while (t := time.monotonic() - t0) < T:
            e = min(1.0, t / BEAT, (T - t) / BEAT)            # ease in / out over one beat
            e = 0.5 - 0.5 * math.cos(math.pi * e)
            bt = t / BEAT
            lower = BOB * (1 - math.cos(2 * math.pi * bt)) / 2          # dip once per beat
            roll = SWAY * math.sin(math.pi * bt)                         # one side per beat
            fwd = -FWD * lower / max(BOB, 1e-6)                          # forward as it dips
            b.sync_move(legs(roll * e, lower * e, fwd * e), speed=3000, acc=0)
            h.sync_move(head(H_ROLL * math.sin(math.pi * bt) * e,
                             H_NOD * (1 - math.cos(2 * math.pi * bt)) / 2 * e,
                             H_YAW * math.sin(math.pi * bt / 4) * e, mouth(t)), speed=0)
            p, r, _ = tilt.update()
            pmin, pmax, rmin, rmax = min(pmin, p), max(pmax, p), min(rmin, r), max(rmax, r)
            if abs(p - p0) > 8 or abs(r - r0) > 8:
                print(f"STOPPED: tilt {p:+.1f}/{r:+.1f}", flush=True)
                break
            time.sleep(0.02)
    finally:
        if player and player.poll() is None:
            player.terminate()
        stand.ramp(b, STAND, 0.6)
        h.sync_move(head(0, 0, 0), speed=150)
        time.sleep(0.5)
print(f"dance done: pitch {pmin:+.1f}..{pmax:+.1f}  roll {rmin:+.1f}..{rmax:+.1f}", flush=True)

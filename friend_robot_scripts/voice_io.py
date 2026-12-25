"""Robot side of a conversation (started over SSH by chat_name.py on the laptop). No beeps.
stdout: raw headphone mic, s16le 8 kHz mono, all the time EXCEPT while the robot is speaking
        (so it never hears itself); one whole-packet-aligned MARK is sent when it has finished speaking.
stdin : 4-byte little-endian length + wav bytes = say this on the mini speaker with the mouth moving; EOF = quit.
The mic link is CLOSED while speaking (it makes the speaker break up) and reopened in ~0.1 s after.
--robotmic: robot's own I2S mic + Bluetooth speaker, headphones disconnected.
--builtin: robot's own I2S mic + speaker instead (mic then sent at 16 kHz; wav must be 48 kHz, same clock as the mic).
Order: speaker first, then headphones (bt_audio.py / bt_mic.py)."""
import io, math, struct, subprocess, sys, threading, time, wave
sys.path.insert(0, '/home/radxa/robot_scripts')
import bt_audio, bt_mic
from scs0009 import SCS0009
CLOSED, OPEN = 202, 170
BUILTIN = '--builtin' in sys.argv                # built-in speaker
OWNMIC, CARD = BUILTIN or '--robotmic' in sys.argv, 'CARD=microducki2s3,DEV=0'
MARK = b'\x01\x80\xff\x7f' * 40                  # 160 bytes no real sound contains
speaking, mic_off = threading.Event(), threading.Event()


def builtin_mic():
    """I2S mic: 48 kHz, left channel only -> 16 kHz s16. The first 0.6 s is a start-up burst, dropped."""
    import numpy as np
    k = np.arange(48) - 23.5; fir = np.sinc(k * 14000 / 48000) * np.hamming(48); fir /= fir.sum()
    p = subprocess.Popen(['arecord', '-q', '-D', 'hw:' + CARD, '-f', 'S32_LE', '-c', '2', '-r', '48000', '-t', 'raw'], stdout=subprocess.PIPE)
    try:
        p.stdout.read(48000 * 8 * 6 // 10); tail = np.zeros(47)
        while True:
            b = p.stdout.read(960 * 8)
            if len(b) < 960 * 8: raise SystemExit('built-in microphone stopped')
            x = np.concatenate([tail, np.frombuffer(b, '<i4')[::2] / 16384.0]); tail = x[-47:]
            yield np.clip(np.convolve(x, fir, 'valid')[::3], -32000, 32000).astype('<i2').tobytes()
    finally:
        p.kill(); p.wait()


def pause_speaker(on):
    """Stop the speaker's silent stream while listening: mic + speaker together overload Bluetooth."""
    if OWNMIC: return                            # nothing to protect: no Bluetooth mic
    s = bt_audio._sink()
    if s: subprocess.run(['pactl', 'suspend-sink', s, '1' if on else '0'])


def say(h, data):
    w = wave.open(io.BytesIO(data)); sr, n = w.getframerate(), w.getnframes()
    x = struct.unpack('<%dh' % n, w.readframes(n)); hop = sr // 50
    env = [math.sqrt(sum(v * v for v in x[i:i + hop]) / hop) for i in range(0, n, hop)]
    pk = sorted(env)[int(len(env) * 0.95)] or 1
    open('/tmp/voice_io.wav', 'wb').write(data)
    p, delay, name = bt_audio.play('/tmp/voice_io.wav', BUILTIN)
    time.sleep(delay); t0, lvl = time.monotonic(), 0.0
    for k, e in enumerate(env):
        t = min(1.0, e / pk); t = 0.0 if t < 0.12 else t
        lvl += (0.6 if t > lvl else 0.35) * (t - lvl)
        h.move(11, round(CLOSED - lvl * (CLOSED - OPEN)), speed=0)
        d = t0 + (k + 1) * 0.02 - time.monotonic()
        if d > 0: time.sleep(d)
    if p.wait(): print('PLAYBACK FAILED', file=sys.stderr, flush=True)
    print('spoke %.2f to %.2f' % (time.time() - (time.monotonic() - t0), time.time()), file=sys.stderr, flush=True); h.move(11, CLOSED, speed=200)
    print('said on', name, file=sys.stderr, flush=True)


def talker():
    f = sys.stdin.buffer
    try:
        with SCS0009('/dev/ttyS5') as h:
            h.torque(11, True)
            while True:
                b = f.read(4)
                if len(b) < 4: break
                data = f.read(struct.unpack('<I', b)[0])
                speaking.set(); OWNMIC or mic_off.wait(3)
                try: say(h, data)
                finally:
                    time.sleep(0.25); pause_speaker(True); speaking.clear()
    finally:
        quit_.set()


quit_ = threading.Event()
out = sys.stdout.buffer
if OWNMIC and not BUILTIN:
    subprocess.run(['bluetoothctl', 'disconnect', bt_audio.HEADPHONES], stdout=subprocess.DEVNULL)
    if not bt_audio.speaker(): raise SystemExit('mini speaker not connected')
mic = builtin_mic() if OWNMIC else bt_mic.packets()
next(mic)                                        # proves the mic is live before anything is said
print('READY', file=sys.stderr, flush=True)
threading.Thread(target=talker, daemon=True).start()
try:
    was = False
    for p in mic if OWNMIC else ():             # own mic keeps running; what it hears while speaking is dropped
        if quit_.is_set(): break
        if speaking.is_set(): was = True; continue
        if was: was = False; out.write(MARK)
        out.write(p); out.flush()
    while not quit_.is_set():
        for p in mic:
            if speaking.is_set() or quit_.is_set(): break
            out.write(p); out.flush()
        mic.close(); mic_off.set()
        while speaking.is_set() and not quit_.is_set(): time.sleep(0.01)
        if quit_.is_set(): break
        mic_off.clear(); t = time.monotonic()
        mic = bt_mic.packets(check=False); next(mic)
        print('listening again after %.2f s' % (time.monotonic() - t), file=sys.stderr, flush=True)
        out.write(MARK); out.flush()
except BrokenPipeError:
    pass
finally:
    mic.close(); pause_speaker(False)

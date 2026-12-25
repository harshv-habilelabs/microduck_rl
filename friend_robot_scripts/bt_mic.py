"""Read the Sony WH-CH520 Bluetooth headphone mic directly (8 kHz, 16-bit, mono).
Usage: bt_mic.py SECONDS out.wav      record to a wav
       bt_mic.py SECONDS out.wav 'CMD'  same, but runs CMD (a beep) once the mic is live; recording starts after it
       bt_mic.py stream               raw s16le 8 kHz on stdout until killed (for a listener)
Why not parec/arecord: PulseAudio 14 reads only 48 of every 120-byte Bluetooth packet = 60 % of the speech lost
(measured 2026-12-23). The headphones must be connected and PulseAudio must not be using their mic."""
import bt_audio, math, re, socket, subprocess, sys, time, wave, struct
MAC, RATE = 'BC:2B:E1:2A:91:62', 8000


def drop_link(mac=MAC):
    """Really close the mic's radio link. Closing the socket leaves it open, and while it is open the mini speaker
    breaks up (measured 2026-12-23: 3 gaps in 15 s and lower quality, none when closed). Takes ~0.1 s, reopening too."""
    out = subprocess.run(['hcitool', 'con'], capture_output=True, text=True).stdout
    for h in re.findall(r'SCO ' + mac + r' handle (\d+)', out):
        subprocess.run(['sudo', '-S', 'hcitool', 'cmd', '0x01', '0x0006', '0x%02x' % (int(h) & 255), '0x%02x' % (int(h) >> 8), '0x13'],
                       input='radxa\n', text=True, capture_output=True)


def packets(mac=MAC, check=True):
    if check and not bt_audio.speaker():                 # speaker first, then the headphones
        print('mini speaker not connected, using the mic only', file=sys.stderr)
    if check and not bt_audio.headphones():
        raise SystemExit('headphones not connected (switched on? connected to the phone/laptop?)')
    drop_link(mac)                             # a stale link from an earlier run would make it busy
    for left in (2, 1, 0):
        s = socket.socket(socket.AF_BLUETOOTH, socket.SOCK_SEQPACKET, socket.BTPROTO_SCO)
        s.settimeout(6)
        try:
            s.connect(mac.encode()); break
        except OSError as e:                   # stale audio link left open (EBUSY) or not connected
            s.close()
            if not left:
                raise
            print(f'mic not free ({e.strerror or e}), reconnecting the headphones', file=sys.stderr)
            for c in ('disconnect', 'connect'):
                try: subprocess.run(['bluetoothctl', c, mac], stdout=subprocess.DEVNULL, timeout=9)
                except subprocess.TimeoutExpired: pass
                time.sleep(1.5)
    try:
        while True:
            p = s.recv(1024)
            if not p:
                return
            s.send(bytes(len(p)))              # silence back to the headphones keeps the link timed
            yield p
    finally:
        drop_link(mac); s.close()


def boost(x, target=4500.0, most=40.0):
    """Gain set by the SPEECH level (median of the frames well above the noise), so one click cannot keep
    the voice quiet; loud peaks are rounded off smoothly instead of clipping. Returns (samples, gain, level)."""
    fr = [math.sqrt(sum(v * v for v in x[i:i + 160]) / 160) for i in range(0, len(x) - 159, 160)]   # 20 ms
    if not fr:
        return list(x), 1.0, 0.0
    noise = sorted(fr)[len(fr) // 5]
    talk = sorted(f for f in fr if f > max(3 * noise, 25))
    if len(talk) < 10:                         # under 0.2 s of sound: nothing worth boosting
        return list(x), 1.0, 0.0
    lvl = talk[len(talk) // 2]; g = max(1.0, min(most, target / lvl)); K = 20000.0
    def lim(v):
        a = abs(v)
        return int(v if a <= K else math.copysign(K + 12000 * math.tanh((a - K) / 12000), v))
    return [lim(v * g) for v in x], g, lvl


if __name__ == '__main__':
    if sys.argv[1] == 'stream':
        for p in packets():
            sys.stdout.buffer.write(p); sys.stdout.buffer.flush()
    else:
        want, data = int(float(sys.argv[1]) * RATE) * 2, bytearray()
        cue = None
        for p in packets():
            if len(sys.argv) > 3:
                cue = cue or subprocess.Popen(sys.argv[3], shell=True)
                if cue.poll() is None:
                    continue
            data += p
            if len(data) >= want:
                break
        n = len(data) // 2; x = struct.unpack('<%dh' % n, data[:n * 2])
        y, g, lvl = boost(x)
        with wave.open(sys.argv[2], 'wb') as w:
            w.setparams((1, 2, RATE, 0, 'NONE', '')); w.writeframes(struct.pack('<%dh' % n, *y))
        print(f'recorded {n / RATE:.1f} s, speech level {lvl:.0f}, peak {max(map(abs, x), default=0)}, gain x{g:.1f}')

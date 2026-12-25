"""Default robot sound (user, 2026-12-23): voice OUT = Bluetooth "mini speaker", mic IN = Sony WH-CH520 (bt_mic.py).
Volume is capped at VOLUME (50 %, user 2026-12-23) unless the user asks for louder.
  play(file) -> (Popen, delay_s, name); start the mouth delay_s after it, so lips and sound match.
Test: bt_audio.py            connects speaker, then headphones, prints their state, no sound."""
import subprocess, time
SPEAKER, HEADPHONES = '30:21:88:AC:95:CD', 'BC:2B:E1:2A:91:62'
VOLUME = 50                    # percent
BT_DELAY = 0.30                # Bluetooth: sound comes out this long after paplay starts


def _run(*c, t=10):
    try:
        return subprocess.run(c, capture_output=True, text=True, timeout=t).stdout
    except subprocess.TimeoutExpired:
        return ''


def _sink():
    want = 'bluez_sink.' + SPEAKER.replace(':', '_') + '.a2dp_sink'      # never the headphones
    return next((l.split()[1] for l in _run('pactl', 'list', 'short', 'sinks').splitlines() if want in l), None)


def _connected(mac):
    return 'Connected: yes' in _run('bluetoothctl', 'info', mac)


def speaker(tries=3):
    """Sink name of the mini speaker at VOLUME, connecting it if needed; None if it is not there.
    Speaker always goes FIRST (after the headphones it gets no music mode); nothing autoconnects (untrusted)."""
    s, had = _sink(), False
    for _ in range(tries):
        if s: break
        if _connected(HEADPHONES):
            had = True; _run('bluetoothctl', 'disconnect', HEADPHONES)
        if _connected(SPEAKER):
            _run('bluetoothctl', 'disconnect', SPEAKER); time.sleep(1)
        _run('bluetoothctl', 'connect', SPEAKER)
        for _ in range(6):
            s = _sink()
            if s: break
            time.sleep(0.5)
    if s:
        _run('pactl', 'suspend-sink', s, '0')            # voice_io.py pauses it while listening
        _run('pactl', 'set-sink-volume', s, f'{VOLUME}%')
    if had: headphones()
    return s


def headphones(tries=2):
    """Connect the headphones (mic) if needed. Call speaker() before this."""
    for _ in range(tries):
        if _connected(HEADPHONES): return True
        _run('bluetoothctl', 'connect', HEADPHONES); time.sleep(1)
    return _connected(HEADPHONES)


def play(path, builtin=False):
    if builtin:                # built-in I2S speaker: has NO volume control, only on request
        return subprocess.Popen(['aplay', '-q', '-D', 'plughw:CARD=microducki2s3,DEV=0', path]), 0.06, 'built-in speaker'
    s = speaker()
    if not s:
        raise SystemExit('mini speaker not connected - not speaking (is it switched on?)')
    return subprocess.Popen(['paplay', '-d', s, path]), BT_DELAY, 'mini speaker %d%%' % VOLUME


if __name__ == '__main__':
    print('1 speaker:', speaker() or 'NOT CONNECTED')
    print('2 headphones:', 'connected' if headphones() else 'NOT CONNECTED')

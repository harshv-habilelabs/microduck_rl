"""python3 cut_now.py: the STOP button. Cuts the motors NOW (the duck goes limp where it is), whatever our program is doing.
1. tells a running harness.py to cut (it does so in its next 20 ms tick, then closes its log)   2. sends 'torque off' to all servos itself
3. a harness.py that does not obey within 0.6 s is killed, then 'torque off' again   4. reads the servos back and says what it found.
So it also works when the program hangs, waits at a question, or is gone and left the servos stiff. It stops only OUR program (harness.py)."""
import os, select, signal, subprocess, sys, termios, time
CUT, DONE = "/tmp/harness_cut", "/tmp/harness_cut_done"
PORTS = os.environ.get("CUT_PORTS", "/dev/ttyS3,/dev/ttyS5").split(",")
IDS = ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15], [11, 12, 13, 14])


def packet(sid, instr, *params):
    body = [sid, len(params) + 2, instr, *params]
    return bytes([0xFF, 0xFF, *body, ~sum(body) & 0xFF])


OFF = packet(0xFE, 3, 40, 0)                 # to every servo at once: register 40 (torque on/off) = 0


def open_port(p):
    try:
        f = os.open(p, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK); a = termios.tcgetattr(f)
        a[0] = a[1] = a[3] = 0; a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
        if hasattr(termios, "B1000000"): a[4] = a[5] = termios.B1000000
        termios.tcsetattr(f, termios.TCSANOW, a); return f
    except (OSError, termios.error) as e:
        print(f"cannot open {p}: {e}", flush=True)


def off(fs, times=3):
    for _ in range(times):
        for f in fs:
            try: os.write(f, OFF)
            except (OSError, TypeError): pass
        time.sleep(0.003)


def pids():
    res = []                                # only a python that RUNS harness.py, not a shell that merely mentions it
    for l in subprocess.run(["ps", "-A", "-o", "pid=,args="], capture_output=True, text=True).stdout.splitlines():
        w = l.split()
        if len(w) > 2 and "python" in os.path.basename(w[1]).lower() and any(os.path.basename(x) == "harness.py" for x in w[2:6]): res.append(int(w[0]))
    return res


def send(sig):
    for p in pids():
        try: os.kill(p, sig)
        except OSError: pass


def torque_of(f, sid):
    """0 = off, 1 = on, None = no answer (three looks)"""
    for _ in range(3):
        try:
            termios.tcflush(f, termios.TCIFLUSH); os.write(f, packet(sid, 2, 40, 1)); b, t = b"", time.monotonic()
            while time.monotonic() - t < 0.03:
                if select.select([f], [], [], 0.01)[0]: b += os.read(f, 64)
                i = b.find(bytes([0xFF, 0xFF, sid, 3]))
                if i >= 0 and len(b) >= i + 7 and (~sum(b[i + 2:i + 6]) & 0xFF) == b[i + 6]: return b[i + 5]
        except (OSError, TypeError, termios.error): return None


if __name__ == "__main__":
    t0 = time.monotonic()
    if os.path.exists(DONE): os.remove(DONE)
    open(CUT, "w").close(); fs = [open_port(p) for p in PORTS]; off(fs); asked = killed = False
    while pids():
        t = time.monotonic() - t0
        if os.path.exists(DONE):
            if t > 6: break                  # motors are off already; it is only writing its log
        elif t > 0.6: send(signal.SIGKILL); killed = True
        elif t > 0.15 and not asked: send(signal.SIGINT); asked = True      # wakes it if it waits at a question
        if not os.path.exists(DONE): off(fs, 1)
        time.sleep(0.02)
    off(fs, 5)
    for f_, ids in zip(fs, IDS):             # one that still says 'on' is told again by name
        for i in ids if f_ is not None else ():
            for _ in range(3):
                if torque_of(f_, i) != 1: break
                os.write(f_, packet(i, 3, 40, 0)); time.sleep(0.005)
    st = {i: (torque_of(f_, i) if f_ is not None else None) for f_, ids in zip(fs, IDS) for i in ids}
    os.remove(CUT)
    on, mute = [i for i, v in st.items() if v == 1], [i for i, v in st.items() if v is None]
    print(("MOTORS OFF" if not on and not mute else "NOT SURE: SWITCH OFF THE SERVO POWER") + f" ({time.monotonic() - t0:.2f} s"
          + (", our program did not obey and was killed" if killed else "") + ")" + (f"; still ON: {on}" if on else "") + (f"; no answer: {mute}" if mute else ""), flush=True)
    sys.exit(1 if on or mute else 0)

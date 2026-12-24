"""python3 run_when_free.py <harness.py arguments>: wait until no other program holds the servo lines, then become harness.py.
The live viewer lets go of the lines by itself as soon as it sees this program. Anything else that keeps them: refuse, touch nothing."""
import os
import sys
import time

PORTS = ("/dev/ttyS3", "/dev/ttyS5")


def holders():
    res = {}
    for d in os.listdir("/proc"):
        if d.isdigit() and int(d) != os.getpid():
            try:
                fds = [os.readlink(f"/proc/{d}/fd/{f}") for f in os.listdir(f"/proc/{d}/fd")]
                if any(p in fds for p in PORTS):
                    res[d] = open(f"/proc/{d}/cmdline").read().replace("\0", " ").strip()[:80]
            except OSError:
                pass
    return res


if __name__ == "__main__":
    t0, free = time.monotonic(), 0
    while free < 5:                      # free for 5 looks in a row (0.5 s)
        h = holders()
        free = 0 if h else free + 1
        if time.monotonic() - t0 > 6:
            print("NOT STARTED: another program is using the servo lines:", h, flush=True)
            sys.exit(4)
        time.sleep(0.1)
    print("servo lines free, starting", flush=True)
    here = os.path.dirname(os.path.abspath(__file__))
    os.execv(sys.executable, [sys.executable, os.path.join(here, "harness.py")] + sys.argv[1:])

"""CPU health for the harness: temperature, frequency, per-core load, free RAM (Linux /sys and /proc; {} elsewhere),
and pinning the control loop to its cores with real-time priority.

Why: 2026-12-21 07:13 the char run held 50.0 Hz for 3 min, then ~38 Hz for the rest (reads and writes both 1.7x
slower at once: the CPU, not the bus). A 50 Hz policy does not survive 38 Hz, and a vision process will share the CPU.
"""
from __future__ import annotations

import glob
import os


def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


class CpuWatch:
    def __init__(self, root=""):
        self.root = root
        self._prev = None

    def _stat(self):
        s = _read(self.root + "/proc/stat")
        if not s:
            return None
        out = {}
        for line in s.splitlines():
            p = line.split()
            if p and p[0].startswith("cpu") and p[0] != "cpu":
                v = [int(x) for x in p[1:]]
                idle = v[3] + (v[4] if len(v) > 4 else 0)
                out[p[0]] = (sum(v), idle)
        return out

    def sample(self):
        """{temp_c: {zone: C}, mhz: {cpuN: MHz}, load_pct: {cpuN: %} (since the last sample), mem_avail_mb, throttled}."""
        r = {}
        temps = {}
        for z in sorted(glob.glob(self.root + "/sys/class/thermal/thermal_zone*")):
            t, ty = _read(z + "/temp"), _read(z + "/type")
            if t and t.lstrip("-").isdigit():
                temps[ty or os.path.basename(z)] = round(int(t) / 1000.0, 1)
        if temps:
            r["temp_c"] = temps
        mhz, maxmhz = {}, {}
        for c in sorted(glob.glob(self.root + "/sys/devices/system/cpu/cpu[0-9]*")):
            f, fm = _read(c + "/cpufreq/scaling_cur_freq"), _read(c + "/cpufreq/cpuinfo_max_freq")
            if f and f.isdigit():
                mhz[os.path.basename(c)] = int(f) // 1000
            if fm and fm.isdigit():
                maxmhz[os.path.basename(c)] = int(fm) // 1000
        if mhz:
            r["mhz"] = mhz
            r["throttled"] = any(mhz[k] < 0.9 * maxmhz.get(k, mhz[k]) for k in mhz)
        st = self._stat()
        if st is not None:
            if self._prev is not None:
                r["load_pct"] = {k: round(100.0 * (1 - (st[k][1] - self._prev[k][1]) / max(1, st[k][0] - self._prev[k][0])), 0)
                                 for k in st if k in self._prev}
            self._prev = st
        mem = _read(self.root + "/proc/meminfo")
        if mem:
            for line in mem.splitlines():
                if line.startswith("MemAvailable:"):
                    r["mem_avail_mb"] = int(line.split()[1]) // 1024
        return r


def pin_realtime(cores=(0, 1, 2), prio=50):
    """Pin this process (and the threads it starts later) to `cores` and ask for SCHED_FIFO. -> (ok, text).
    SCHED_FIFO needs root or CAP_SYS_NICE on the python binary (a one-time `sudo setcap cap_sys_nice+ep <python>`,
    a system change: only with the user's go). Affinity alone works without it."""
    notes, ok = [], True
    if not hasattr(os, "sched_setaffinity"):
        return False, "no sched_setaffinity here (not Linux): not pinned"
    try:
        have = os.sched_getaffinity(0)
        want = {c for c in cores if c in have} or have
        os.sched_setaffinity(0, want)
        notes.append(f"cores {sorted(want)}")
    except OSError as e:
        ok = False
        notes.append(f"affinity failed ({e})")
    try:
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(prio))
        notes.append(f"SCHED_FIFO {prio}")
    except (OSError, AttributeError) as e:
        ok = False
        notes.append(f"SCHED_FIFO refused ({e}); normal priority. Fix: sudo setcap cap_sys_nice+ep "
                     "$(readlink -f $(which python3))")
    return ok, ", ".join(notes)

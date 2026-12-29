"""Fast MPU6050 reader in its own process: the ONLY thing that talks to the IMU while it runs. Touches no servo.

    python3 imu_fast.py --probe 5         # on the robot, servos untouched: what rate does it really reach? (restores the registers)

Why a FIFO at 500 Hz and not 1 kHz: one 14-byte register read takes 2.3 ms on the robot (median of play_20261223_131823), i.e. the
I2C bus runs at about 100 kHz, ~11 bytes/ms at best. Accel + gyro is 12 bytes: 1 kHz does not fit, 500 Hz uses about half
the bus. (A 400 kHz bus would need a device-tree change on the Radxa: not done.) Filter 184 / 188 Hz instead of 44.

  worker process (core 3): polls the FIFO every ~4 ms, writes every raw sample to <run>_imu.bin, low-passes a copy to
        44 Hz in software (what the control loop has always had) and publishes the newest in shared memory (seqlock).
  control loop: FastImu.read() copies the newest sample, ~10 us, no bus. Sample older than STALE_S or worker gone ->
        the worker is stopped and the old direct reader takes over by itself; the run goes on.
Clock: time.monotonic(), the full log's clock (its t0 is in the header), so both files share one time axis.
"""
from __future__ import annotations

import argparse
import json
import math
import mmap
import os
import signal
import struct
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REC = np.dtype([("t", "<f8"), ("a", "<i2", 3), ("g", "<i2", 3), ("gap", "<u4")])   # chip axes, raw counts; gap = overflows so far
A_LSB, G_LSB = 4096.0, 65.5          # +-8 g (a landing can pass 4 g), +-500 deg/s
SHM = struct.Struct("<Qd6dQQQ")      # seq, t of the sample, filtered a (g) and g (deg/s), samples, overflows, I2C errors
SAVE = (0x19, 0x1A, 0x1B, 0x1C, 0x23, 0x6A, 0x6B)
STALE_S, LP_HZ = 0.06, 44.0


# ------------------------------------------------------------------ chip
class Chip:
    def __init__(self, bus, addr):
        import smbus2
        self.i2c, self.msg = smbus2.SMBus(bus), smbus2.i2c_msg
        self.addr = addr

    def w(self, reg, v):
        self.i2c.write_byte_data(self.addr, reg, v)

    def r(self, reg, n):
        rd = self.msg.read(self.addr, n)
        self.i2c.i2c_rdwr(self.msg.write(self.addr, [reg]), rd)
        return bytes(rd)


class FakeChip:
    """Mac tests: a FIFO that fills in real time at the programmed rate, on a bus as slow as the robot's."""
    BYTES_PER_S = 11000.0

    def __init__(self, bus=0, addr=0):
        self.reg = {0x19: 4, 0x1A: 3, 0x1B: 8, 0x1C: 8, 0x23: 0, 0x6A: 0, 0x6B: 0}
        self.t0, self.out, self.over = time.monotonic(), 0, 0

    def _avail(self):
        rate = 1000.0 / (1 + self.reg[0x19])
        n = int((time.monotonic() - self.t0) * rate) * 12 - self.out
        if n > 1024:
            self.over, self.out = 1, self.out + n - 1020
            n = 1020
        return n

    def w(self, reg, v):
        self.reg[reg] = v
        if reg == 0x6A and v & 0x04:
            self.t0, self.out, self.over = time.monotonic(), 0, 0

    def r(self, reg, n):
        time.sleep((n + 3) / self.BYTES_PER_S)
        if reg == 0x72:
            return struct.pack(">H", self._avail())
        if reg == 0x3A:
            v, self.over = 0x10 * self.over, 0
            return bytes([v])
        if reg == 0x74:
            k0, self.out = self.out // 12, self.out + n
            rate = 1000.0 / (1 + self.reg[0x19])
            b = b""
            for k in range(k0, k0 + n // 12):
                b += struct.pack(">6h", 0, 0, 4096, int(1000 * math.sin(2 * math.pi * 2.0 * k / rate)), 0, 0)
            return b
        return bytes([self.reg.get(reg, 0)] * n)


# ------------------------------------------------------------------ worker process
def pin(core):
    try:
        os.sched_setaffinity(0, {core})
        return f"core {core}"
    except (AttributeError, OSError) as e:
        return f"not pinned ({type(e).__name__})"


def realtime(prio):
    """SCHED_FIFO if the python binary has cap_sys_nice; else say so and go on as before."""
    try:
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(prio))
        return f"realtime {prio}"
    except (AttributeError, OSError) as e:
        return f"normal priority ({type(e).__name__})"


def worker(a):
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, signal.SIG_IGN)            # Ctrl+C belongs to the control loop; it stops us at its end
    where = pin(a.core) + (", " + realtime(a.rt) if a.rt else "")
    chip = (FakeChip if a.fake else Chip)(a.bus, a.addr)
    parent = os.getppid()
    mm = mmap.mmap(os.open(a.shm, os.O_RDWR), SHM.size)
    out = open(a.out, "xb", buffering=1 << 16)
    if chip.r(0x6B, 1)[0] & 0x40:                        # asleep after power-up: wake it, then read what to restore
        chip.w(0x6B, 0x00)
        time.sleep(0.05)
    saved = {r: chip.r(r, 1)[0] for r in SAVE}
    period = a.div / 1000.0
    out.write((json.dumps(dict(rate_hz=1000.0 / a.div, a_lsb_per_g=A_LSB, g_lsb_per_dps=G_LSB, t0_log=a.t0, axes="chip",
                               dlpf="184 Hz accel, 188 Hz gyro", registers_before={hex(k): v for k, v in saved.items()},
                               where=where, dtype=REC.descr)) + "\n").encode())
    seq = n = over = err = 0
    al = 1 - math.exp(-2 * math.pi * 1.55 * LP_HZ * period)     # two one-pole filters in a row, -3 dB together at LP_HZ
    y1 = y2 = None
    t_last = None                                            # time of the newest sample
    try:
        for reg, v in ((0x6B, 0x01), (0x1A, 0x01), (0x19, a.div - 1), (0x1B, 0x08), (0x1C, 0x10), (0x6A, 0x04), (0x23, 0x78), (0x6A, 0x40)):
            chip.w(reg, v)                                   # 0x23 0x78 = gyro xyz + accel into the FIFO, 0x6A 0x40 = FIFO on
        t_flush = time.monotonic()
        while not stop and os.getppid() == parent:
            try:
                cnt = struct.unpack(">H", chip.r(0x72, 2))[0]
                now = time.monotonic()
                if cnt >= 1000 or cnt % 12:                 # full, or half a sample: 12-byte framing may be lost -> start clean
                    if cnt >= 1000 or struct.unpack(">H", chip.r(0x72, 2))[0] % 12:
                        chip.w(0x6A, 0x44)
                        over += 1
                        t_last = None
                    continue
                k = min(cnt // 12, 20)
                if k == 0:
                    time.sleep(period)
                    continue
                raw = np.frombuffer(chip.r(0x74, 12 * k), ">i2").reshape(k, 6)
            except OSError:
                err += 1
                if err % 50 == 49:
                    time.sleep(0.02)
                chip.w(0x6A, 0x44) if err % 5 == 0 else None
                continue
            newest = now - (cnt // 12 - k) * period - 0.5 * period      # the newest of a read sample is 0..1 period old
            if t_last is not None:                           # keep an even grid, pulled slowly to the measured time
                grid = t_last + k * period
                newest = grid + 0.05 * (newest - grid) if abs(newest - grid) < 0.02 else newest
            rec = np.zeros(k, REC)
            rec["t"] = newest - period * np.arange(k - 1, -1, -1)
            rec["a"], rec["g"], rec["gap"] = raw[:, :3], raw[:, 3:], over
            t_last = newest
            out.write(rec.tobytes())
            for s in raw.tolist():                           # plain numbers: numpy on 6 values cost more than the filter itself (the friend's finding, 26 Dec)
                s = [s[0] / A_LSB, s[1] / A_LSB, s[2] / A_LSB, s[3] / G_LSB, s[4] / G_LSB, s[5] / G_LSB]
                y1 = s if y1 is None else [u + al * (v - u) for u, v in zip(y1, s)]
                y2 = y1 if y2 is None else [u + al * (v - u) for u, v in zip(y2, y1)]
            n += k
            seq += 2
            mm[:8] = struct.pack("<Q", seq - 1)              # odd = being written
            mm[8:] = SHM.pack(seq, newest, *y2, n, over, err)[8:]
            mm[:8] = struct.pack("<Q", seq)
            if now - t_flush > 0.5:
                out.flush()
                t_flush = now
            time.sleep(max(0.0, 2 * period - (time.monotonic() - now)))
    finally:
        for _ in range(3):
            try:
                chip.w(0x6A, 0x04)
                for reg in (0x23, 0x19, 0x1A, 0x1B, 0x1C, 0x6B):
                    chip.w(reg, saved[reg])
                chip.w(0x6A, saved[0x6A] & 0x40)
                ok = all(chip.r(r, 1)[0] == saved[r] for r in (0x19, 0x1A, 0x1B, 0x1C, 0x23, 0x6B))
                break
            except OSError:
                ok = False
        out.close()
        print(json.dumps(dict(samples=n, overflows=over, i2c_errors=err, restored=ok, where=where)), flush=True)


# ------------------------------------------------------------------ control-loop side
class FastImu:
    """Same read() / calibrate() as robot_io_hw.MPU6050: (accel g, gyro rad/s minus bias), chip axes."""

    def __init__(self, out, t0=0.0, bus=4, addr=0x68, div=2, core=3, rt=0, fake=False, make_direct=None, say=print):
        self.make_direct, self.say, self.direct = make_direct, say, None
        self.bias, self.report, self.worst_age, self.reads = np.zeros(3), None, 0.0, 0
        self.good = (0.0, np.zeros(3), np.zeros(3), 0, 0, 0, 0)
        d = "/dev/shm" if os.path.isdir("/dev/shm") else os.path.dirname(os.path.abspath(out))
        self.shm = os.path.join(d, f"imu_fast_{os.getpid()}_{time.monotonic_ns()}")
        with open(self.shm, "wb") as f:
            f.write(b"\0" * SHM.size)
        self.mm = mmap.mmap(os.open(self.shm, os.O_RDWR), SHM.size)
        self.p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--worker", "--shm", self.shm, "--out", out,
                                   "--bus", str(bus), "--addr", str(addr), "--div", str(div), "--core", str(core), "--rt", str(rt),
                                   "--t0", repr(float(t0))] + (["--fake"] if fake else []), stdout=subprocess.PIPE, text=True)
        t_end = time.monotonic() + 6.0
        while time.monotonic() < t_end and self.p.poll() is None and self._latest()[6] < 20:
            time.sleep(0.02)
        if self._latest()[6] < 20:
            self._fallback("it did not start")

    def _latest(self):
        for _ in range(50):
            b = self.mm[:]
            s = SHM.unpack(b)
            if s[0] % 2 == 0 and struct.unpack("<Q", self.mm[:8])[0] == s[0]:
                self.good = (s[1], np.array(s[2:5]), np.array(s[5:8]), s[0], s[9], s[10], s[8])
                return self.good
        # The writer was paused in the middle of a sample: use the one before, its own time decides whether it is still fresh.
        # (26 Dec, two runs: time 0 was returned here, read as "no new sample for 11693238 ms", and a healthy reader was dropped.)
        return self.good

    def _fallback(self, why):
        self.stop()
        self.say(f"  fast IMU reader off ({why}): the old direct reader takes over")
        if self.make_direct is None:
            raise RuntimeError(f"fast IMU reader: {why}")
        self.direct = self.make_direct()
        self.direct.bias = self.bias.copy()

    def read(self):
        if self.direct is None:
            t, a, g, *_ = self._latest()
            age = time.monotonic() - t
            if age <= STALE_S:
                self.worst_age, self.reads = max(self.worst_age, age), self.reads + 1
                return a, np.radians(g) - self.bias
            self._fallback(f"no new sample for {1000 * age:.0f} ms")
        return self.direct.read()

    def calibrate(self, seconds=1.0):
        self.bias = np.zeros(3)
        buf, t0 = [], time.monotonic()
        while time.monotonic() - t0 < seconds:
            buf.append(self.read()[1])
            time.sleep(0.005)
        self.bias = np.mean(buf, axis=0)
        if self.direct is not None:
            self.direct.bias = self.bias.copy()
        return self.bias

    def stop(self):
        """End the worker (it restores the registers) and return its report."""
        if self.p is not None:
            self.p.terminate()
            try:
                txt = self.p.communicate(timeout=1.0)[0]
            except subprocess.TimeoutExpired:
                self.p.kill()
                txt = self.p.communicate()[0]
            self.p = None
            try:
                self.report = json.loads(txt.strip().splitlines()[-1])
            except (IndexError, ValueError):
                self.report = dict(restored=False, note="the worker ended without a report")
            self.report["worst_age_ms"] = round(1000 * self.worst_age, 1)
            self.last = self._latest()
            os.unlink(self.shm)
        return self.report


def load(path):
    """-> (header, t (s on the full log's clock), accel g [n, 3], gyro deg/s [n, 3], overflow counter), chip axes."""
    with open(path, "rb") as f:
        hd = json.loads(f.readline())
        b = f.read()
    r = np.frombuffer(b[:len(b) // REC.itemsize * REC.itemsize], REC)
    return hd, r["t"] - hd["t0_log"], r["a"] / hd["a_lsb_per_g"], r["g"] / hd["g_lsb_per_dps"], r["gap"]


def summary(path):
    hd, t, a, g, gap = load(path)
    if len(t) < 50:
        return dict(samples=len(t))
    dt = np.diff(t)
    return dict(samples=len(t), seconds=round(float(t[-1] - t[0]), 2), true_rate_hz=round((len(t) - 1) / float(t[-1] - t[0]), 1),
                dt_ms_max=round(1000 * float(dt.max()), 1), overflows=int(gap[-1]), gravity_g=round(float(np.linalg.norm(a.mean(0))), 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", type=float, default=0.0, help="seconds")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--shm")
    ap.add_argument("--out")
    ap.add_argument("--bus", type=int, default=4)
    ap.add_argument("--addr", type=int, default=0x68)
    ap.add_argument("--div", type=int, default=2, help="1000 / div Hz")
    ap.add_argument("--core", type=int, default=3)
    ap.add_argument("--rt", type=int, default=0)
    ap.add_argument("--t0", type=float, default=0.0)
    a = ap.parse_args()
    if a.worker:
        return worker(a)
    if not a.probe:
        ap.error("--probe SECONDS")
    out = a.out or os.path.join(HERE, "logs" if os.path.isdir(os.path.join(HERE, "logs")) else ".", time.strftime("imuprobe_%Y%m%d_%H%M%S_imu.bin"))
    f = FastImu(out, bus=a.bus, addr=a.addr, div=a.div, core=a.core, fake=a.fake)
    t, ts = time.monotonic(), []
    while time.monotonic() - t < a.probe:
        c = time.perf_counter()
        f.read()
        ts.append(1e6 * (time.perf_counter() - c))
        time.sleep(0.02)
    print(json.dumps(dict(f.stop(), handover_us_median=round(float(np.median(ts)), 1), handover_us_max=round(max(ts), 1), file=out, **summary(out)), indent=1))


if __name__ == "__main__":
    main()

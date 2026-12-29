"""Real-robot RobotIO for harness.py: Radxa Zero 3W, ST3215 and SCS0009 on TWO UARTs, MPU6050 on I2C.

Wiring (robot_map.json "ports"; each joint names its bus):
  st  = ST3215 legs + neck  UART3_M0  pin 3 RX / 5 TX / GND 25   /dev/ttyS3
  scs = SCS0009 head        UART5_M1  pin 32 TX / 33 RX / GND 34 /dev/ttyS5 (UART5 overlay)
  MPU6050                   I2C4_M0   pin 27 SDA / 28 SCL        /dev/i2c-N (imu.i2c_bus), 0x68
UART2 (pins 8/10) is the debug console: harness.py's preflight refuses it.

Runs ONLY on the robot. Needs pyserial, smbus2 and the robot's own servo drivers next to
harness.py (or in robot_map.json bus.driver_dir):

  st3215.py   (required)  class ST3215(port, baud, timeout): ping, read, write, torque,
                          position, status, sync_move(targets, speed, acc); CENTER 2048,
                          STEPS_PER_REV 4096
  scs0009.py  (optional)  class SCS0009(port, baud): position, sync_move, torque, ping,
                          status; CENTER, STEPS_PER_REV, RANGE_DEG. Without it the head
                          joints are not driven (harness.py warns and holds them at HOME).

The SCS0009 speaks Feetech's SCS protocol: same packet frame as the ST3215's STS protocol
but multi-byte registers are BIG-endian. So every SCS0009 ID goes through scs0009.py,
never st3215.py (except ping, which has no data bytes).

Joint reads: the ST3215s (legs + neck) are read with ONE Feetech STS SYNC READ packet
(instruction 0x82; st3215.py has none, its sync_read_positions loops single reads): every
servo answers with its own status packet, in ID order. A missing or corrupt reply only
costs that joint (NaN: harness.py keeps its last value and counts the failure). At start-up
the sync read is tried once against single reads; if it does not work, single reads are
used (printed either way). The SCS0009 head servos (SCS protocol: no sync read) are read
one by one, every tick or every bus.head_read_every ticks (linearly extrapolated in between).

The two buses are separate UARTs, so each tick drives them at the same time (bus.parallel_buses,
default true): the SCS0009 reads / sync write run on one small worker thread while the main
thread does the ST3215 sync read / sync write; both are finished before read_steps /
write_steps return, so nothing else ever touches a bus while a job is pending. pyserial
releases the GIL while it waits for bytes.

Ideas reused from the earlier walk.py: a short read timeout (a missed reply costs ~15 ms,
not the driver's 50 ms), writing each servo's present position as its goal before
torque-on, MPU6050 register setup.
"""

from __future__ import annotations

import importlib
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from harness import BUS_LABEL, HEAD_SERVO, MapError, RobotIO, bus_ports

HERE = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------------- STS sync read
STS_BROADCAST = 0xFE
STS_SYNC_READ = 0x82
ADDR_PRESENT = 56  # present pos(2) speed(2) load(2) volt(1) temp(1), little-endian on the STS


def sts_checksum(body) -> int:
    return (~sum(body)) & 0xFF


def build_sync_read(ids, addr=ADDR_PRESENT, n=2) -> bytes:
    """FF FF FE len 0x82 addr n id1..idk chk   (len = k + 4)."""
    ids = [int(i) for i in ids]
    if not ids or any(not 0 <= i < 0xFE for i in ids):
        raise ValueError(f"bad ID list {ids}")
    body = [STS_BROADCAST, len(ids) + 4, STS_SYNC_READ, int(addr), int(n), *ids]
    return bytes([0xFF, 0xFF, *body, sts_checksum(body)])


def parse_status_packets(buf):
    """Every well-formed status packet in buf -> ([(id, error, params bytes)], n_bad_checksum).

    Robust to leading garbage, an echo of our own instruction packet, truncated packets and
    corrupt bytes: a header whose checksum fails is skipped and the scan resyncs."""
    buf = bytes(buf)
    out, bad, i, L = [], 0, 0, len(buf)
    while i + 6 <= L:
        if buf[i] != 0xFF or buf[i + 1] != 0xFF or buf[i + 2] == 0xFF:
            i += 1
            continue
        sid, length = buf[i + 2], buf[i + 3]
        end = i + 4 + length
        if length < 2 or end > L:  # not a packet, or cut off (that ID then counts as missing)
            i += 1
            continue
        body = buf[i + 2:end - 1]
        if sts_checksum(body) != buf[end - 1]:
            bad += 1
            i += 2
            continue
        out.append((sid, buf[i + 4], buf[i + 5:end - 1]))
        i = end
    return out, bad


def decode_sync_reply(buf, ids, n):
    """-> ({id: params (n bytes)} for the requested IDs that answered correctly, [missing IDs], n_bad)."""
    pk, bad = parse_status_packets(buf)
    want = set(int(i) for i in ids)
    got = {}
    for sid, _err, params in pk:
        if sid in want and len(params) == n and sid not in got:
            got[sid] = params
    return got, [i for i in ids if i not in got], bad


def sts_u16(b, k=0):
    return b[k] | (b[k + 1] << 8)


def _signed15(v):
    return -(v & 0x7FFF) if v & 0x8000 else v


def _load10(v):
    """STS present load: 0..1000 = 0..100.0 % in bits 0-9, direction in bit 10 (not bit 15 like speed)."""
    return -(v & 0x3FF) if v & 0x400 else v & 0x3FF


def sts_status(params):
    """8 bytes from ADDR_PRESENT -> dict like st3215.ST3215.status()."""
    return dict(pos=sts_u16(params, 0), speed=_signed15(sts_u16(params, 2)), load=_load10(sts_u16(params, 4)),
                volt=params[6] / 10.0, temp=params[7])


FULL_N = 15  # 56..70: pos(2) speed(2) load(2) volt temp async status moving (67,68) current(2)


def sts_status_full(params):
    """15 bytes from ADDR_PRESENT -> pos, speed, load (bit-10 sign), volt, temp, status (error bits),
    moving, current (raw, 6.5 mA per count, bit-15 sign)."""
    d = sts_status(params)
    d.update(status=params[9], moving=params[10], current=_signed15(sts_u16(params, 13)))
    return d


def _no_flush():
    """Stands in for serial.Serial.flush (tcdrain) when bus.tx_flush is false."""


class StsSyncReader:
    """One SYNC READ on an open serial port (st3215.py's own port object; same half-duplex bus)."""

    def __init__(self, ser, timeout_s=0.006):
        self.ser = ser
        self.timeout_s = float(timeout_s)
        self.stats = dict(packets=0, missing={}, bad_checksum=0)

    def read(self, ids, addr=ADDR_PRESENT, n=2):
        ids = [int(i) for i in ids]
        ser = self.ser
        pkt = build_sync_read(ids, addr, n)
        ser.reset_input_buffer()
        ser.write(pkt)
        ser.flush()
        old = ser.timeout
        if old != self.timeout_s:
            ser.timeout = self.timeout_s
        try:
            per = 6 + n
            buf = bytearray(ser.read(per * len(ids)) or b"")
            got, miss, bad = decode_sync_reply(buf, ids, n)
            t_end = time.monotonic() + self.timeout_s
            while miss and time.monotonic() < t_end:  # an echo or a slow servo: read the rest
                more = ser.read(per * len(miss))
                if not more:
                    break
                buf += more
                got, miss, bad = decode_sync_reply(buf, ids, n)
        finally:
            if old != self.timeout_s:
                ser.timeout = old
        st = self.stats
        st["packets"] += 1
        st["bad_checksum"] += bad
        for i in miss:
            st["missing"][i] = st["missing"].get(i, 0) + 1
        return got

    def positions(self, ids):
        """{id: raw position (same encoding as st3215.position())} for the IDs that answered."""
        return {i: sts_u16(p) for i, p in self.read(ids, ADDR_PRESENT, 2).items()}

    def statuses(self, ids):
        """{id: status dict} (pos, speed, load, volt, temp) in one packet, e.g. for calibrate."""
        return {i: sts_status(p) for i, p in self.read(ids, ADDR_PRESENT, 8).items()}


class MPU6050:
    """Synchronous reads (one 14-byte I2C block per call, <1 ms at 400 kHz)."""

    def __init__(self, bus=4, addr=0x68, accel_lsb_per_g=8192.0, gyro_lsb_per_dps=65.5):
        import smbus2

        self.bus, self.addr = smbus2.SMBus(bus), addr
        self.a_lsb, self.g_lsb = accel_lsb_per_g, gyro_lsb_per_dps
        w = self.bus.write_byte_data
        w(addr, 0x6B, 0x00)  # wake up
        w(addr, 0x1A, 0x03)  # DLPF ~42 Hz
        w(addr, 0x19, 0x04)  # sample rate 1 kHz / (1 + 4) = 200 Hz
        w(addr, 0x1B, 0x08)  # gyro +-500 deg/s  (65.5 LSB per deg/s)
        w(addr, 0x1C, 0x08)  # accel +-4 g       (8192 LSB per g)
        self.bias = np.zeros(3)
        self.last = (np.array([0.0, 0.0, 1.0]), np.zeros(3))

    def read(self):
        """(accel g, gyro rad/s, bias removed) in the CHIP's axes. Reuses the last sample on an I2C error."""
        try:
            d = self.bus.read_i2c_block_data(self.addr, 0x3B, 14)
        except OSError:
            return self.last

        def s16(h, lo):
            v = (h << 8) | lo
            return v - 65536 if v & 0x8000 else v

        acc = np.array([s16(d[0], d[1]), s16(d[2], d[3]), s16(d[4], d[5])]) / self.a_lsb
        gyr = np.radians(np.array([s16(d[8], d[9]), s16(d[10], d[11]), s16(d[12], d[13])]) / self.g_lsb)
        self.last = (acc, gyr - self.bias)
        return self.last

    def calibrate(self, seconds=1.0):
        buf, t0 = [], time.monotonic()
        self.bias = np.zeros(3)
        while time.monotonic() - t0 < seconds:
            buf.append(self.read()[1])
            time.sleep(0.005)
        self.bias = np.mean(buf, axis=0)
        return self.bias


def _open_driver(cls, port, baud, servo):
    try:
        return cls(port, baud)
    except ImportError:
        raise
    except Exception as e:  # noqa: BLE001  serial.SerialException / OSError: say which bus and port
        raise MapError(f"cannot open the {BUS_LABEL[servo]} bus on {port}: {e}") from e


class HardwareRobotIO(RobotIO):
    def __init__(self, rmap: dict, use_head: bool = True):
        bus = rmap["bus"]
        self.jaw_id = int(rmap.get("jaw_id", 11))
        ports = bus_ports(rmap, use_head)  # MapError if the head port is missing and the head is used
        self.ports = ports
        driver_dir = bus.get("driver_dir") or HERE
        if driver_dir not in sys.path:
            sys.path.insert(0, driver_dir)
        st_mod = importlib.import_module("st3215")
        try:
            scs_mod = importlib.import_module("scs0009")
        except ImportError:
            scs_mod = None
        if st_mod.STEPS_PER_REV != 4096:
            raise RuntimeError(f"st3215.py says STEPS_PER_REV {st_mod.STEPS_PER_REV}, expected 4096")
        rt = float(bus.get("read_timeout_s", 0.015))
        self.st = _open_driver(st_mod.ST3215, ports["st3215"], bus["baud"], "st3215")
        self.st.ser.timeout = rt
        self.scs = None
        if use_head and scs_mod is not None:
            try:
                self.scs = _open_driver(scs_mod.SCS0009, ports[HEAD_SERVO], bus.get("scs_baud", bus["baud"]), HEAD_SERVO)
            except Exception:
                self.st.close()
                raise
            if getattr(self.scs, "ser", None) is not None:
                self.scs.ser.timeout = rt
        self.has_head_driver = self.scs is not None
        # tcdrain (pyserial flush) takes ~13 ms on the Radxa ZERO 3W UARTs (uart_latency_test.py, 2026-12-19:
        # 13.3 ms per read with flush, 0.9 ms without). The bus boards switch direction on their own, so the
        # wait is not needed: skip it unless robot_map.json bus.tx_flush is true.
        self.tx_flush = bool(bus.get("tx_flush", False))
        if not self.tx_flush:
            for d in (self.st, self.scs):
                if getattr(d, "ser", None) is not None:
                    d.ser.flush = _no_flush
        self._types = {}
        if scs_mod is not None:
            self._types["scs0009"] = {"steps_per_rev": int(scs_mod.STEPS_PER_REV), "range_deg": float(scs_mod.RANGE_DEG)}
        self.drv = {"st3215": self.st, HEAD_SERVO: self.scs}
        pw = rmap.get("policy_write", {})
        self.speeds = dict(st3215_speed=pw.get("st3215_speed", 0), st3215_acc=pw.get("st3215_acc", 0),
                           scs0009_speed=pw.get("scs0009_speed", 0),
                           slow_st3215_speed=pw.get("slow_st3215_speed", 1000), slow_st3215_acc=pw.get("slow_st3215_acc", 30),
                           slow_scs0009_speed=pw.get("slow_scs0009_speed", 600))
        imu = rmap["imu"]
        self.imu = MPU6050(imu.get("i2c_bus", 4), imu.get("address", 0x68),
                           imu.get("accel_lsb_per_g", 8192.0), imu.get("gyro_lsb_per_dps", 65.5))
        self.jm = None
        self.sync = StsSyncReader(self.st.ser, bus.get("sync_read_timeout_s", 0.006))
        self.read_method = None  # "sync" / "single", decided once at bind()
        # full_status: the per-tick sync read takes the whole present block (15 bytes/servo, all of
        # FULL_N) instead of 2, so the full run log gets load/current/volt/temp/status for free
        # (one packet either way); SCS0009 head reads take 8 bytes (no current register there).
        self.full_status = bool(bus.get("full_status", True))
        self._st_stat, self._hd_stat = {}, {}  # id -> status dict of the last real read
        self.last_read_ms = self.last_write_ms = None
        self.head_every = max(1, int(bus.get("head_read_every", 1)))
        self._head_k = 0
        self._head_hist = {}  # id -> (previous, last) reading, for skipped ticks
        self.parallel = bool(bus.get("parallel_buses", True)) and self.scs is not None
        # head_async: read the SCS0009 head right AFTER each target write (during the tick's idle time)
        # and use that reading at the next tick, so the leg read -> write path never waits for the
        # slow head bus. The head obs is then up to one tick (20 ms) older than the legs'.
        self.head_async = bool(bus.get("head_async", False)) and self.parallel
        self._head_fut = None
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="scs-bus") if self.parallel else None
        if self._pool is not None:
            self._pool.submit(lambda: None).result()  # start the worker now, not inside the first policy tick

    def _both(self, st_fn, scs_fn, parallel=None):
        """Run the ST3215-bus job here and the SCS0009-bus job on the worker at the same time (or one
        after the other); always waits for both, so no bus job outlives the call."""
        if scs_fn is None:
            return st_fn(), None
        if not (self.parallel if parallel is None else parallel) or self._pool is None:
            return st_fn(), scs_fn()
        fut = self._pool.submit(scs_fn)
        try:
            a = st_fn()
        finally:
            b = fut.result()
        return a, b

    jaw_id = 11   # the mouth: SCS0009 ID 11 on the head bus (robot_map "jaw_id" overrides)

    def bind(self, jm):
        super().bind(jm)
        if self.read_method is None:
            st = self._st_ids(np.ones(jm.n, bool))
            if st:
                self.read_method, why = self.detect_sync(st)
                print(f"servo reads: {'ONE SYNC READ packet for' if self.read_method == 'sync' else 'single reads of'} "
                      f"{len(st)} ST3215 ({why})", flush=True)

    def detect_sync(self, ids, tries=3, tol_steps=40):
        """Try the sync read a few times against single reads. -> ("sync" | "single", reason)."""
        ok = 0
        why = "no reply"
        for _ in range(tries):
            try:
                got = self.sync.positions(ids)
            except Exception as e:  # noqa: BLE001
                why = f"error {e!r}"
                continue
            single = {}
            for i in ids:
                try:
                    single[i] = self.st.position(i)
                except Exception:  # noqa: BLE001
                    single[i] = None
            answered = [i for i in ids if single[i] is not None]
            if not answered:
                why = "no servo answers single reads either"
                continue
            miss = [i for i in answered if i not in got]
            far = [i for i in answered if i in got and abs(got[i] - single[i]) > tol_steps]
            if not miss and not far:
                ok += 1
            else:
                why = f"missing {miss}" if miss else f"disagrees with single reads on {far}"
        if ok >= tries - 1:
            return "sync", f"checked {ok}/{tries} against single reads"
        return "single", f"sync read failed: {why}"

    def _head_ids(self, mask):
        return [self.jm.ids[j] for j in np.flatnonzero(mask) if self.jm.servo[j] == HEAD_SERVO and self.jm.ids[j] is not None]

    def _st_ids(self, mask):
        return [self.jm.ids[j] for j in np.flatnonzero(mask) if self.jm.servo[j] == "st3215" and self.jm.ids[j] is not None]

    # ------------------------------------------------------------------ helpers
    def servo_types(self):
        return dict(self._types)

    def _drv(self, j):
        d = self.drv[self.jm.servo[j]]
        if d is None:
            raise RuntimeError(f"no driver for {self.jm.names[j]} ({self.jm.servo[j]})")
        return d

    def _limit(self, j, steps):
        top = self.jm.steps_per_rev[j] - 1
        return int(max(0, min(top, round(float(steps)))))

    # ------------------------------------------------------------------ RobotIO
    def _single(self, drv, sid):
        try:
            return drv.position(sid)
        except Exception:  # noqa: BLE001  a garbled reply is a failed read, not a crash
            return None

    def _read_st(self, ids, method=None):
        if (method or self.read_method) == "sync":
            try:
                if self.full_status:
                    got = {i: sts_status_full(p) for i, p in self.sync.read(ids, ADDR_PRESENT, FULL_N).items()}
                    self._st_stat = got
                    return {i: v["pos"] for i, v in got.items()}
                return self.sync.positions(ids)
            except Exception:  # noqa: BLE001
                self._st_stat = {}
                return {}
        return {i: p for i in ids if (p := self._single(self.st, i)) is not None}

    def _read_head(self, ids, skip_ok=True):
        """SCS0009: one read per servo; with head_read_every = k only every k-th call (in between:
        the last two readings extrapolated linearly)."""
        self._head_k += 1
        skip = skip_ok and self.head_every > 1 and self._head_k % self.head_every != 0
        out = {}
        for sid in ids:
            h = self._head_hist.get(sid)  # (prev, k_prev, last, k_last)
            if skip and h is not None:
                prev, k_prev, last, k_last = h
                rate = (last - prev) / (k_last - k_prev) if k_last > k_prev else 0.0
                out[sid] = last + rate * (self._head_k - k_last)
                continue
            if self.full_status:
                try:
                    stt = self.scs.status(sid)
                except Exception:  # noqa: BLE001
                    stt = None
                if stt is not None:
                    self._hd_stat[sid] = dict(stt, k=self._head_k)
                p = None if stt is None else stt["pos"]
            else:
                p = self._single(self.scs, sid)
            if p is not None:
                self._head_hist[sid] = (h[2], h[3], float(p), self._head_k) if h else (float(p), self._head_k, float(p), self._head_k)
                out[sid] = float(p)
        return out

    def status_snapshot(self):
        """{joint: status dict} from the last read_steps (no bus traffic). Head entries carry
        'age' = ticks since that servo was really read."""
        out = {}
        for j in range(self.jm.n):
            sid = self.jm.ids[j]
            if self.jm.servo[j] == "st3215":
                if sid in self._st_stat:
                    out[j] = self._st_stat[sid]
            elif sid in self._hd_stat:
                d = dict(self._hd_stat[sid])
                d["age"] = self._head_k - d.pop("k")
                out[j] = d
        return out

    def read_steps(self, mask):
        t_rd = time.perf_counter()
        try:
            return self._read_steps(mask)
        finally:
            self.last_read_ms = 1000 * (time.perf_counter() - t_rd)

    def _read_steps(self, mask):
        out = np.full(self.jm.n, np.nan)
        st_ids = self._st_ids(mask)
        head = self._head_ids(mask)
        if self.head_async and head and self._head_fut is not None:
            st = self._read_st(st_ids)
            try:
                hd = self._head_fut.result()  # started after the last write: normally done by now
            except Exception:  # noqa: BLE001  (a failed head read counts as missing replies)
                hd = {}
            self._head_fut = None
        else:
            st, hd = self._both(lambda: self._read_st(st_ids),
                                (lambda: self._read_head(head)) if (head and self.scs is not None) else None)
        self._head_ids_async = head
        hd = hd or {}
        for j in np.flatnonzero(mask):
            v = (st if self.jm.servo[j] == "st3215" else hd).get(self.jm.ids[j])
            if v is not None:
                out[j] = float(v)
        return out

    def bus_timing(self, mask, n=100):
        st = self._st_ids(mask)
        head = self._head_ids(mask)
        out = {}

        def run(label, fn):
            ts = []
            for _ in range(n):
                t0 = time.perf_counter()
                fn()
                ts.append(1000 * (time.perf_counter() - t0))
            out[label] = (float(np.mean(ts)), float(np.max(ts)))

        if st:
            run(f"ST3215 x{len(st)}: SYNC READ (1 packet)", lambda: self._read_st(st, "sync"))
            run(f"ST3215 x{len(st)}: single reads", lambda: self._read_st(st, "single"))
        if head and self.scs is not None:
            run(f"SCS0009 head x{len(head)}: single reads (own UART)", lambda: self._read_head(head, skip_ok=False))
        if st and head and self.scs is not None:
            meth = self.read_method or "sync"
            for par in ((True, False) if self._pool is not None else (False,)):
                run(f"one tick, both buses {'in parallel' if par else 'one after the other'}",
                    lambda par=par: self._both(lambda: self._read_st(st, meth), lambda: self._read_head(head, skip_ok=False), par))
        m = self.sync.stats
        print(f"sync read: {m['packets']} packets, missing replies {m['missing'] or 0}, bad checksums {m['bad_checksum']}; "
              f"in use: {self.read_method}, head read every {self.head_every} tick(s), "
              f"buses {'in parallel' if self.parallel else 'one after the other'}", flush=True)
        return out

    def read_raw_many(self, servo, ids):
        ids = list(ids)
        if servo == "st3215":
            got = self._read_st(ids)
            return {i: (None if got.get(i) is None else float(got[i])) for i in ids}
        return {i: self.read_raw(servo, i) for i in ids}

    def read_status_many(self, js):
        """{joint index: status dict} for ST3215 joints, one sync read of 8 bytes."""
        ids = {self.jm.ids[j]: j for j in js if self.jm.servo[j] == "st3215"}
        if self.read_method != "sync" or not ids:
            return {j: self.read_status(j) for j in js}
        try:
            got = self.sync.statuses(list(ids))
        except Exception:  # noqa: BLE001
            got = {}
        return {ids[i]: v for i, v in got.items()}

    def write_steps(self, steps, mask, slow=False):
        t_wr = time.perf_counter()
        try:
            return self._write_steps(steps, mask, slow)
        finally:
            self.last_write_ms = 1000 * (time.perf_counter() - t_wr)

    def _write_steps(self, steps, mask, slow=False):
        groups = {"st3215": {}, HEAD_SERVO: {}}
        for j in np.flatnonzero(mask):
            if not np.isnan(steps[j]):
                groups[self.jm.servo[j]][self.jm.ids[j]] = self._limit(j, steps[j])
        sp = self.speeds
        st_g, hd_g = groups["st3215"], groups[HEAD_SERVO]
        if self.jaw_goal is not None and self.scs is not None and self.jaw_goal != getattr(self, "_jaw_sent", None):
            hd_g[self.jaw_id] = int(min(max(self.jaw_goal, 170), 202))  # the jaw: talk.py's 202 closed / 170 open
            self._jaw_sent = self.jaw_goal

        def st_write():
            if st_g:
                self.st.sync_move(st_g, speed=sp["slow_st3215_speed"] if slow else sp["st3215_speed"],
                                  acc=sp["slow_st3215_acc"] if slow else sp["st3215_acc"])

        def hd_write():
            self.scs.sync_move(hd_g, speed=sp["slow_scs0009_speed"] if slow else sp["scs0009_speed"])

        self._both(st_write, hd_write if (hd_g and self.scs is not None) else None)
        head = getattr(self, "_head_ids_async", None)
        if self.head_async and head and self._head_fut is None:
            self._head_fut = self._pool.submit(self._read_head, head)  # read the head while the tick idles

    def torque(self, on, mask):
        for j in np.flatnonzero(mask):
            if self.drv[self.jm.servo[j]] is not None:
                self._drv(j).torque(self.jm.ids[j], on)

    def read_imu(self):
        return self.imu.read()

    def calibrate_imu(self, seconds=1.0):
        return self.imu.calibrate(seconds)

    def read_status(self, j):
        try:
            return self._drv(j).status(self.jm.ids[j])
        except Exception:  # noqa: BLE001
            return None

    def read_register(self, j, addr, n):
        try:
            return self._drv(j).read(self.jm.ids[j], addr, n)
        except Exception:  # noqa: BLE001
            return None

    def write_register(self, j, addr, data):
        """RAM write (EEPROM lock left on): reverts at power-up."""
        try:
            self._drv(j).write(self.jm.ids[j], addr, list(data))
            return True
        except Exception:  # noqa: BLE001
            return False

    def ping(self, j):
        try:
            return bool(self._drv(j).ping(self.jm.ids[j]))
        except Exception:  # noqa: BLE001
            return False

    def scan_buses(self, ids):
        """{servo type: IDs answering a ping on that type's own UART}."""
        ids = list(ids)
        out = {"st3215": [i for i in ids if self.st.ping(i)]}
        if self.scs is not None:
            out[HEAD_SERVO] = [i for i in ids if self.scs.ping(i)]
        return out

    def scan(self, ids):
        return sorted(set().union(*self.scan_buses(ids).values()))

    def read_raw(self, servo, sid):
        d = self.drv.get(servo)
        if d is None:
            return None
        try:
            p = d.position(sid)
        except Exception:  # noqa: BLE001
            return None
        return None if p is None else float(p)

    def torque_ids(self, servo, ids, on):
        d = self.drv.get(servo)
        if d is None:
            return
        for sid in ids:
            d.torque(sid, on)

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
            self.parallel = False
        for d in (self.st, self.scs):
            if d is None:
                continue
            try:
                d.close()
            except Exception:  # noqa: BLE001
                pass


"""Full run log: written by EVERY powered harness run (any mode), next to the mode's own CSV.

Three files per run, never overwritten (opened with mode "x"):
  logs/<mode>_<stamp>_full.csv    one row per joint read (one per control tick)
  logs/<mode>_<stamp>_events.csv  prompts, answers, labels, faults (t, kind, text)
  logs/<mode>_<stamp>_meta.json   header: map (+md5), constants (+md5), code md5s, args, every servo's
                                  register table read back at start and at end, loop-time statistics
and one line appended to logs/index.tsv at the end (stamp, mode, purpose, outcome, ticks, Hz, files).

Row semantics (full.csv): a row is written at the START of the next joint read, so it holds one whole
tick: the joint read (t_read, read_ms, per servo present position/speed/load/current/volt/temp/status
from the same sync-read packet), the IMU read of that tick (raw chip accel g / gyro rad/s, and the
filtered body gravity), and the last goal written (cmd, t_write, write_ms). Times are seconds since
the run started (monotonic). Per-servo status fields are NaN where the servo did not answer, or where
the bus does not report them (SCS0009 has no current register); 'age' counts ticks since the head
servo was really read (head_read_every > 1 extrapolates in between).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import time

import numpy as np

STATUS_FIELDS = ("steps", "speed", "load", "current", "volt", "temp", "status", "moving", "age")
# ST3215 / STS register names for the start/end dumps (Feetech STS memory table; RAM from 40)
STS_REGS = {5: "id", 6: "baud", 7: "return_delay", 8: "status_return_level", 9: "min_angle(2)", 11: "max_angle(2)",
            13: "max_temp", 14: "max_volt", 15: "min_volt", 16: "max_torque(2)", 18: "phase", 19: "unload_cond",
            20: "led_alarm", 21: "P", 22: "D", 23: "I", 24: "min_startup_force(2)", 26: "cw_dead_band",
            27: "ccw_dead_band", 28: "protect_current(2)", 30: "angle_resolution", 31: "offset(2)", 33: "mode",
            34: "protect_torque", 35: "protect_time", 36: "overload_torque", 37: "speed_P", 38: "overcurrent_time",
            39: "speed_I", 40: "torque_enable", 41: "acc", 42: "goal_pos(2)", 44: "goal_time(2)", 46: "goal_speed(2)",
            48: "torque_limit(2)", 55: "lock", 56: "present_pos(2)", 58: "present_speed(2)", 60: "present_load(2)",
            62: "present_volt", 63: "present_temp", 64: "async_flag", 65: "status", 66: "moving",
            69: "present_current(2)"}


def md5_of(path):
    try:
        with open(path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()
    except OSError:
        return None


def _decode_sts(raw):
    """Little-endian STS register table (bytes from address 0) -> {name: value}."""
    out = {}
    for a, name in STS_REGS.items():
        if name.endswith("(2)"):
            if a + 1 < len(raw):
                out[name[:-3]] = raw[a] | raw[a + 1] << 8
        elif a < len(raw):
            out[name] = raw[a]
    return out


class FullLog:
    def __init__(self, log_dir, mode, stamp, names, purpose="", meta=None, clock=time.monotonic):
        os.makedirs(log_dir, exist_ok=True)
        self.dir, self.mode, self.stamp, self.names = log_dir, mode, stamp, list(names)
        base, k = os.path.join(log_dir, f"{mode}_{stamp}"), 1
        while any(os.path.exists(base + x) for x in ("_full.csv", "_events.csv", "_meta.json")):  # never overwrite
            k += 1
            base = os.path.join(log_dir, f"{mode}_{stamp}_{k}")
        stamp = os.path.basename(base)[len(mode) + 1:]
        self.paths = dict(full=base + "_full.csv", events=base + "_events.csv", meta=base + "_meta.json")
        self.clock = clock
        self.t0 = clock()
        self.purpose = purpose
        self.meta = dict(meta or {}, mode=mode, stamp=stamp, purpose=purpose, row_semantics=__doc__.split("Row semantics")[1].strip())
        self._f = open(self.paths["full"], "x", newline="")
        self._w = csv.writer(self._f)
        cols = ["t_read", "tick", "label", "tick_dt_ms", "read_ms", "imu_ms", "t_write", "write_ms", "n_missing",
                "acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z", "g_body_x", "g_body_y", "g_body_z"]
        for n in self.names:
            cols += [f"cmd_{n}", f"q_{n}"] + [f"{k}_{n}" for k in STATUS_FIELDS]
        self._w.writerow(cols)
        self._ef = open(self.paths["events"], "x", newline="")
        self._ew = csv.writer(self._ef)
        self._ew.writerow(["t", "kind", "text"])
        self.ticks, self.tick_dt, self.read_ms, self.write_ms, self.imu_ms, self.row_ms = 0, [], [], [], [], []
        self._last_t = None
        self.outcome = None
        self._closed = False

    def now(self):
        return self.clock() - self.t0

    def event(self, kind, text):
        if self._closed:
            return
        self._ew.writerow([f"{self.now():.4f}", kind, str(text).replace("\n", " | ")])
        self._ef.flush()

    def row(self, tick):
        """tick: dict from Harness (see Harness._fl_tick)."""
        if self._closed or tick is None:
            return
        t0 = self.clock()
        t = tick["t_read"]
        dt = (t - self._last_t) * 1000 if self._last_t is not None else float("nan")
        self._last_t = t
        self.ticks += 1
        if not math.isnan(dt):
            self.tick_dt.append(dt)
        self.read_ms.append(tick["read_ms"])
        if tick.get("write_ms") is not None:
            self.write_ms.append(tick["write_ms"])
        if tick.get("imu_ms") is not None:
            self.imu_ms.append(tick["imu_ms"])
        f = lambda x: "" if x is None or (isinstance(x, float) and math.isnan(x)) else (f"{x:.6g}" if isinstance(x, float) else x)  # noqa: E731
        a, w, g = tick.get("acc"), tick.get("gyr"), tick.get("g_body")
        r = [f"{t:.5f}", self.ticks - 1, tick.get("label", ""), f(dt), f(tick["read_ms"]), f(tick.get("imu_ms")),
             f(tick.get("t_write")), f(tick.get("write_ms")), tick.get("n_missing", "")]
        for v in (a, w, g):
            r += [f(float(x)) for x in v] if v is not None else ["", "", ""]
        cmd, q, st = tick["cmd_deg"], tick["q_deg"], tick.get("status") or {}
        for j in range(len(self.names)):
            s = st.get(j) or {}
            r += [f(float(cmd[j])) if cmd is not None else "", f(float(q[j]))]
            r += [f(float(s[k])) if s.get(k) is not None else "" for k in STATUS_FIELDS]
        self._w.writerow(r)
        self.row_ms.append(1000 * (self.clock() - t0))

    @staticmethod
    def _pct(v):
        if not v:
            return None
        a = np.asarray(v, float)
        return dict(n=len(a), mean=round(float(a.mean()), 3), p50=round(float(np.median(a)), 3),
                    p95=round(float(np.percentile(a, 95)), 3), max=round(float(a.max()), 3))

    def close(self, outcome, extra_meta=None):
        if self._closed:
            return
        self.outcome = outcome
        self.event("end", outcome)
        self._closed = True
        self._f.close()
        self._ef.close()
        hz = 1000.0 / float(np.median(self.tick_dt)) if self.tick_dt else None
        self.meta.update(extra_meta or {})
        self.meta["outcome"] = outcome
        self.meta["duration_s"] = round(self.now(), 3)
        self.meta["loop"] = dict(ticks=self.ticks, median_hz=None if hz is None else round(hz, 2),
                                 tick_dt_ms=self._pct(self.tick_dt), read_ms=self._pct(self.read_ms),
                                 imu_ms=self._pct(self.imu_ms), write_ms=self._pct(self.write_ms),
                                 log_row_ms=self._pct(self.row_ms),
                                 ticks_over_25ms=int(np.sum(np.asarray(self.tick_dt) > 25.0)) if self.tick_dt else 0)
        with open(self.paths["meta"], "x") as fh:
            json.dump(self.meta, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        idx = os.path.join(self.dir, "index.tsv")
        new = not os.path.exists(idx)
        with open(idx, "a") as fh:
            if new:
                fh.write("stamp\tmode\tpurpose\toutcome\tticks\tmedian_hz\tfiles\n")
            fh.write("\t".join([self.stamp, self.mode, self.purpose.replace("\t", " "), str(outcome).replace("\t", " "),
                                str(self.ticks), "" if hz is None else f"{hz:.1f}",
                                ",".join(os.path.basename(p) for p in self.paths.values())]) + "\n")
        return self.meta["loop"]


class EventUI:
    """Wraps the console UI: every prompt, answer and message also goes to the events file."""

    def __init__(self, ui, fl: FullLog):
        self._ui, self._fl = ui, fl

    def __getattr__(self, k):
        return getattr(self._ui, k)

    def say(self, msg=""):
        self._fl.event("say", msg)
        return self._ui.say(msg)

    def ask(self, msg, default=""):
        self._fl.event("ask", msg)
        a = self._ui.ask(msg, default)
        self._fl.event("answer", a)
        return a


def register_dump(io, jm, mask):
    """{joint: {'raw': [...], 'decoded': {...}}} for every servo in mask (single reads, bus idle)."""
    out = {}
    for j in np.flatnonzero(mask):
        n = 71 if jm.servo[j] == "st3215" else 64
        raw = io.read_register(int(j), 0, n)
        if raw is None:
            out[jm.names[j]] = None
            continue
        raw = [int(x) for x in raw]
        out[jm.names[j]] = dict(servo=jm.servo[j], id=jm.ids[j], raw=raw,
                                decoded=_decode_sts(raw) if jm.servo[j] == "st3215" else None)
    return out

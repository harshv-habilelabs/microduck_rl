"""READ-ONLY recorder: IMU + every servo, until SIGTERM / Ctrl-C. Commands NOTHING.

Only two servo instructions are ever sent: STS SYNC READ (0x82) on the ST3215 bus and READ (0x02)
on the SCS0009 bus. No write, no torque, no goal. The MPU6050 is only read too, unless it is found
asleep / configured differently from harness.py's setup (then the same 5 IMU setup bytes are written;
printed and stored in the meta file).

Run on the robot, with NO other program on the servo buses:
    cd ~/microduck_robot_harness && python3 log_only.py --purpose "get-up from front, read only"
Stop: kill -TERM <pid>   (rows are flushed every 10 ticks, so a hard kill loses < 0.2 s)

CSV columns: t (s since start), dt_ms, imu ax ay az (g, CHIP axes), gx gy gz (deg/s, CHIP axes, no bias
removed), then per joint <name>_: tq (torque enable), goal (goal position register, raw steps), gspd (goal
speed reg), pos, spd, load, volt, temp, status, moving, cur (ST3215 only; raw, 6.5 mA/count). Empty = no reply.
"""
import argparse
import json
import os
import signal
import sys
import threading
import time

import serial

HERE = os.path.dirname(os.path.abspath(__file__))
ST_ADDR, ST_N = 40, 31      # 40 torque, 41 acc, 42 goal(2), 44 time(2), 46 speed(2), 48 tq limit(2), 56.. present block .. 69 current(2)
SCS_ADDR, SCS_N = 40, 27    # 40 torque, 42 goal(2) time(2) speed(2), 56 pos(2) spd(2) load(2) volt temp, 66 moving  (big-endian)


def chk(body):
    return (~sum(body)) & 0xFF


def packets(buf):
    out, i, L = [], 0, len(buf)
    while i + 6 <= L:
        if buf[i] != 0xFF or buf[i + 1] != 0xFF or buf[i + 2] == 0xFF:
            i += 1
            continue
        sid, ln = buf[i + 2], buf[i + 3]
        end = i + 4 + ln
        if ln < 2 or end > L:
            i += 1
            continue
        if chk(buf[i + 2:end - 1]) != buf[end - 1]:
            i += 2
            continue
        out.append((sid, bytes(buf[i + 5:end - 1])))
        i = end
    return out


def s15(v):
    return -(v & 0x7FFF) if v & 0x8000 else v


def s10(v):
    return -(v & 0x3FF) if v & 0x400 else v & 0x3FF


def st_decode(p):
    le = lambda k: p[k] | (p[k + 1] << 8)  # noqa: E731
    return [p[0], s15(le(2)), le(6), s15(le(16)), s15(le(18)), s10(le(20)), p[22] / 10.0, p[23], p[25], p[26], s15(le(29))]


def scs_decode(p):
    be = lambda k: (p[k] << 8) | p[k + 1]  # noqa: E731
    return [p[0], be(2), be(6), be(16), s15(be(18)), s10(be(20)), p[22] / 10.0, p[23], "", p[26], ""]


FIELDS = ["tq", "goal", "gspd", "pos", "spd", "load", "volt", "temp", "status", "moving", "cur"]


def st_sync_read(ser, ids, timeout=0.012):
    body = [0xFE, len(ids) + 4, 0x82, ST_ADDR, ST_N, *ids]
    ser.reset_input_buffer()
    ser.write(bytes([0xFF, 0xFF, *body, chk(body)]))
    need = (6 + ST_N) * len(ids)
    buf = bytearray()
    got = {}
    t_end = time.monotonic() + timeout
    while len(got) < len(ids) and time.monotonic() < t_end:
        more = ser.read(max(1, need - len(buf)))
        if more:
            buf += more
            got = {sid: p for sid, p in packets(buf) if sid in ids and len(p) == ST_N}
    return got


def scs_read(ser, sid, timeout=0.008):
    body = [sid, 4, 0x02, SCS_ADDR, SCS_N]
    ser.reset_input_buffer()
    ser.write(bytes([0xFF, 0xFF, *body, chk(body)]))
    buf = bytearray()
    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end:
        more = ser.read(max(1, 6 + SCS_N - len(buf)))
        if more:
            buf += more
            for i, p in packets(buf):
                if i == sid and len(p) == SCS_N:
                    return p
    return None


def others():
    """Command lines of every OTHER python process on the board (anything of the friend's: stand_auto, watch, check...)."""
    me, out = os.getpid(), []
    for d in os.listdir("/proc"):
        if d.isdigit() and int(d) != me:
            try:
                c = open(f"/proc/{d}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
            except OSError:
                continue
            if os.path.basename(c.split(" ")[0]).startswith("python") and "log_only.py" not in c:
                out.append(c.strip())
    return out


def main():
    """ARMED mode: record only while no other python program runs on the board; the moment one starts, close both
    servo ports at once (checked every tick, ~10 ms) and wait. Never writes to a servo. Never writes to the IMU: its
    range registers are read at the start of each segment and used for scaling (the friend's programs set them)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--purpose", default="read-only recording")
    ap.add_argument("--hz", type=float, default=100.0)
    ap.add_argument("--quiet-s", type=float, default=3.0, help="no other python for this long before (re)opening the ports")
    ap.add_argument("--map", default=os.path.join(HERE, "robot_map.json"))
    a = ap.parse_args()
    rmap = json.load(open(a.map))
    st_j = [(j["name"], int(j["id"])) for j in rmap["joints"] if j["servo"] == "st3215" and j.get("id") is not None]
    hd_j = [(j["name"], int(j["id"])) for j in rmap["joints"] if j["servo"] == "scs0009" and j.get("id") is not None]
    if 11 not in [i for _, i in hd_j]:
        hd_j.append(("jaw", 11))
    st_ids = [i for _, i in st_j]
    baud = rmap["bus"]["baud"]
    import smbus2
    imu_cfg = rmap["imu"]
    bus, addr = smbus2.SMBus(imu_cfg.get("i2c_bus", 4)), imu_cfg.get("address", 0x68)
    logdir = os.path.join(HERE, "logs")
    quit_ = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: quit_.set())
    signal.signal(signal.SIGINT, lambda *_: quit_.set())
    cols = ["t", "unix", "dt_ms", "ax", "ay", "az", "gx", "gy", "gz"]
    for n_, _ in st_j + hd_j:
        cols += [f"{n_}_{k}" for k in FIELDS]
    cols += ["head_age_ms"]
    print(f"ARMED pid {os.getpid()}", flush=True)
    quiet_since = None
    while not quit_.is_set():
        o = others()
        if o:
            quiet_since = None
            time.sleep(0.2)
            continue
        if quiet_since is None:
            quiet_since = time.monotonic()
        if time.monotonic() - quiet_since < a.quiet_s:
            time.sleep(0.1)
            continue
        # ---- one segment
        try:
            reg = {r: bus.read_byte_data(addr, r) for r in (0x6B, 0x1A, 0x19, 0x1B, 0x1C)}
        except OSError:
            reg = {}
        a_lsb = 16384.0 / (1 << ((reg.get(0x1C, 0) >> 3) & 3))
        g_lsb = 131.0 / (1 << ((reg.get(0x1B, 0) >> 3) & 3))

        def imu_read():
            try:
                d = bus.read_i2c_block_data(addr, 0x3B, 14)
            except OSError:
                return [""] * 6
            s = lambda h, lo: ((h << 8) | lo) - (65536 if h & 0x80 else 0)  # noqa: E731
            return [round(s(d[0], d[1]) / a_lsb, 4), round(s(d[2], d[3]) / a_lsb, 4), round(s(d[4], d[5]) / a_lsb, 4),
                    round(s(d[8], d[9]) / g_lsb, 2), round(s(d[10], d[11]) / g_lsb, 2), round(s(d[12], d[13]) / g_lsb, 2)]

        try:
            st = serial.Serial(rmap["ports"]["st"], baud, timeout=0.002)
            scs = serial.Serial(rmap["ports"]["scs"], rmap["bus"].get("scs_baud", baud), timeout=0.002)
        except Exception as e:  # noqa: BLE001
            print(f"cannot open ports: {e}", flush=True)
            time.sleep(1)
            continue
        cfg_regs = {}
        try:  # once per segment, read-only: each ST3215's settings block, registers 5..39 (21 P, 22 D, 23 I, 26/27 dead zones...)
            body = [0xFE, len(st_ids) + 4, 0x82, 5, 35, *st_ids]
            st.reset_input_buffer(); st.write(bytes([0xFF, 0xFF, *body, chk(body)])); time.sleep(0.03)
            cfg_regs = {sid: list(pp) for sid, pp in packets(bytearray(st.read(2000))) if sid in st_ids and len(pp) == 35}
        except Exception:  # noqa: BLE001
            pass
        head, seg_stop = {}, threading.Event()

        def head_loop():
            try:
                while not seg_stop.is_set():
                    for _, sid in hd_j:
                        if seg_stop.is_set():
                            break
                        head[sid] = (time.monotonic(), scs_read(scs, sid))
                    time.sleep(0.001)
            except Exception:  # noqa: BLE001  port closed under us
                pass

        th = threading.Thread(target=head_loop, daemon=True)
        th.start()
        stamp = time.strftime("%Y%m%d_%H%M%S")
        base = f"logonly_{stamp}"
        path = os.path.join(logdir, base + "_full.csv")
        json.dump(dict(stamp=stamp, purpose=a.purpose, read_only=True, imu_written=False, imu_registers=reg, st_registers_5_to_39=cfg_regs,
                       accel_lsb_per_g=a_lsb, gyro_lsb_per_dps=g_lsb, st_joints=st_j, head_joints=hd_j,
                       st_block=[ST_ADDR, ST_N], scs_block=[SCS_ADDR, SCS_N],
                       imu=dict(up=imu_cfg.get("up"), fwd=imu_cfg.get("fwd"), level_accel=imu_cfg.get("level_accel")),
                       joints={j["name"]: dict(id=j["id"], servo=j["servo"], sign=j["sign"], zero_steps=j["zero_steps"]) for j in rmap["joints"]},
                       units="accel g, gyro deg/s (chip axes, raw); servo raw steps; cur 6.5 mA/count; load 0.1 %"),
                  open(os.path.join(logdir, base + "_meta.json"), "w"), indent=1)
        f = open(path, "w")
        f.write(",".join(cols) + "\n")
        period = 1.0 / a.hz
        t0 = time.monotonic()
        nxt, n, last, miss, why = t0, 0, t0, 0, "stopped by signal"
        seen = set(d for d in os.listdir("/proc") if d.isdigit())
        print(f"RECORDING -> {path}", flush=True)
        while not quit_.is_set():
            now_p = set(d for d in os.listdir("/proc") if d.isdigit())
            if now_p - seen:
                o = others()
                if o:
                    why = "yielded to: " + o[0][:80]
                    break
            seen = now_p
            now = time.monotonic()
            row = [f"{now - t0:.4f}", f"{time.time():.3f}", f"{1000 * (now - last):.2f}"] + imu_read()
            last = now
            got = st_sync_read(st, st_ids)
            for _, sid in st_j:
                p = got.get(sid)
                if p is None:
                    miss += 1
                row += st_decode(p) if p is not None else [""] * len(FIELDS)
            age = 0.0
            for _, sid in hd_j:
                t_h, p = head.get(sid, (0, None))
                row += scs_decode(p) if p is not None else [""] * len(FIELDS)
                if p is not None:
                    age = max(age, 1000 * (time.monotonic() - t_h))
            row.append(f"{age:.1f}")
            f.write(",".join(str(x) for x in row) + "\n")
            n += 1
            if n % 10 == 0:
                f.flush()
            nxt += period
            sl = nxt - time.monotonic()
            if sl > 0:
                time.sleep(sl)
            else:
                nxt = time.monotonic()
        st.close()          # the ST3215 port first: that is the one their programs check and use
        seg_stop.set()
        th.join(0.05)
        scs.close()
        dur = time.monotonic() - t0
        f.close()
        rate = n / dur if dur > 0 else 0
        with open(os.path.join(logdir, "index.tsv"), "a") as ix:
            ix.write(f"{stamp}\tlogonly\t{a.purpose}\tread-only, {why}, missed ST replies {miss}\t{n}\t{rate:.1f}\t{base}_full.csv,{base}_meta.json\n")
        print(f"SEGMENT END ({why}): {n} rows, {dur:.1f} s, {rate:.1f} Hz, missed {miss}", flush=True)
        quiet_since = None


if __name__ == "__main__":
    sys.exit(main())

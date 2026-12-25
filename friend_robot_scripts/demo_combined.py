"""Combined demo: ST3215 (12V) + SCS0009 (6V) servos on ONE Waveshare bus adapter.

Every servo must already have a unique ID across BOTH chains.
Power: each chain on its own supply, common GND, only signal+GND joined to the adapter.

Usage:
  python demo_combined.py                                 # scan, then asks which IDs are SCS
  python demo_combined.py --st-ids 1,2,3 --scs-ids 11,12  # skip scan
  python demo_combined.py --port COM9                     # Windows (USB adapter)
  python3 demo_combined.py --port /dev/ttyS3              # Radxa Zero 3W, UART3 on header pins 3 (RX) / 5 (TX)
  python demo_combined.py --st-ids 1,2 --scs-ids 11 --monitor
  python demo_combined.py --st-ids 1,2 --scs-ids 11 --sweep

Interactive commands (0 deg = center for both servo types):
  1 45            servo 1 -> +45 deg
  1 45 11 -30     servo 1 -> +45 and servo 11 -> -30, moved together
  all 20          every servo -> +20 deg
  st 20           every ST servo -> +20 deg      (scs 20 = every SCS servo)
  c               center all servos              (c 11 = center only servo 11)
  r 11 15         servo 11: move 15 deg relative to its current position
  speed st 800    ST speed (steps/s, 1-3000)
  speed scs 600   SCS speed (0 = max, lower = slower)
  s               print status of all servos
  q               quit (torque released)
"""
import argparse
import os
import sys
import time
from contextlib import ExitStack

import serial
import serial.tools.list_ports

# --- Share ONE physical serial port between the two driver classes -------------
# st3215.py and scs0009.py each open the port themselves. A port can only be
# opened once, so make both get the same already-open serial.Serial object.
# This must happen BEFORE importing those modules.
_real_serial = serial.Serial
_shared = {}


def _shared_serial(*args, **kwargs):
    ser = _shared.get("ser")
    if ser is None or not ser.is_open:
        ser = _shared["ser"] = _real_serial(*args, **kwargs)
    return ser


serial.Serial = _shared_serial

import st3215 as st_mod      # noqa: E402
import scs0009 as scs_mod    # noqa: E402


class Servo:
    """One servo, with degree <-> position conversion for its own type."""

    def __init__(self, sid, kind, bot):
        self.id, self.kind, self.bot = sid, kind, bot
        if kind == "ST":
            m = st_mod
            self.deg_range, self.tol, self.volt_ok = 360.0, 15, (6.0, 13.0)
        else:
            m = scs_mod
            self.deg_range, self.tol, self.volt_ok = float(m.RANGE_DEG), 8, (4.5, 8.4)
        self.center, self.steps = m.CENTER, m.STEPS_PER_REV

    def deg_to_pos(self, deg):
        return max(0, min(self.steps - 1, round(self.center + deg * self.steps / self.deg_range)))

    def pos_to_deg(self, pos):
        return (pos - self.center) * self.deg_range / self.steps

    def position(self):
        return self.bot.position(self.id)

    def status(self):
        return self.bot.status(self.id)

    def torque(self, on):
        self.bot.torque(self.id, on)

    @property
    def name(self):
        return f"{self.kind} {self.id}"


class Fleet:
    def __init__(self, st_bot, scs_bot, st_ids, scs_ids, st_speed, st_acc, scs_speed, limit_st, limit_scs):
        self.servos = {}
        for sid in st_ids:
            self.servos[sid] = Servo(sid, "ST", st_bot)
        for sid in scs_ids:
            self.servos[sid] = Servo(sid, "SCS", scs_bot)
        self.st_bot, self.scs_bot = st_bot, scs_bot
        self.st_speed, self.st_acc, self.scs_speed = st_speed, st_acc, scs_speed
        self.limit = {"ST": limit_st, "SCS": limit_scs}

    @property
    def ids(self):
        return sorted(self.servos)

    def of_kind(self, kind):
        return [s for s in self.ids if self.servos[s].kind == kind]

    def torque_all(self, on):
        for sid in self.ids:
            self.servos[sid].torque(on)

    def wait(self, targets, timeout=5.0):
        """targets: {id: pos}. Returns set of IDs that did NOT reach target."""
        pending = dict(targets)
        t0 = time.time()
        while pending and time.time() - t0 < timeout:
            for sid, tgt in list(pending.items()):
                p = self.servos[sid].position()
                if p is not None and abs(p - tgt) <= self.servos[sid].tol:
                    del pending[sid]
            time.sleep(0.02)
        return set(pending)

    def move(self, targets_deg, verbose=True, timeout=5.0):
        """targets_deg: {id: degrees}. One sync packet per servo type."""
        targets = {}
        for sid, deg in targets_deg.items():
            s = self.servos[sid]
            lim = self.limit[s.kind]
            if abs(deg) > lim:
                print(f"  {s.name}: {deg:+.1f} deg is outside +/-{lim:g}, clamping.")
                deg = max(-lim, min(lim, deg))
            targets[sid] = s.deg_to_pos(deg)
            if verbose:
                print(f"-> {s.name}: {deg:+.1f} deg (pos {targets[sid]})")

        st_t = {i: p for i, p in targets.items() if self.servos[i].kind == "ST"}
        scs_t = {i: p for i, p in targets.items() if self.servos[i].kind == "SCS"}
        if st_t:
            self.st_bot.sync_move(st_t, speed=self.st_speed, acc=self.st_acc)
        if scs_t:
            self.scs_bot.sync_move(scs_t, speed=self.scs_speed)

        failed = self.wait(targets, timeout)
        time.sleep(0.15)
        if verbose:
            for sid in targets:
                s = self.servos[sid]
                st = s.status()
                if st:
                    tag = "TIMEOUT" if sid in failed else "reached"
                    print(f"   {s.name} {tag}: now {s.pos_to_deg(st['pos']):+.1f} deg "
                          f"(pos {st['pos']}), load {st['load']}, {st['temp']}C")
                else:
                    print(f"   {s.name}: no status reply")
        return failed

    def print_status(self):
        for sid in self.ids:
            s = self.servos[sid]
            st = s.status()
            if st:
                print(f"  {s.name:7s}: {s.pos_to_deg(st['pos']):+7.1f} deg (pos {st['pos']}), "
                      f"load {st['load']}, {st['volt']:.1f}V, {st['temp']}C")
            else:
                print(f"  {s.name:7s}: no reply")


DEFAULT_UART = "/dev/ttyS3"   # Radxa Zero 3W UART3 (pins 3/5). Do NOT use ttyS1: Bluetooth.


def find_port():
    ports = list(serial.tools.list_ports.comports())
    # 1) a USB serial adapter (Waveshare / CH34x), on any OS
    for p in ports:
        if p.vid == 0x1A86 or "CH34" in (p.description or "") or "USB" in (p.description or ""):
            return p.device
    if sys.platform.startswith("linux"):
        # 2) board UART wired straight to the adapter (no USB). Never guess among the
        #    other ttyS* ports: one of them is the Bluetooth chip.
        return DEFAULT_UART if os.path.exists(DEFAULT_UART) else None
    return ports[0].device if ports else None


def open_bots(port, baud):
    """Open the port for both drivers, with a readable message when it fails."""
    try:
        return st_mod.ST3215(port, baud), scs_mod.SCS0009(port, baud)
    except (serial.SerialException, OSError) as e:
        msg = f"Could not open {port}: {e}"
        if "ermission" in str(e):
            msg += ("\nFix: sudo usermod -aG dialout $USER   then log out and back in "
                    "(do not use sudo python3: pyserial is installed for your user).")
        elif "No such file" in str(e):
            msg += "\nCheck the port name: ls /dev/ttyACM* /dev/ttyUSB* /dev/ttyS*"
        sys.exit(msg)


def parse_ids(text):
    return [int(x) for x in text.split(",") if x.strip()] if text else []


def interactive(fleet):
    ids = fleet.ids

    def to_id(token):
        v = float(token)
        if v != int(v) or int(v) not in fleet.servos:
            raise ValueError(f"ID {token} not on the bus (connected: {ids})")
        return int(v)

    fleet.torque_all(True)
    print(f"\nTorque ON. ST IDs {fleet.of_kind('ST')}, SCS IDs {fleet.of_kind('SCS')}. "
          f"Limits: ST +/-{fleet.limit['ST']:g}, SCS +/-{fleet.limit['SCS']:g} deg.")
    print("Examples:  '1 45'   '1 45 11 -30'   'all 20'   'st 20'   'scs 20'   'c'   "
          "'r 11 15'   'speed st 800'   'speed scs 600'   's'   'q'")
    try:
        while True:
            try:
                raw = input("cmd> ").strip().lower()
            except EOFError:
                break
            if not raw:
                continue
            parts = raw.split()
            cmd = parts[0]

            if cmd in ("q", "quit", "exit"):
                break
            if cmd in ("s", "status"):
                fleet.print_status()
                continue
            if cmd == "speed":
                try:
                    kind, val = parts[1], int(parts[2])
                    if kind == "st":
                        fleet.st_speed = max(1, min(3000, val))
                        print(f"ST speed = {fleet.st_speed} steps/s")
                    elif kind == "scs":
                        fleet.scs_speed = max(0, min(1500, val))
                        print(f"SCS speed = {fleet.scs_speed}")
                    else:
                        raise ValueError
                except (IndexError, ValueError):
                    print("usage: speed st 800   |   speed scs 600")
                continue

            try:
                if cmd in ("c", "center"):
                    sel = [to_id(parts[1])] if len(parts) > 1 else ids
                    targets = {sid: 0.0 for sid in sel}
                elif cmd == "all":
                    targets = {sid: float(parts[1]) for sid in ids}
                elif cmd in ("st", "scs"):
                    group = fleet.of_kind(cmd.upper())
                    if not group:
                        raise ValueError(f"no {cmd.upper()} servos connected")
                    targets = {sid: float(parts[1]) for sid in group}
                elif cmd in ("r", "rel"):
                    if len(parts) != 3:
                        raise ValueError("usage: r <id> <deg>")
                    sid, delta = to_id(parts[1]), float(parts[2])
                    s = fleet.servos[sid]
                    cur = s.position()
                    if cur is None:
                        raise ValueError(f"could not read position of {s.name}")
                    targets = {sid: s.pos_to_deg(cur) + delta}
                else:
                    if len(ids) == 1 and len(parts) == 1:
                        targets = {ids[0]: float(parts[0])}
                    elif len(parts) % 2 == 0:
                        targets = {}
                        for k in range(0, len(parts), 2):
                            targets[to_id(parts[k])] = float(parts[k + 1])
                    else:
                        raise ValueError("type pairs of '<id> <angle>', e.g. 1 45 11 -30")
            except IndexError:
                print("missing value. Example: '1 45'")
                continue
            except ValueError as e:
                print(f"not understood: {e}")
                continue

            fleet.move(targets)
    except KeyboardInterrupt:
        print()
    finally:
        fleet.torque_all(False)
        print("Torque released. Bye.")


def monitor(fleet):
    fleet.torque_all(False)
    print("Torque off. Rotate the horns by hand. Ctrl+C to quit.")
    try:
        while True:
            cells = []
            for sid in fleet.ids:
                s = fleet.servos[sid]
                p = s.position()
                cells.append(f"{s.name}: {s.pos_to_deg(p):+7.1f}deg" if p is not None
                             else f"{s.name}: --")
            print("\r" + "   ".join(cells) + "   ", end="", flush=True)
            time.sleep(0.05)
    except KeyboardInterrupt:
        print()


def sweep(fleet):
    print("Running sweep demo on all servos (keep horns clear!)")
    fleet.torque_all(True)
    try:
        for deg in (0, -40, 40, 0):
            print(f"-> all servos to {deg:+d} deg")
            failed = fleet.move({sid: float(deg) for sid in fleet.ids}, verbose=False, timeout=4)
            print("   reached" if not failed else f"   timeout on IDs {sorted(failed)}")
            time.sleep(0.3)
    finally:
        fleet.torque_all(False)
        print("Torque released. Done.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--baud", type=int, default=1_000_000)
    ap.add_argument("--st-ids", help="ST3215 IDs, e.g. 1,2,3")
    ap.add_argument("--scs-ids", help="SCS0009 IDs, e.g. 11,12")
    ap.add_argument("--scan-max", type=int, default=30, help="scan IDs 1..N (default 30)")
    ap.add_argument("--st-speed", type=int, default=800, help="ST steps/s (default 800)")
    ap.add_argument("--st-acc", type=int, default=30, help="ST acceleration 0-254 (default 30)")
    ap.add_argument("--scs-speed", type=int, default=600, help="SCS: 0 = max, lower = slower (default 600)")
    ap.add_argument("--st-limit", type=float, default=180.0, help="ST max |angle| (default 180)")
    ap.add_argument("--scs-limit", type=float, default=150.0, help="SCS max |angle| (default 150)")
    ap.add_argument("--monitor", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    args = ap.parse_args()

    port = args.port or find_port()
    if not port:
        sys.exit("No serial port found. USB adapter: check cable/driver. "
                 f"Radxa UART: check the overlay is enabled, or pass --port (default {DEFAULT_UART}).")
    print(f"Using port {port} @ {args.baud}")

    with ExitStack() as stack:
        # Both objects share the one open port (see top of file).
        st_obj, scs_obj = open_bots(port, args.baud)
        st_bot = stack.enter_context(st_obj)
        scs_bot = stack.enter_context(scs_obj)

        st_ids, scs_ids = parse_ids(args.st_ids), parse_ids(args.scs_ids)
        if not st_ids and not scs_ids:
            print(f"Scanning IDs 1..{args.scan_max} ...")
            found = st_bot.scan(range(1, args.scan_max + 1))
            if not found:
                sys.exit("No servo found. Check: both supplies ON, common GND, signal wire, baud. "
                     "Adapter jumper: A = USB, B = UART header (check the board's markings). "
                     "UART wiring: Radxa TX -> adapter RX, Radxa RX -> adapter TX.")
            print("Servos answering:", found, "(the scan cannot tell ST from SCS)")
            ans = input("Which of these are SCS0009? (comma-separated, blank = none): ").strip()
            scs_ids = [i for i in parse_ids(ans) if i in found]
            st_ids = [i for i in found if i not in scs_ids]

        dup = set(st_ids) & set(scs_ids)
        if dup:
            sys.exit(f"IDs {sorted(dup)} listed as both ST and SCS. IDs must be unique.")

        fleet = Fleet(st_bot, scs_bot, st_ids, scs_ids, args.st_speed, args.st_acc,
                      args.scs_speed, args.st_limit, args.scs_limit)

        missing = [sid for sid in fleet.ids if not fleet.servos[sid].bot.ping(sid)]
        if missing:
            print(f"WARNING: IDs {missing} did not answer a ping, ignoring them.")
            for sid in missing:
                del fleet.servos[sid]
        if not fleet.servos:
            sys.exit("None of the requested servos respond.")

        print("ST servos:", fleet.of_kind("ST"), "| SCS servos:", fleet.of_kind("SCS"))
        fleet.print_status()
        for sid in fleet.ids:
            s = fleet.servos[sid]
            st = s.status()
            if st and not (s.volt_ok[0] <= st["volt"] <= s.volt_ok[1]):
                print(f"WARNING: {s.name} reports {st['volt']}V, outside {s.volt_ok}. "
                      "Check supplies and that the ID lists are the right way round!")

        if args.monitor:
            monitor(fleet)
        elif args.sweep:
            sweep(fleet)
        else:
            interactive(fleet)


if __name__ == "__main__":
    main()

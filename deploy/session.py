"""One program, many runs (user, 26 Dec): the duck stands up once, in ONE stance, and stays standing between the runs. A short menu, always the same:
every run has its own key, r = the same again, 0 = off. Enter does nothing here: it only means "in the hand" and "put down", before the menu. There is no torque question anywhere: off = it sits, and the launcher
lays it down with the friend's fold. Any other text is written down as a note on the last run, exactly as typed.
While it waits it balances and the tilt guard is on. play.py runs this when the option session=<base64 json> is given; one line per run goes to <log>_tries.jsonl."""
import base64
import json
import math
import os
import re
import select
import shutil
import subprocess
import sys
import time
import unicodedata

IDLE_S = 900.0                 # s without an answer: off by itself, with a warning 60 s before
MOTOR_MAX, MOTOR_OFF, BOARD_OFF = 55, 58, 80      # C: no new run from 55; while it waits, off by itself at 58 (the harness cuts at 60, in mid-gait too)
SETTLE_S = 5.0                 # s after being put down before its standing angle counts (sim: it settles back 2-3 deg within 4 s)
STRAIGHT_S = 1.5               # s, each way, for straightening itself between two runs
LEAN_MAX = 3.0                 # deg: standing angle this far from the first quiet one = no run, it must be put down again
OFF = ("0", "o", "off", "band", "bandh", "\u092c\u0902\u0926", "q", "stop")
LATE_MS, LATE_PCT = 25.0, 5.0
VOLT_MIN = 11.3                # V, median of the motors over 1 s. Healthy days: never under 11.7, also in the gait. Under this = no more runs (27 Dec: sagged to 10.9, then the computer went down)
FULL_MHZ, MIN_MHZ = 1800, 1100      # below 1800: runs, but the list does not count it; below 1100: no run (the same line as in stomp_go.sh)
NAMES = dict(hip_yaw="hip yaw", hip_roll="hip roll", hip_pitch="hip pitch", knee="knee", ankle="ankle")


def motor_name(n):
    side, part = n.split("_", 1) if "_" in n else ("", n)
    return {"left": "left ", "right": "right "}.get(side, "") + NAMES.get(part, n if not side else part)


def board():
    """-> (C, MHz the computer allows itself) or (None, None)"""
    try:
        c = int(open("/sys/class/thermal/thermal_zone0/temp").read()) // 1000
        return c, int(open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq").read()) // 1000
    except (OSError, ValueError):
        return None, None


class Lines:
    """Lines typed at the terminal, without ever waiting for them."""

    def __init__(self):
        self.buf, self.got, self.lost = b"", [], False

    def poll(self):
        fd = sys.stdin.fileno()
        while select.select([fd], [], [], 0)[0]:
            try:
                b = os.read(fd, 4096)
            except OSError:
                b = b""
            if not b:
                self.got.append("0")      # the line to the Mac is gone: off
                self.lost = True
                break
            self.buf += b
        while b"\n" in self.buf:
            a, self.buf = self.buf.split(b"\n", 1)
            self.got.append(a.decode("utf-8", "replace").strip())
        return self.got.pop(0) if self.got else None


LINES = Lines()


class SafeOut:
    """The terminal may vanish (WiFi). Then printing must not kill the program that holds the duck."""

    def __init__(self, f):
        self.f = f

    def write(self, s):
        try:
            return self.f.write(s)
        except OSError:
            return len(s)

    def flush(self):
        try:
            self.f.flush()
        except OSError:
            pass

    def __getattr__(self, k):
        return getattr(self.f, k)


SHOW = (("  hands still for a moment", "  hands off, still for a moment..."), ("  standing by itself", "  standing, still for a moment..."),
        ("NOT STARTED: it does not stand still", "Not started: it is still moving."), ("NOT STARTED: not the standing pose", "Not started: it does not stand straight."),
        ("NOT STARTED. The servos were never", "Not started, the motors stayed off."), ("it fell: no fold", "It fell: the motors let go gently."))


WEIGH_DEG, WEIGH_T, WEIGH_N = 3.0, 4.0, 10      # the self-measurement: hip roll amplitude, s per cycle, full cycles per stance
OWN = set()                    # the lines written for the person at the terminal; everything else is technical and goes only to the log


def own(msg=""):
    OWN.add(str(msg))
    return msg


def quiet_terminal(ui):
    """Keep going when the connection drops (the launcher starts us with SIGHUP ignored). On the screen only our own lines (own) and real
    trouble; every technical line is in the log's events."""
    if not isinstance(sys.stdout, SafeOut):
        sys.stdout, sys.stderr = SafeOut(sys.stdout), SafeOut(sys.stderr)
    inner = getattr(ui, "_ui", ui)
    say = inner.say

    def short(msg=""):
        m = str(msg)
        for a, b in SHOW:
            if m.startswith(a):
                return say(b)
        if m in OWN or any(w in m for w in ("STOP", "FAULT", "Fault", "***", "NOT STARTED", "ERROR")):
            return say(m)
    inner.say = short


def wait_enter(ui, msg):
    """One Enter, really typed. Connection gone or 'off' = as Ctrl+C."""
    ui.say(own(msg))
    while True:
        a = LINES.poll()
        if a is None:
            time.sleep(0.05)
        elif a.lower() in OFF:
            raise KeyboardInterrupt
        else:
            return ""


class Plan:
    def __init__(self, d, parse):
        self.d, self.menu, self.list = d, d.get("menu", []), d.get("list", [])
        self.hot, self.tips = d.get("hot", 77), dict(d.get("tips", {}))
        for it in self.menu + self.list:
            it["o"] = o = parse(it["opts"])

    def stomps(self):
        return [st for it in self.menu + self.list for st in it["o"]["stomps"]]


def load(text, o, parse):
    d = json.loads(base64.b64decode(text).decode("utf-8"))
    if d["crouch"] != o["stomp_crouch"]:
        raise ValueError("session: stance of the plan and of the start differ")
    return Plan(d, parse)


class Session:
    def __init__(self, pl, h, plan):
        import copy
        self.copy = copy.deepcopy
        self.pl, self.h, self.plan = pl, h, plan
        self.say = lambda msg="": pl.ui.say(own(msg))
        self.path = h.full.paths["full"].replace("_full.csv", "_tries.jsonl") if h.full is not None else None
        self.just_noted = False
        self.runs, self.last, self.noted, self.gaps, self.t_last = 0, None, False, [], None
        self.ref0, self.lean, self.heat, self.stop = None, None, {}, False      # ref0 = the first QUIET standing angle since it was put down
        self.t_put = h.io.now()
        self.v1, self.v_low, self.v_bad = [], None, None      # motor supply: the last second, the lowest second of this run, the value that ended the runs
        self.calc = None                           # the little program that reads the walk that just ended (walk_line.py)
        self.write(dict(kind="start", when=time.strftime("%Y-%m-%d %H:%M:%S")))      # one start = one block of the list
        hook = pl.on_tick

        def on_tick(p):
            t = h.io.now()
            if self.t_last is not None and "play stomp" in h.label and " T" in h.label:
                self.gaps.append(1000 * (t - self.t_last))
            self.t_last = t
            self.supply()
            if hook is not None:
                hook(p)
        pl.on_tick = on_tick

    def supply(self):
        """Every tick, from the reading the loop has already made (no extra traffic): the middle of the leg motors' supply voltages."""
        try:
            v = sorted(d["volt"] for d in self.h.io.status_snapshot().values() if "age" not in d and d.get("volt"))
        except Exception:                          # noqa: BLE001  a reading for the screen must never stop the gait
            return
        if v:
            self.v1 = (self.v1 + [v[len(v) // 2]])[-50:]
            if len(self.v1) == 50:
                m = self.volts()
                self.v_low = m if self.v_low is None else min(m, self.v_low)

    def volts(self):
        return sorted(self.v1)[len(self.v1) // 2] if len(self.v1) >= 25 else None

    def supply_ok(self):
        v = self.volts()
        if self.v_bad is None and v is not None and v < VOLT_MIN:
            self.v_bad = v
        if self.v_bad is None:
            return True
        self.say(f"  Not run: the supply voltage is low ({self.v_bad:.1f} V, limit {VOLT_MIN}). Type 0 = off, then check the supply and its cable.")
        return False

    def write(self, d):
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

    def note(self, w):
        if self.last is None:
            self.say("  no run yet.")
            return
        self.write(dict(kind="eye", run=self.last["run"], eye=w))
        self.say("  noted: " + w)

    def ask(self, text):
        """Stand, balance, and wait for one line. '0' = off, also after IDLE_S or when it cannot stand straight any more."""
        from charrun import Tipped
        pl = self.pl
        self.walk_line()
        if not self.just_noted:                    # after a note the same menu is still right above
            self.say(text)
        self.just_noted = False
        t0, warned, trips = self.h.io.now(), False, 0
        seen = []
        while True:
            try:
                pl.stay(0.1, "play menu")
            except Tipped as e:
                trips += 1
                if not pl.recover(str(e)) or trips >= 3:
                    self.say("  it does not hold straight, so I switch it off.")
                    self.why = "could not stand straight"
                    return "0"
                seen = []
                continue
            seen = (seen + [pl.err_p])[-20:]
            if len(seen) == 20 and max(seen) - min(seen) < 1.2:
                self.settle_ref(sum(seen) / len(seen))
                seen = []
            a = LINES.poll()
            if a:                                  # a bare Enter means nothing here: it is only for "in the hand" and "put down"
                a = "".join(str(unicodedata.digit(ch)) if ch.isdigit() else ch for ch in a)
                if a.lower() in OFF:
                    self.why = "connection lost" if LINES.lost else "user"
                    return "0"
                return a
            hot = self.too_hot()
            if hot:
                self.why = hot
                self.say(f"  {hot}, so I switch it off.")
                return "0"
            w = self.h.io.now() - t0
            if w > IDLE_S - 60 and not warned:
                warned = True
                self.say("  *** In 1 minute it sits and folds by itself. To keep it standing: k and Enter. ***")
            if w > IDLE_S:
                self.why = f"nobody answered for {IDLE_S / 60:.0f} minutes"
                return "0"

    def look_at_walk(self, part):
        """Start walk_line.py on another core and at normal priority: the loop that holds the duck keeps its own core and never waits for it."""
        if self.h.full is None:
            return
        on = shutil.which("taskset") and shutil.which("chrt")
        cmd = (["taskset", "-c", "0", "chrt", "-o", "0", "nice", "-n", "10"] if on else []) + [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "walk_line.py"), self.h.full.paths["full"], str(part)]
        try:
            self.calc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True)
        except OSError:
            self.calc = None

    def walk_line(self):
        """The numbers of the walk that just ended, on the screen and in the notes; standing and balancing meanwhile, 8 s at most."""
        from charrun import Tipped
        c, self.calc = self.calc, None
        if c is None:
            return
        for _ in range(80):
            if c.poll() is not None:
                break
            try:
                self.pl.stay(0.1, "play menu")
            except Tipped as e:
                self.pl.recover(str(e))
                break
        if os.environ.get("PLAY_TRACE") and c.poll() is None:      # sim: its clock is not the real one
            c.wait()
        try:
            d = json.loads(c.stdout.read()) if c.poll() == 0 else None
            from walk_line import text
            self.say(text(d) if c.poll() == 0 else "  (no numbers for this walk; the log has it)")
        except (ValueError, KeyError, OSError):
            return
        if d:
            self.write(dict(d, kind="walk", run=self.last["run"]))

    def tape(self, a):
        """'120' or '-08' after a walk = what the tape says, mm. Two digits or more, because one digit is a key."""
        if self.last is None or not self.last.get("tape") or not re.fullmatch(r"[+-]?\d{2,4} ?(mm)?", a):
            return False
        mm = int(re.match(r"[+-]?\d+", a).group())
        self.write(dict(kind="tape", run=self.last["run"], mm=mm))
        self.say(f"  tape: {mm} mm for run {self.last['run']} ({self.last['name']}).")
        self.just_noted = True
        return True

    def settle_ref(self, m):
        """m = mean lean over a quiet stretch. ref0 = the first quiet angle SETTLE_S after being put down: ONE per put-down, only m starts a new
        one. The reference may follow, here and in the runs' own _arm() (ref_box), but never more than LEAN_MAX from ref0."""
        pl = self.pl
        now = self.lean = pl.ref_p + m
        if self.ref0 is None:
            if self.h.io.now() - self.t_put < SETTLE_S:
                return
            self.ref0 = now
            pl.ref_box = (now - LEAN_MAX, now + LEAN_MAX)
        new = min(pl.ref_box[1], max(pl.ref_box[0], now))
        if abs(new - pl.ref_p) > 0.7:
            if self.h.full is not None:
                self.h.full.event("play", f"standing angle taken again: {pl.ref_p:+.1f} -> {new:+.1f} deg (first {self.ref0:+.1f})")
            pl.ref_p = new

    def hottest(self):
        """-> (C, name) of the hottest motor, each as the median of its last 5 looks: single garbled replies (seen: 50..150 C) do not count."""
        for j, v in self.h._last_temp.items():
            if v is not None:
                self.heat[j] = (self.heat.get(j, []) + [v])[-5:]
        M = [(sorted(v)[len(v) // 2], j) for j, v in self.heat.items() if len(v) >= 3]
        if not M:
            return 0, ""
        c, j = max(M)
        return c, motor_name(self.h.jm.names[j])

    def too_hot(self):
        self.k_wait = getattr(self, "k_wait", 0) + 1
        if self.k_wait % 5 == 0:                   # every 0.5 s: by then every motor has been read again
            c, n = self.hottest()
            if c >= MOTOR_OFF:
                return f"{n} motor is hot ({c:.0f} C)"
        if self.k_wait % 20 == 0:                 # every 2 s
            c = board()[0]
            if c is not None and c >= BOARD_OFF:
                return f"robot computer is hot ({c} C)"
        return ""

    def still(self):
        """0.7 s without the gyro moving: only then may the standing angle be taken as zero."""
        import numpy as np
        w = []
        for _ in range(7):
            self.pl.stay(0.1, "play carried", tilt=False)
            w.append(np.degrees(np.asarray(self.h.gyro_b, float)))
        return float(np.abs(w).max()) < 4.0

    def weigh(self, it):
        """The duck measures its own left-right difference (user, 26 Dec: placing it by hand is dicey). Both feet stay down; both hip rolls follow one
        slow sine, WEIGH_DEG, WEIGH_T s, one cycle ramp in, WEIGH_N full cycles, one ramp out; in the stance it stands in now and in the matched one
        (stomp_even=2), a smooth glide between them. it["stand"] = the order, e.g. (0, 2). One label per cycle; read by play_work/weigh.py."""
        from charrun import Tipped
        from play import D, EVEN_S, LowGait
        pl, h, o = self.pl, self.h, it["o"]
        if self.too_warm() or not self.quiet():
            return True
        G, char, trips = pl.G, pl.char_want, pl.trips
        pl.char_want, pl.trips = 0.0, 0
        pl.stop_asked = self.stop_asked
        self.say(f"  >>> {it['name']}, about {len(it['stand']) * (WEIGH_N + 2) * WEIGH_T + 8:.0f} s, hands off      (Ctrl+C = stop now)")
        now, cut = 0, False
        try:
            for even in it["stand"]:
                home = LowGait(pl.gait, o["stomp_crouch"], even).home if even else G
                if even != now:
                    self.glide(home, EVEN_S)
                    now = even
                for c in range(-1, WEIGH_N + 1):
                    ramp = "in" if c < 0 else "out" if c == WEIGH_N else f"{c:02d}"

                    def fn(u, ramp=ramp, home=home):
                        a = 1.0 if ramp not in ("in", "out") else u if ramp == "in" else 1.0 - u
                        a = a * a * a * (10 - 15 * a + 6 * a * a)
                        q = home.copy()
                        d = D(WEIGH_DEG * a * math.sin(2 * math.pi * u))
                        q[pl.iRL] += d
                        q[pl.iRR] += d
                        return q
                    pl.run(WEIGH_T, f"play weigh even{even} {ramp}", fn)
                    if ramp != "out" and not cut and self.stop_asked():      # 0 typed: the sine is at zero here, only a tiny speed is left
                        cut = True
                        break
                if cut:
                    pl.move(home, 1.0, "play stomp settle")
                    break
                pl.stay(1.0, "play stomp settle")
        except Tipped as e:
            pl.G = G
            self.say("  it leaned, so I stop measuring.")
            if not pl.recover(str(e)):
                self.why = "it leaned while measuring"
                return False
            cut = True
        finally:
            pl.G, pl.char_want = G, char
        if now and self.off_stance():
            self.glide(G, EVEN_S)
        self.write(dict(kind="weigh", key=it.get("key"), order=list(it["stand"]), complete=not cut, deg=WEIGH_DEG, period=WEIGH_T, cycles=WEIGH_N,
                        when=time.strftime("%Y-%m-%d %H:%M:%S")))
        self.say(f"  done: {it['name']}." if not cut else "  stopped part way.")
        self.stop = self.stop or cut and not pl.trips
        pl.trips = trips
        return True

    def glide(self, home, secs):
        """Feet down, into another stance; from there on the guard measures the sway from this stance."""
        pl = self.pl
        pl.move(home, secs, "play stomp squat")
        pl.G = home
        pl.stay(0.5, "play stomp settle")
        pl._arm()

    def too_warm(self):
        """Said and True when a run must not start now."""
        c0, f0 = board()
        if c0 is not None and (c0 >= self.plan.hot or f0 < MIN_MHZ):
            self.say(f"  Not run: the robot computer is {'hot' if c0 >= self.plan.hot else 'slow'} ({c0} C, {f0} MHz). Try again in a while, or 0 = off.")
            return True
        c, n = self.hottest()
        if c >= MOTOR_MAX:
            self.say(f"  Not run: the {n} motor is hot ({c:.0f} C). 0 = off, let it cool.")
            return True
        return False

    def by_hand(self, text="\n  Lift it, put it on its feet in the new place, let go, then Enter.\n   0 = off (folds by itself)", standing=True):
        """The user lifts it to another place: the legs hold still, balance and tilt guard are off until it stands again. -> False = off.
        0, a lost line, 5 minutes or heat always end it: up to 25 deg it sits, beyond that the normal stop lets the motors go gently."""
        from play import START_BACK, START_FWD, START_ROLL
        from harness import SIT_MAX_TILT_DEG, Fault, pitch_roll_deg, tilt_deg
        pl = self.pl
        pl._disarm()
        self.say(text)
        t0 = self.h.io.now()
        while True:
            pl.stay(0.1, "play carried", tilt=False)
            a, end = LINES.poll(), ""
            if a is not None and a.lower() in OFF:
                end = "user" if not LINES.lost else "connection lost"
            elif self.h.io.now() - t0 > IDLE_S:
                end = f"nobody answered for {IDLE_S / 60:.0f} minutes"
            else:
                end = self.too_hot()
            if end:
                self.why = end
                t = tilt_deg(self.h.g_b)
                if t > SIT_MAX_TILT_DEG:
                    raise Fault(f"tilt {t:.0f} deg: switched off while it was not on its feet ({end})")
                return False
            if a is None:
                continue
            t0 = self.h.io.now()
            if not standing:
                return True
            p, r = pitch_roll_deg(self.h.g_b)
            if not (-START_BACK <= p <= START_FWD and abs(r) <= START_ROLL):
                self.say(f"  Not standing straight yet (lean {p:+.0f} / {r:+.0f} deg). Put it straight on its feet, then Enter.")
                continue
            if not any(self.still() for _ in range(6)):
                self.say("  Still moving. Let go, then Enter.")
                continue
            pl.ref_box = None
            pl._arm()
            self.ref0, self.lean, self.t_put = None, None, self.h.io.now()
            return True

    def stop_asked(self):
        """Between the parts of one run: was 0 typed meanwhile?"""
        self.stop = self.drain()
        return self.stop

    def drain(self):
        """What was typed while it moved: words are a note, a bare Enter or a number must not start anything."""
        off, self.stop = self.stop, False
        while True:
            a = LINES.poll()
            if a is None or LINES.lost:
                off = off or LINES.lost
                if off:
                    self.why = "connection lost" if LINES.lost else "user"
                return off
            if a.lower() in OFF:
                off = True
            elif len(a) > 1 and not a.isdigit():
                self.noted = True
                self.note(a)

    def go(self, it):
        """One run. -> False when the session must end (it still leans)."""
        pl, o = self.pl, self.copy(it["o"])
        c0, f0 = board()
        if c0 is not None and (c0 >= self.plan.hot or f0 < MIN_MHZ):
            self.say(f"  Not run: the robot computer is {'hot' if c0 >= self.plan.hot else 'slow'} ({c0} C, {f0} MHz). Try again in a while, or 0 = off.")
            return True
        c, n = self.hottest()
        if c >= MOTOR_MAX:
            self.say(f"  Not run: the {n} motor is hot ({c:.0f} C). 0 = off, let it cool.")
            return True
        if not self.supply_ok():
            return True
        if not self.quiet():
            self.say("  Not run: it is still rocking front to back. Try again, or 0 = off.")
            return True
        if abs(self.lean - self.ref0) > LEAN_MAX and not self.straighten(o):
            self.say(f"  Not run: while standing it has leaned {abs(self.lean - self.ref0):.0f} deg {'forward' if self.lean > self.ref0 else 'back'}. Press m and put it down straight again.")
            return True
        pl.stomps, pl.stomp_crouch, pl.stomp_roll = o["stomps"], o["stomp_crouch"], o["stomp_guard"]
        pl.walk_kp, pl.walk_kd, pl.walk_rf, pl.back_gain, pl.ankle_end = (o[k] for k in ("walk_kp", "walk_kd", "walk_rf", "back_gain", "ankle_end"))
        pl.trips, pl.why, pl.cut, self.gaps, self.t_last = 0, "", "", [], None
        self.noted, self.stop = False, False
        pl.stop_asked = self.stop_asked
        self.runs += 1
        first = pl.try0 + 1
        d = dict(kind="try", run=self.runs, first=first, name=it["name"], opts=it["opts"], when=time.strftime("%Y-%m-%d %H:%M:%S"), board_start=c0, mhz_start=f0, motor_start=c,
                 **{k: it[k] for k in ("n", "level", "walk_kp", "key", "tape") if k in it})
        v0, self.v_low = self.volts(), None
        self.say(f"  >>> {it['name']}      (Ctrl+C = stop now)" + (f"      supply {v0:.1f} V" if v0 else "") + (f"      computer {c0} C, {f0} of {FULL_MHZ} MHz" if c0 is not None else ""))
        state, fault = "stopped", ""
        from charrun import Tipped
        try:
            try:
                pl.stomp()
            except Tipped as e:                    # before or after the gait itself
                pl.recover(str(e))
            state = "tipped" if pl.trips else "finished"
        except BaseException as e:                 # Ctrl+C, a fall (tilt stop) or a servo problem: written down as what it was, then passed on
            fault = "" if isinstance(e, KeyboardInterrupt) else str(e) or repr(e)
            if pl.trips or fault.startswith("tilt"):
                state, pl.why, fault = "tipped", pl.why or fault, ""
            raise
        finally:
            c1, f1 = board()
            late = sum(g > LATE_MS for g in self.gaps)
            pct = round(100.0 * late / max(1, len(self.gaps)), 1)
            why = [w for w, x in ((fault or "stopped by hand", state == "stopped"), (f"{pct} % of the commands late", pct > LATE_PCT),
                                  ("the robot computer was slow", f1 is not None and f1 < FULL_MHZ)) if x]
            d.update(ref=round(pl.ref_p, 2), ref0=round(self.ref0, 2))
            d.update(state=state, cut=pl.cut, guard=pl.why, board_end=c1, mhz_end=f1, late_pct=pct, counts=not why, why=", ".join(why), last=max(first, first + self.used(first) - 1))
            pl.try0 = d["last"]
            if any(getattr(x, "hold", 0) == 1 for x in pl.stomps):
                d["one_foot"] = getattr(pl, "one", [])
            d.update(volt_start=v0, volt_low=self.v_low, volt_end=self.volts())
            self.write(d)
            self.last = d
        if self.v_low is not None:
            bad = self.v_low < VOLT_MIN
            if bad:
                self.v_bad = self.v_low
            self.say(f"  supply: lowest {self.v_low:.1f} V, now {self.volts():.1f} V" + (f"      *** under {VOLT_MIN} V: no more runs. Type 0 = off, check the supply and its cable. ***" if bad else ""))
        if state == "tipped":
            self.say(f"  it leaned and stopped ({pl.why}). Check the cord and the feet.")
            from play import RESUME_DEG
            if abs(pl.err_p) >= RESUME_DEG or abs(pl.err_r) >= RESUME_DEG:
                self.why = "still leaning after a guard stop"
                self.say("  it still leans, so I switch it off.")
                return False
            pl.stomping = pl.lifting = False
            if self.off_stance():
                pl.move(pl.G, 1.0, "play stomp back up")
                pl.stay(0.5, "play stomp settle")
                pl._arm()
        else:
            self.say(f"  done: {it['name']}." if not pl.cut else f"  stopped part way: {pl.cut}, so the rest was not run.")
            if it.get("tape"):
                self.look_at_walk(first)
            for x in d.get("one_foot", []):
                self.say(f"  {x['end']} | lean {x['lean_lift']:+.0f} deg at lift-off, most {x['lean_most']:+.0f} deg | back after {x.get('away_s')} s")
            if d.get("one_foot") == []:
                self.say("  no try on one foot: it did not roll to its left fast enough")
        return True

    def straighten(self, o):
        """It leans too far to start: instead of the hand, down into the turn's lower stance and back up, slowly, so the joints that stuck in friction
        settle anew; then the same quiet check. The limit stays LEAN_MAX. It cannot help when the feet or the cord make the lean. -> True = straight again"""
        from charrun import Tipped
        from play import LowGait
        pl, G = self.pl, self.pl.G
        self.say("  It leans a little. It straightens itself first, hands off.")
        pl.ref_p = (self.lean + self.ref0) / 2         # halfway: neither staying there nor coming back trips the guard on the way
        try:
            pl.move(LowGait(pl.gait, o["stomp_crouch"] + 4).home, STRAIGHT_S, "play stomp squat")
            pl.move(G, STRAIGHT_S, "play stomp back up")
            pl.stay(1.0, "play stomp settle")
        except Tipped as e:
            pl.recover(str(e))
            return False
        return self.quiet() and abs(self.lean - self.ref0) <= LEAN_MAX

    def quiet(self):
        """True once the front-back rocking of the last 0.7 s is under 2 deg (12 s at most)."""
        from charrun import Tipped
        seen = []
        for _ in range(120):
            try:
                self.pl.stay(0.1, "play menu")
            except Tipped as e:
                self.pl.recover(str(e))
                return False
            seen = (seen + [self.pl.err_p])[-8:]
            if len(seen) == 8 and max(seen) - min(seen) < 2.0:
                self.settle_ref(sum(seen) / 8)
                if self.ref0 is not None:          # right after being put down: a few seconds more
                    return True
        return False

    def off_stance(self):
        import numpy as np
        return not np.allclose(self.pl.G, self.pl.q_base, atol=1e-6)

    def used(self, first):
        return max(1, getattr(self.pl, "n_try", first) - first + 1)

    KEYS = "\n   m = lift it and move it\n   0 = off (folds by itself)"

    def screen(self, runs, again):
        """The one screen: every run has its own key, always the same one."""
        q = "\n  How far forward on the tape? Type the mm, two digits or more (08, 120, -15). Then good / okay / bad.\n" if self.last and self.last.get("tape") else \
            "\n  How was it? Type good / okay / bad, or skip.\n" if self.last and not self.noted else "\n"
        return q + runs + (f"\n   r = same again ({again})" if again else "") + self.KEYS

    def common(self, a):
        """-> True: dealt with here, None: off, False: not one of the common keys"""
        if a == "0":
            return None
        if a.lower() == "m":
            return True if self.by_hand() else None
        if a.lower() == "k":
            return True
        if self.tape(a):
            return True
        if a.isdigit() or len(a) == 1:
            self.say(f"  {a} is not there now.")
            return True
        self.noted = self.just_noted = True
        self.note(a)
        return True

    def menu(self):
        items = {it["key"]: it for it in self.plan.menu}
        runs, last = "".join(f"\n   {k} = {it['name']}" for k, it in items.items()), None
        while True:
            a = self.ask(self.screen(runs, last["name"] if last else ""))
            it = last if a.lower() == "r" else items.get(a)
            if it is None:
                if self.common(a) is None:
                    return
                continue
            n = self.runs
            ok = self.weigh(it) if it.get("stand") else self.go(it)
            if self.runs > n:
                last = it
            if not ok or self.drain():
                return

    def sitting(self):
        L, tips, i, prev = self.plan.list, self.plan.tips, 0, None
        N = self.plan.d["total"]
        while i < len(L):
            it = L[i]
            if tips.get(it["level"], 0) >= 2:
                self.say(f"  skipping {it['name']}: this setting has tipped twice.")
                self.write(dict(kind="skipped", n=it["n"], level=it["level"], why="this level tipped twice"))
                i += 1
                continue
            a = self.ask(self.screen(f"\n   1 = {it['name']} / {N}", prev["name"] if prev and prev is not it else ""))
            it = it if a == "1" else prev if a.lower() == "r" and prev else None
            if it is None:
                if self.common(a) is None:
                    return
                continue
            n = self.runs
            ok = self.go(it)
            if self.runs > n:
                d, prev = self.last, it
                if d["counts"]:
                    tips[it["level"]] = tips.get(it["level"], 0) + (d["state"] == "tipped")
                    i += it is L[i]
                else:
                    self.say(f"  {it['name']} does not count: {d['why']}.")
            if not ok or self.drain():
                return
        self.why = "list finished"
        while True:
            a = self.ask(("\n  All done!" + ("" if self.noted else " How was the last one? Type it, or skip.") + "\n") + (f"\n   r = same again ({prev['name']})" if prev else "") + self.KEYS)
            if a.lower() == "r" and prev:
                if not self.go(prev) or self.drain():
                    return
            elif self.common(a) is None:
                self.why = "list finished"
                return


def run(pl, h, plan):
    s = Session(pl, h, plan)
    s.why = "stopped"
    try:
        s.sitting() if plan.list else s.menu()
    finally:
        s.write(dict(kind="end", why=s.why))
    s.say("\n  off: sitting down, then it folds.")
    pl.sit()
    pl.stay(0.5, "play end")

"""Minimal ST3215 / STS3215 (Feetech) bus-servo driver for Waveshare Bus Servo Adapter (A).

Works unchanged on Windows (COMx) and Linux/Radxa (/dev/ttyACM0, /dev/ttyUSB0, /dev/ttyS*).
Only dependency: pyserial.
"""
import time
import serial

# Instructions
PING, READ, WRITE, SYNC_WRITE = 0x01, 0x02, 0x03, 0x83

# Control table addresses
ADDR_ID = 5
ADDR_TORQUE = 40
ADDR_ACC = 41
ADDR_GOAL_POS = 42      # 2 bytes pos, 2 bytes time, 2 bytes speed
ADDR_LOCK = 55
ADDR_PRESENT = 56       # pos(2) speed(2) load(2) volt(1) temp(1)
ADDR_MOVING = 66

STEPS_PER_REV = 4096
CENTER = 2048


def _signed15(v):
    """Feetech encodes sign in bit 15."""
    return -(v & 0x7FFF) if v & 0x8000 else v


class ST3215:
    def __init__(self, port, baud=1_000_000, timeout=0.05):
        self.ser = serial.Serial(port, baud, timeout=timeout)

    def close(self):
        self.ser.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    # ---------- low level ----------
    @staticmethod
    def _packet(sid, instr, params=()):
        length = len(params) + 2
        chk = (~(sid + length + instr + sum(params))) & 0xFF
        return bytes([0xFF, 0xFF, sid, length, instr, *params, chk])

    def _send(self, sid, instr, params=()):
        self.ser.reset_input_buffer()
        self.ser.write(self._packet(sid, instr, params))
        self.ser.flush()

    def _recv(self):
        """Return (id, error, params) or None on timeout/bad packet."""
        # find header
        prev = 0
        for _ in range(64):
            b = self.ser.read(1)
            if not b:
                return None
            if prev == 0xFF and b[0] == 0xFF:
                break
            prev = b[0]
        else:
            return None
        hdr = self.ser.read(2)  # ID, LEN
        if len(hdr) < 2:
            return None
        sid, length = hdr
        body = self.ser.read(length)  # ERR + params + CHK
        if len(body) < length:
            return None
        if ((~(sid + length + sum(body[:-1]))) & 0xFF) != body[-1]:
            return None
        return sid, body[0], list(body[1:-1])

    def _txrx(self, sid, instr, params=()):
        self._send(sid, instr, params)
        if sid == 0xFE:
            return None
        return self._recv()

    # ---------- basic commands ----------
    def ping(self, sid):
        return self._txrx(sid, PING) is not None

    def scan(self, ids=range(0, 254)):
        return [i for i in ids if self.ping(i)]

    def read(self, sid, addr, n):
        r = self._txrx(sid, READ, [addr, n])
        return r[2] if r else None

    def write(self, sid, addr, data):
        return self._txrx(sid, WRITE, [addr, *data])

    # ---------- high level ----------
    def torque(self, sid, on=True):
        self.write(sid, ADDR_TORQUE, [1 if on else 0])

    def move(self, sid, pos, speed=1000, acc=50):
        """pos: 0-4095 (2048 = center). speed: steps/s (max ~3000). acc: 0-254."""
        pos = max(0, min(STEPS_PER_REV - 1, int(pos)))
        self.write(sid, ADDR_ACC, [acc])
        self.write(sid, ADDR_GOAL_POS,
                   [pos & 0xFF, pos >> 8, 0, 0, speed & 0xFF, speed >> 8])

    def move_deg(self, sid, deg, **kw):
        """deg relative to center (0 deg = 2048)."""
        self.move(sid, CENTER + deg * STEPS_PER_REV / 360.0, **kw)

    def position(self, sid):
        d = self.read(sid, ADDR_PRESENT, 2)
        return (d[0] | d[1] << 8) if d else None

    def status(self, sid):
        d = self.read(sid, ADDR_PRESENT, 8)
        if not d:
            return None
        return dict(
            pos=d[0] | d[1] << 8,
            speed=_signed15(d[2] | d[3] << 8),
            load=_signed15(d[4] | d[5] << 8),
            volt=d[6] / 10.0,
            temp=d[7],
        )

    def wait_until_reached(self, sid, target, tol=15, timeout=3.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            p = self.position(sid)
            if p is not None and abs(p - target) <= tol:
                return True
            time.sleep(0.02)
        return False

    def set_id(self, old, new):
        """Connect ONLY the servo being changed."""
        self.write(old, ADDR_LOCK, [0])   # unlock EEPROM
        self.write(old, ADDR_ID, [new])
        time.sleep(0.05)
        self.write(new, ADDR_LOCK, [1])   # lock EEPROM

    # ---------- for the daisy-chain / biped stage ----------
    def sync_move(self, targets, speed=1000, acc=50):
        """targets: {id: pos}. Moves all servos with a single packet."""
        params = [ADDR_ACC, 7]
        for sid, pos in targets.items():
            pos = max(0, min(STEPS_PER_REV - 1, int(pos)))
            params += [sid, acc, pos & 0xFF, pos >> 8, 0, 0,
                       speed & 0xFF, speed >> 8]
        self._send(0xFE, SYNC_WRITE, params)

    def sync_read_positions(self, ids):
        return {i: self.position(i) for i in ids}
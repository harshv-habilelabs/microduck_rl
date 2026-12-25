"""Minimal SCS0009 (Feetech SCS series) bus-servo driver for the FE-URT-1 adapter.

Same packet format as the STS3215 driver, BUT:
  * 16-bit values are BIG-endian (high byte first)
  * position range is 0-1023 (~300 deg), center = 512
  * lock register is 48 (STS3215 uses 55)
  * there is no acceleration register
Works on Windows (COMx) and Linux (/dev/ttyACM0, /dev/ttyUSB0). Only dependency: pyserial.
"""
import time
import serial

# Instructions
PING, READ, WRITE, SYNC_WRITE = 0x01, 0x02, 0x03, 0x83

# Control table addresses (SCS series)
ADDR_ID = 5
ADDR_TORQUE = 40
ADDR_GOAL_POS = 42      # pos(2) time(2) speed(2), big-endian
ADDR_LOCK = 48          # EEPROM lock: 0 = unlocked, 1 = locked
ADDR_PRESENT = 56       # pos(2) speed(2) load(2) volt(1) temp(1)
ADDR_MOVING = 66

STEPS_PER_REV = 1024    # 1024 steps ~ 300 deg (NOT a full circle)
RANGE_DEG = 300.0
CENTER = 512
MAX_POS = STEPS_PER_REV - 1


def _signed(v, bit):
    """Feetech encodes sign in a given bit (speed: 15, load: 10)."""
    return -(v & ((1 << bit) - 1)) if v & (1 << bit) else v


def _be(v):
    """16-bit value -> [high, low]."""
    return [(v >> 8) & 0xFF, v & 0xFF]


class SCS0009:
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

    def move(self, sid, pos, speed=600, move_time=0):
        """pos: 0-1023 (512 = center). speed: 0 = max, lower = slower."""
        pos = max(0, min(MAX_POS, int(pos)))
        self.write(sid, ADDR_GOAL_POS,
                   _be(pos) + _be(move_time) + _be(max(0, int(speed))))

    def move_deg(self, sid, deg, **kw):
        """deg relative to center (0 deg = 512)."""
        self.move(sid, CENTER + deg * STEPS_PER_REV / RANGE_DEG, **kw)

    def position(self, sid):
        d = self.read(sid, ADDR_PRESENT, 2)
        return (d[0] << 8 | d[1]) if d else None

    def status(self, sid):
        d = self.read(sid, ADDR_PRESENT, 8)
        if not d:
            return None
        return dict(
            pos=d[0] << 8 | d[1],
            speed=_signed(d[2] << 8 | d[3], 15),
            load=_signed(d[4] << 8 | d[5], 10),
            volt=d[6] / 10.0,
            temp=d[7],
        )

    def wait_until_reached(self, sid, target, tol=8, timeout=3.0):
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
        self.write(new, ADDR_LOCK, [1])   # lock EEPROM (using the NEW id)

    # ---------- for the daisy-chain stage ----------
    def sync_move(self, targets, speed=600, move_time=0):
        """targets: {id: pos}. Moves all servos with a single packet."""
        params = [ADDR_GOAL_POS, 6]
        for sid, pos in targets.items():
            pos = max(0, min(MAX_POS, int(pos)))
            params += [sid, *_be(pos), *_be(move_time), *_be(max(0, int(speed)))]
        self._send(0xFE, SYNC_WRITE, params)

    def sync_read_positions(self, ids):
        return {i: self.position(i) for i in ids}

"""Mac only (never copied to the robot): `harness.py show` against a REAL-TIME fake robot, for end-to-end rehearsals
with the coordinator / duck_brain on localhost.

    python3 deploy/show_rehearsal.py --seconds 600 --audio-dir /tmp/x/audio --tap /tmp/x/state.jsonl

The fake robot holds whatever it is told (head reads lag one tick, like the async head read), stands upright,
reports 35 C everywhere. Knobs while it runs (files): /tmp/rehearsal_overrun -> every tick takes 40 ms;
/tmp/rehearsal_stop -> the operator STOP file. Every state message and every cmd is tapped to a jsonl.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harness  # noqa: E402
import show  # noqa: E402

OVERRUN_FILE = "/tmp/rehearsal_overrun"
STOP_FILE = "/tmp/rehearsal_stop"


class RealTimeFakeIO(harness.RobotIO):
    def __init__(self, jm):
        self.jm_true = jm
        self.q = np.asarray(jm and np.zeros(jm.n), float)
        self.g_body = np.array([0.0, 0.0, -1.0])
        self.frame = harness.ImuFrame([0, 0, 1], [-1, 0, 0])
        self.head_async = True
        self._head_prev = None
        self.jaw_log = []

    def now(self):
        return time.monotonic()

    def sleep(self, dt):
        if dt > 0:
            time.sleep(dt)

    def read_steps(self, mask):
        if os.path.exists(OVERRUN_FILE):
            time.sleep(0.040)
        s = self.jm_true.rad_to_steps(self.q)
        if self._head_prev is not None:   # the head is read one tick late (async read during the tick's idle)
            for n in ("head_yaw", "head_pitch", "head_roll"):
                i = self.jm_true.names.index(n)
                s[i] = self._head_prev[i]
        self._head_prev = self.jm_true.rad_to_steps(self.q)
        return np.where(mask, s, np.nan)

    def write_steps(self, steps, mask, slow=False):
        q = self.jm_true.steps_to_rad(steps)
        self.q = np.where(mask, q, self.q)
        if self.jaw_goal is not None:
            self.jaw_log.append((time.time(), self.jaw_goal))

    def torque(self, on, mask):
        pass

    def read_imu(self):
        R_sb = self.frame.R.T
        return R_sb @ (-self.g_body), R_sb @ np.zeros(3)

    def read_status(self, j):
        return {"temp": 35}

    def read_register(self, j, addr, n):
        return None


class TapLink(show.CmdLink):
    def __init__(self, *a, tap=None, **k):
        super().__init__(*a, **k)
        self.tap = open(tap, "w") if tap else None

    def poll(self):
        out = super().poll()
        if self.tap:
            for t, m in out:
                self.tap.write(json.dumps({"dir": "cmd", "wall": time.time(), **m}) + "\n")
        return out

    def send(self, state):
        super().send(state)
        if self.tap:
            self.tap.write(json.dumps({"dir": "state", "wall": time.time(), **state}) + "\n")
            self.tap.flush()


def fake_map():
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tests"))
    m = json.load(open(os.path.join(HERE, "robot_map.json")))
    m = copy.deepcopy(m)
    m["servo_types"]["scs0009"].update(steps_per_rev=1024, range_deg=300.0)
    ids = [3, 5, 9, 2, 8, 15, 21, 22, 23, 4, 1, 7, 6, 10]
    for i, j in enumerate(m["joints"]):
        j.update(id=ids[i], sign=1, zero_steps=(2048 if j["servo"] == "st3215" else 512), id_confirmed=True,
                 sign_zero_confirmed=True)
    m["imu"].update(up=[0, 0, 1], fwd=[-1, 0, 0], confirmed=True)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=600)
    ap.add_argument("--audio-dir", default="~/audio")
    ap.add_argument("--tap", default=None)
    ap.add_argument("--cmd-port", type=int, default=5010)
    ap.add_argument("--state-to", default="127.0.0.1:5011")
    a = ap.parse_args()
    c = json.load(open(os.path.join(HERE, "policy_constants_onerobot53_G.json")))
    m = fake_map()
    jm = harness.JointMap(m, c)
    io = RealTimeFakeIO(jm)
    io.q = c["home_rad"] and np.asarray(c["home_rad"], float)
    io.bind(jm)
    h = harness.Harness(io, jm, c, m, policy=None, ui=harness.ConsoleUI(yes=True), stop_file=None, verbose=False)
    h.say_play = False   # no audio player on the Mac: the jaw moves, nothing is played
    host, _, port = a.state_to.rpartition(":")
    link = TapLink(a.cmd_port, (host, int(port)), bind="127.0.0.1", clock=io.now, tap=a.tap)
    s = show.Show(h, link, audio_dir=a.audio_dir, stop_file=STOP_FILE)
    try:
        s.run(duration=a.seconds)
    except KeyboardInterrupt:
        pass
    finally:
        link.close()
    print(json.dumps(dict(overruns=h.overruns, jaw_writes=len(io.jaw_log), said_id=s.said_id, pose=s.pose)))


if __name__ == "__main__":
    main()

"""deploy/play.py on the fake robot: runs by itself, ends sitting, logs, and never steps a target."""
import csv
import json
import math
import os

import numpy as np
import pytest
from test_deploy_harness import C53F, DEPLOY, RegIO, full_map, harness

import play  # noqa: E402  (deploy/ is put on the path by test_deploy_harness)


def _main(tmp_path, *extra):
    p = tmp_path / "map.json"
    p.write_text(json.dumps(full_map()))
    io = RegIO(harness.JointMap(full_map(), C53F))
    rc = play.main([*extra, "--yes", "--map", str(p), "--log-dir", str(tmp_path)], io=io)
    return rc, io


@pytest.mark.parametrize("hz", ["100", "50"])
def test_routine_is_smooth_and_ends_sitting(tmp_path, monkeypatch, hz):
    sent = []
    monkeypatch.setattr(play, "ON_TICK", lambda pl: sent.append((pl.h.label, pl.h.q_cmd.copy())))
    rc, _ = _main(tmp_path, "--hz", hz)
    assert rc == 0
    labels = [s[0] for s in sent]
    for want in ("play wake", "play rise sit -> G", "play sway", "play lift", "play steps", "play G -> sit"):
        assert want in labels
    Q = np.degrees(np.array([s[1] for s in sent]))
    v = np.diff(Q, axis=0) * float(hz)
    dv = np.abs(np.diff(v, axis=0)).max(axis=1)                  # speed change per write, deg/s
    foot = np.array([l in ("play lift", "play steps") for l in labels[2:]])
    k = 100.0 / float(hz)
    assert np.abs(v).max() < 220.0                               # the 10 mm foot lift needs ~190 at the knee
    assert dv[~foot].max() < 20.0 * k and dv[foot].max() < 55.0 * k
    rows = list(csv.DictReader(open(next(tmp_path.glob("play_*_full.csv")))))
    assert abs(float(rows[-1]["cmd_left_knee"]) - harness.SIT_LEFT_DEG["knee"]) < 1.0


def test_interrupted_move_keeps_its_speed():
    """A guard trip in mid-sway starts the glide back at the speed the joints had (no velocity step)."""
    pl = play.Play.__new__(play.Play)
    pl.dt, pl.q_base, pl.v_base = 0.01, np.array([0.1]), np.array([math.radians(37.0)])
    got = []
    pl.run = lambda secs, label, fn, tilt=True: got.extend(fn(k * pl.dt / secs) for k in range(0, int(secs / pl.dt) + 1))
    pl.move([0.0], 1.5, "x")
    q = np.array(got)[:, 0]
    assert abs((q[1] - q[0]) / pl.dt - pl.v_base[0]) < 0.03
    assert abs(q[-1]) < 1e-9 and np.abs(np.diff(q, 2)).max() / pl.dt < 0.1   # a dead stop would be 0.65


def test_bad_options_refuse(tmp_path):
    with pytest.raises(harness.MapError, match="unknown play parts"):
        _main(tmp_path, "--parts", "wake,backflip")


def test_headtest_stays_seated_smooth_and_restores_speed(tmp_path, monkeypatch):
    sent, caps = [], []
    real = RegIO.__init__

    def init(self, *a, **k):
        real(self, *a, **k)
        self.speeds = {"scs0009_speed": 0}
    monkeypatch.setattr(RegIO, "__init__", init)
    monkeypatch.setattr(play, "ON_TICK", lambda pl: (sent.append(pl.h.q_cmd.copy()), caps.append(pl.h.io.speeds["scs0009_speed"])))
    rc, io = _main(tmp_path, "--hz", "50", "--parts", "headtest")
    assert rc == 0 and io.speeds["scs0009_speed"] == 0 and max(caps) > 0
    Q = np.degrees(np.array(sent))
    n = list(C53F["joint_names"])
    legs = [k for k, x in enumerate(n) if not x.startswith("head")]
    assert np.ptp(Q[:, legs], axis=0).max() < 0.5
    v = np.diff(Q, axis=0) * 50
    assert np.abs(v).max() < 60 and np.abs(np.diff(v, axis=0)).max() < 12


def test_ctrl_c_before_the_first_enter_never_powers(tmp_path, monkeypatch):
    on, asked = [], []
    monkeypatch.setattr(harness.Harness, "torque_on", lambda self, *a, **k: on.append(1))
    monkeypatch.setattr(harness.Harness, "stop_sequence", lambda self, *a, **k: asked.append("stop"))

    def ask(self, text, default="", *a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(harness.ConsoleUI, "ask", ask)
    rc = _main(tmp_path, "--parts", "headtest")[0]
    assert rc == 3 and not on and not asked


def test_starts_held_in_the_hand_at_any_angle_then_waits_until_it_stands_flat(tmp_path, monkeypatch):
    """Any lean is fine before the servos go on; legs are in the sit crouch before the second question; no step anywhere."""
    lean, seen, sent = [41.0], [], []
    monkeypatch.setattr(harness, "pitch_roll_deg", lambda g: (lean[0], 0.0))
    real_send, real_ask = harness.Harness.send, harness.ConsoleUI.ask

    def send(self, q, *a, **k):
        sent.append((len(seen), np.degrees(np.array(q, float))))
        return real_send(self, q, *a, **k)

    def ask(self, text, default="", *a, **k):
        seen.append(text)
        if text.startswith("Not flat"):
            lean[0] = 3.0
        return real_ask(self, text, default)
    monkeypatch.setattr(harness.Harness, "send", send)
    monkeypatch.setattr(harness.ConsoleUI, "ask", ask)
    monkeypatch.setattr(play, "ON_TICK", lambda pl: None)
    rc = _main(tmp_path, "--hz", "50", "--parts", "rise,sit")[0]
    assert rc == 0
    assert "in your hand" in seen[0] and "Put the duck down" in seen[1] and "leans 41 deg forward" in seen[2] and not seen[3].startswith("Not flat")
    names = list(C53F["joint_names"])
    k = names.index("left_knee")
    glide = [q for n, q in sent if n == 1]
    assert abs(glide[-1][k] - harness.SIT_LEFT_DEG["knee"]) < 0.1 and np.abs(np.diff(glide, axis=0)).max() < 1.5
    waiting = [q for n, q in sent if n == 2]
    assert not waiting or np.abs(np.array(waiting) - glide[-1]).max() < 0.1    # nothing moves until it is flat


def test_a_zero_taken_while_moving_is_taken_again_on_the_table(tmp_path, monkeypatch):
    """2026-12-25: the zero was 39 deg/s wrong and the upright duck was stopped at '34 deg'."""
    n, bias, starts = [0], [np.radians([-13.0, 35.0, -8.0])], []
    real = RegIO.read_imu

    def cal(self, seconds=1.0):
        n[0] += 1
        bias[0] = np.radians([-13.0, 35.0, -8.0]) if n[0] < 3 else np.zeros(3)    # moving for the first two, then still
    monkeypatch.setattr(RegIO, "calibrate_imu", cal)
    monkeypatch.setattr(RegIO, "read_imu", lambda self: (real(self)[0], real(self)[1] - bias[0]))
    monkeypatch.setattr(play, "ON_TICK", lambda pl: starts.append(np.degrees(np.arccos(-pl.h.g_b[2]))))
    rc = _main(tmp_path, "--hz", "50", "--parts", "rise,sit")[0]
    assert rc == 0 and n[0] == 3 and max(starts) < 5


# ---------------------------------------------------------------------------------------------------- the stomp, the fast IMU
def test_stomp_is_smooth_starts_from_rest_and_stays_inside_the_joints(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(play, "ON_TICK", lambda pl: sent.append((pl.h.label, pl.h.q_cmd.copy(), pl.G)))
    rc, _ = _main(tmp_path, "--hz", "50", "--parts", "rise,stomp,sit", "--play-opts",
                  "hz=50,parts=rise+stomp+sit,stomp_t=0.45+0.6,stomp_push=4.5,stomp_rock=6,stomp_lift=2,stomp_head=0+8,stomp_neck=4")
    assert rc == 0
    lab = [s[0] for s in sent]
    runs = sorted({x for x in lab if x.startswith("play stomp") and "push" in x})
    assert len(runs) == 4
    R = np.array(C53F["joint_range_rad"])
    for r in runs:
        k = [i for i, x in enumerate(lab) if x == r]
        Q = np.array([sent[i][1] for i in range(k[0] - 1, k[-1] + 2)])
        assert np.degrees(np.abs(Q[1] - Q[0]).max()) < 0.4                     # first tick = where it stands
        assert np.degrees(np.abs(np.diff(Q, axis=0)).max()) < 4.0              # the harness's own step limit
        assert (Q > R[:, 0]).all() and (Q < R[:, 1]).all()
        assert np.degrees(np.abs(Q[-1] - Q[0]).max()) < 0.4


def test_stomp_squat_repeats_and_never_stands_up_after_a_trip(tmp_path, monkeypatch):
    for guard, tripped in ((13, False), (8, True)):
        (tmp_path / str(guard)).mkdir()
        sent = []
        monkeypatch.setattr(play, "ON_TICK", lambda pl: sent.append((pl.h.label, pl.q_base.copy(), pl)))
        real = play.Play._balance_and_guard

        def tip(self, real=real, tripped=tripped):
            real(self)
            if tripped and self.stomping and self.guard and abs(self.stomp_lean[1]) + self.sway_now > 4:
                raise play.Tipped("test")
        monkeypatch.setattr(play.Play, "_balance_and_guard", tip)
        rc, _ = _main(tmp_path / str(guard), "--hz", "50", "--parts", "rise,stomp,sit", "--play-opts",
                      f"hz=50,parts=rise+stomp+sit,stomp_t=1.6,stomp_push=3,stomp_ramp=1,stomp_crouch=8,stomp_repeat=2,stomp_guard={guard}")
        monkeypatch.setattr(play.Play, "_balance_and_guard", real)
        assert rc == 0
        hip = sent[0][2].names.index("left_hip_pitch")
        tries = {x for x, _, _ in sent if "push" in x}
        assert len(tries) == (1 if tripped else 2)
        Q = np.degrees([q for x, q, _ in sent if "push" in x or "guard" in x])
        G = math.degrees(sent[0][2].G[hip])
        assert abs(Q[0][hip] - G - 7.9) < 0.6                       # hip motor 52.6 -> 60.5
        assert Q[:, hip].min() > G + 3                              # stays in the squat, also after the trip
        assert np.degrees(np.abs(np.diff([q for _, q, _ in sent], axis=0)).max()) < 4.0
        assert sent[0][2].is_sitting()


def test_stomp_turn_moves_only_the_hip_yaws_and_ends_where_it_began(tmp_path, monkeypatch):
    out = {}
    for turn in (0, 6):
        (tmp_path / str(turn)).mkdir()
        sent = []
        monkeypatch.setattr(play, "ON_TICK", lambda pl: sent.append((pl.h.label, pl.q_base.copy())))
        rc, _ = _main(tmp_path / str(turn), "--hz", "50", "--parts", "rise,stomp,sit", "--play-opts",
                      f"hz=50,parts=rise+stomp+sit,stomp_t=0.75,stomp_push=4,stomp_crouch=12,stomp_turn={turn},stomp_sphase=0.05")
        assert rc == 0
        out[turn] = np.degrees(np.array([q for x, q in sent if x.startswith("play stomp 1 T")]))
    n = min(len(q) for q in out.values())
    d = out[6][:n] - out[0][:n]
    yaw = [k for k, x in enumerate(C53F["joint_names"]) if x.endswith("hip_yaw")]
    other = [k for k in range(d.shape[1]) if k not in yaw]
    assert np.abs(d[:, other]).max() < 1e-6
    assert 2.8 < np.abs(d[:, yaw]).max() < 3.05 and np.abs(d[[0, -1]]).max() < 0.3
    assert np.abs(np.diff(d, axis=0)).max() < 1.0


def test_stomp_stride_is_smooth_and_ends_where_it_began(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(play, "ON_TICK", lambda pl: sent.append((pl.h.label, pl.h.q_cmd.copy())))
    rc, _ = _main(tmp_path, "--hz", "50", "--parts", "rise,stomp,sit", "--play-opts",
                  "hz=50,parts=rise+stomp+sit,stomp_t=0.75,stomp_push=4,stomp_crouch=6,stomp_lift=6,stomp_stride=20,stomp_sphase=0.06")
    assert rc == 0
    Q = np.degrees(np.array([q for x, q in sent if x.startswith("play stomp 1 T")]))
    R = np.degrees(np.array(C53F["joint_range_rad"]))
    assert (Q > R[:, 0]).all() and (Q < R[:, 1]).all()
    assert np.abs(np.diff(Q, axis=0)).max() < 3.4 and np.abs(Q[-1] - Q[0]).max() < 0.6
    assert np.ptp(Q[:, list(C53F["joint_names"]).index("left_hip_pitch")]) > 5


def test_stomp_original_style_is_smooth_and_needs_its_support(tmp_path, monkeypatch):
    base = "hz=50,parts=rise+stomp+sit,stomp_rock=3,stomp_lift=18,stomp_duty=0.5,stomp_phase=0,"
    for bad in ("stomp_t=0.7,stomp_push=4", "stomp_t=0.7,stomp_push=2,stomp_bounce=4.5", "stomp_t=0.7,stomp_push=4,stomp_bounce=6"):
        with pytest.raises(ValueError):
            play.parse_opts(base + bad)
    sent = []
    monkeypatch.setattr(play, "ON_TICK", lambda pl: sent.append((pl.h.label, pl.h.q_cmd.copy())))
    rc, _ = _main(tmp_path, "--hz", "50", "--parts", "rise,stomp,sit", "--play-opts", base + "stomp_t=0.7,stomp_push=4,stomp_bounce=4.5")
    assert rc == 0
    Q = np.degrees(np.array([q for x, q in sent if x.startswith("play stomp 1 T")]))
    R = np.degrees(np.array(C53F["joint_range_rad"]))
    assert (Q > R[:, 0]).all() and (Q < R[:, 1]).all()
    assert np.abs(np.diff(Q, axis=0)).max() < 3.5 and np.abs(Q[-1] - Q[0]).max() < 0.6


def test_stomp_next_try_waits_until_the_rocking_is_gone(tmp_path):
    import types
    def wait(swing):
        me = types.SimpleNamespace(err_p=0.0, t=0.0, said=[])
        def stay(s, label):
            me.t += s; me.err_p = swing(me.t) * np.sin(2 * np.pi * me.t / 0.6 + 0.4)
        me.stay, me.say = stay, me.said.append
        return play.Play.calm(me, "x"), me.t
    ok, t = wait(lambda t: 0.3)
    assert ok and t == pytest.approx(0.8)                                   # quiet already: one swing is watched, then on
    ok, t = wait(lambda t: 4 * np.exp(-t))
    assert ok and 1.2 < t < 2.6                                             # dies out: waits for it
    ok, t = wait(lambda t: 3.0)
    assert not ok and t == pytest.approx(play.CALM_MAX_S)                   # never dies: no further try


def test_stomp_limits_refuse(tmp_path):
    for bad in ("stomp_crouch=20", "stomp_repeat=9", "stomp_guard=25", "stomp_push=12", "stomp_t=0.2", "stomp_ramp=0.1", "stomp_t=0.45,stomp_lift=8"):
        with pytest.raises(harness.MapError, match="stomp"):
            _main(tmp_path, "--play-opts", "parts=rise+stomp," + bad)


class OldImu:
    made = 0

    def __init__(self, *a):
        OldImu.made += 1
        self.bias = np.zeros(3)

    def read(self):
        return np.array([0, 0, 1.0]), np.zeros(3)


def test_fast_imu_runs_restores_and_hands_back(tmp_path):
    import imu_fast
    p = tmp_path / "map.json"
    p.write_text(json.dumps(full_map()))
    io = RegIO(harness.JointMap(full_map(), C53F))
    io.imu, io.fake_imu_chip = OldImu(), True
    rc = play.main(["--yes", "--map", str(p), "--log-dir", str(tmp_path), "--play-opts", "parts=rise+sit,imu_fast=1"], io=io)
    assert rc == 0 and isinstance(io.imu, OldImu)
    s = imu_fast.summary(next(tmp_path.glob("play_*_imu.bin")))
    assert abs(s["true_rate_hz"] - 500) < 15 and s["overflows"] == 0 and abs(s["gravity_g"] - 1) < 0.01


def test_fast_imu_falls_back_when_the_worker_dies(tmp_path):
    import imu_fast
    f = imu_fast.FastImu(str(tmp_path / "x_imu.bin"), fake=True, make_direct=OldImu, say=lambda m: None)
    f.read()
    f.p.kill()
    f.p.wait()
    import time
    time.sleep(0.1)
    a, _ = f.read()
    assert isinstance(f.direct, OldImu) and a[2] == 1.0 and not list(tmp_path.glob("imu_fast_*"))


def test_viewer_tap_sends_what_the_loop_read_and_never_raises():
    import socket
    from types import SimpleNamespace as NS
    jm = harness.JointMap(full_map(), C53F)
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(1)
    tap = play.ViewerTap(jm)
    tap.ADDR = rx.getsockname()
    st = {j: dict(pos=1000 + j, load=-j) for j in range(14)}
    pl = NS(h=NS(_fl_tick=dict(status=st), q_cmd=np.zeros(14), mask=np.ones(14, bool)))
    tap(pl), tap(pl)
    msg = [rx.recv(2048).decode().split() for _ in range(4)]
    assert {(m[0], m[1]) for m in msg} == {("st", "pos"), ("st", "load"), ("scs", "pos"), ("scs", "load")}
    j = jm.servo.index("st3215")
    assert f"{jm.ids[j]}:{1000 + j}" in next(m for m in msg if m[:2] == ["st", "pos"])
    for _ in range(20):
        tap(NS(h=None))
    assert tap.errors == 5

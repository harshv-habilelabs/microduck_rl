"""deploy/harness.py: the robot-side runner of the phase-walk policy.

CPU only. The pure-harness tests use fake robots (no mujoco); the last few run the
harness against the repo's deployment sim (deploy/sim_robot_io.py) and need mujoco +
the phase-probe ONNX (skipped if that file is absent).
"""

from __future__ import annotations

import copy
import csv
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPLOY = os.path.join(ROOT, "deploy")
sys.path.insert(0, DEPLOY)

import harness  # noqa: E402

ONNX = os.path.join(os.path.dirname(ROOT), "phase_probe", "lightdr_749.onnx")
needs_onnx = pytest.mark.skipif(not os.path.exists(ONNX), reason="phase-probe ONNX not present")
C = json.load(open(os.path.join(DEPLOY, "policy_constants.json")))
RMAP = json.load(open(os.path.join(DEPLOY, "robot_map.json")))
HOME = np.asarray(C["home_rad"])
REF = np.asarray(C["ref_pose"]["q_rad"])

IDS = [3, 5, 9, 2, 8, 15, 21, 22, 23, 4, 1, 7, 6, 10]
SIGN = [1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1]
ZERO = [2048, 2000, 2100, 1990, 2048, 2060, 500, 512, 530, 2048, 2101, 1999, 2095, 2010]


def full_map(confirmed=True):
    m = copy.deepcopy(RMAP)
    m["servo_types"]["scs0009"].update(steps_per_rev=1024, range_deg=300.0)
    for i, j in enumerate(m["joints"]):
        j.update(id=IDS[i], sign=SIGN[i], zero_steps=ZERO[i], id_confirmed=True, sign_zero_confirmed=confirmed)
    m["imu"].update(up=[0, 0, 1], fwd=[-1, 0, 0], confirmed=True)
    return m


class Silent(harness.ConsoleUI):
    def __init__(self, answers=None):
        super().__init__(yes=True)
        self.lines, self.answers = [], dict(answers or {})

    def say(self, msg=""):
        self.lines.append(msg)

    def ask(self, msg, default=""):
        self.lines.append(msg)
        for k, v in self.answers.items():
            if k in msg:
                return v
        return default


class FakeIO(harness.RobotIO):
    """A robot that holds whatever it is told; IMU from a settable body gravity."""

    def __init__(self, jm_true, q=None):
        self.jm_true = jm_true
        self.q = HOME.copy() if q is None else np.asarray(q, float)
        self.t = 0.0
        self.g_body = np.array([0.0, 0.0, -1.0])
        self.w_body = np.zeros(3)
        self.frame = harness.ImuFrame([0, 0, 1], [-1, 0, 0])
        self.calls = []
        self.fail_reads = set()
        self.temps = {}
        self.writes = 0

    def now(self):
        return self.t

    def sleep(self, dt):
        self.t += max(dt, 0.0) if dt > 0 else 1e-4

    def read_steps(self, mask):
        self.calls.append("read")
        s = self.jm_true.rad_to_steps(self.q)
        s[list(self.fail_reads)] = np.nan
        return np.where(mask, s, np.nan)

    def write_steps(self, steps, mask, slow=False):
        self.calls.append("write")
        self.writes += 1
        q = self.jm_true.steps_to_rad(steps)
        self.q = np.where(mask, q, self.q)

    def torque(self, on, mask):
        self.calls.append(f"torque_{on}")

    def read_imu(self):
        self.calls.append("imu")
        R_sb = self.frame.R.T
        return R_sb @ (-self.g_body), R_sb @ self.w_body

    def read_status(self, j):
        t = self.temps.get(j)
        if isinstance(t, list):
            return {"temp": t.pop(0) if t else 30}
        return {"temp": 30 if t is None else t}

    def read_register(self, j, addr, n):
        return [16] if self.jm_true.servo[j] == "st3215" else [15]


class ZeroPolicy:
    def __call__(self, obs):
        return np.zeros(14, np.float32)


def make_h(io, m=None, ui=None, **kw):
    m = m or full_map()
    jm = harness.JointMap(m, C)
    io.bind(jm)
    return harness.Harness(io, jm, C, m, policy=ZeroPolicy(), ui=ui or Silent(), stop_file=kw.pop("stop_file", None),
                           verbose=False, **kw)


# ----------------------------------------------------------------------------- constants


def test_constants_match_repo():
    """policy_constants.json == what make_constants.py builds from the repo now."""
    import make_constants

    built = json.loads(json.dumps(make_constants.build()))
    assert built == C, "re-run: uv run python deploy/make_constants.py"


def test_nobatt_constants_match_repo():
    """policy_constants_nobatt.json == make_constants.build(nobatt=True); same leg geometry as the battery file."""
    import make_constants

    nb = json.load(open(os.path.join(DEPLOY, "policy_constants_nobatt.json")))
    assert json.loads(json.dumps(make_constants.build(nobatt=True))) == nb, \
        "re-run: uv run python deploy/make_constants.py --nobatt"
    assert nb["ref_pose"] == C["ref_pose"] and nb["feet_kinematics"] == C["feet_kinematics"]


def test_constants_basics():
    assert C["obs_dim"] == 63 and C["action_dim"] == 14
    assert sum(n for _, n in C["obs_layout"]) == 63
    assert C["action_scale"] == 1.0 and C["gait_period_s"] == 0.50 and C["control_dt_s"] == 0.02
    assert C["servo_kp_fw"] == {"st3215": 32.0, "scs0009": 15.0}
    rng = np.asarray(C["joint_range_rad"])
    assert np.all(rng[:, 0] < HOME) and np.all(HOME < rng[:, 1])
    assert np.all(rng[:, 0] < REF) and np.all(REF < rng[:, 1])
    assert [j["name"] for j in RMAP["joints"]] == C["joint_names"]


def test_reference_pose_is_straight_vertical_legs_flat_feet():
    geo = C["ref_pose"]["geometry_check"]
    for side in ("left", "right"):
        g = geo[side]
        assert abs(g["knee_x_minus_hip_x_mm"]) < 0.05 and abs(g["ankle_x_minus_hip_x_mm"]) < 0.05
        assert g["sole_tilt_deg"] < 0.05 and abs(g["foot_yaw_deg"]) < 0.05
    assert abs(geo["head"]["head_pitch_axis_x_minus_neck_axis_x_mm"]) < 0.05
    assert abs(geo["head"]["camera_pitch_deg"]) < 0.05
    names = C["joint_names"]
    ref = dict(zip(names, np.degrees(REF)))
    assert ref["left_hip_pitch"] == pytest.approx(-ref["right_hip_pitch"], abs=0.01)
    assert 30 < ref["left_hip_pitch"] < 33 and 30 < ref["left_knee"] < 33  # the CAD's 31.4 deg knee bend undone
    assert ref["left_hip_yaw"] == ref["left_hip_roll"] == 0.0


# ----------------------------------------------------------------------------- runtime deps


def test_harness_imports_without_mujoco_or_torch():
    code = (
        "import sys\n"
        "for m in ('mujoco', 'torch', 'mjlab', 'mjlab_microduck', 'warp'): sys.modules[m] = None\n"
        f"sys.path.insert(0, {DEPLOY!r})\n"
        "import harness, json, numpy as np\n"
        f"c = json.load(open({os.path.join(DEPLOY, 'policy_constants.json')!r}))\n"
        "ob = harness.ObsBuilder(c)\n"
        "o = ob.build(np.zeros(3), np.array([0,0,-1.]), np.array(c['home_rad']), np.zeros(14), np.zeros(14), [0.1,0,0], 3)\n"
        "assert o.shape == (63,)\n"
        f"p = {ONNX!r}\n"
        "import os\n"
        "if os.path.exists(p): print(harness.Policy(p, c)(o).shape)\n"
        "assert not any(k in sys.modules and sys.modules[k] is not None for k in ('mujoco', 'torch'))\n"
        "print('ok')\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "ok" in out.stdout


# ----------------------------------------------------------------------------- map / refusal


def test_placeholder_map_refuses_before_touching_the_bus():
    io = FakeIO(harness.JointMap(full_map(), C))
    for mode in ("stand", "walk"):
        with pytest.raises(harness.MapError) as e:
            harness.main([mode, "--yes", "--map", os.path.join(DEPLOY, "robot_map.json")], io=io)
        assert "confirmed=false" in str(e.value) and "sign" in str(e.value)
    assert io.calls == []
    probs = harness.JointMap(RMAP, C).problems()
    assert len(probs) == 14  # every joint still has nulls / is unconfirmed


def test_unconfirmed_map_refuses(tmp_path):
    p = tmp_path / "map.json"
    p.write_text(json.dumps(full_map(confirmed=False)))
    io = FakeIO(harness.JointMap(full_map(), C))
    with pytest.raises(harness.MapError):
        harness.main(["walk", "--yes", "--map", str(p), "--onnx", ONNX], io=io)
    assert io.calls == []


def test_calibrate_refuses_unconfirmed_legs(tmp_path):
    m = full_map()
    m["joints"][3]["sign_zero_confirmed"] = False  # left_knee
    p = tmp_path / "map.json"
    p.write_text(json.dumps(m))
    io = FakeIO(harness.JointMap(full_map(), C))
    with pytest.raises(harness.MapError, match="left_knee"):
        harness.main(["calibrate", "--yes", "--map", str(p), "--log-dir", str(tmp_path)], io=io)
    assert "torque_True" not in io.calls


def test_head_absent_only_needs_legs_and_neck():
    m = full_map()
    for j in m["joints"][6:9]:
        j.update(id=None, sign=None, zero_steps=None, id_confirmed=False, sign_zero_confirmed=False)
    assert harness.JointMap(m, C, use_head=True).problems()
    jm = harness.JointMap(m, C, use_head=False)
    assert jm.problems() == []
    assert list(np.flatnonzero(~jm.active)) == [6, 7, 8]


def test_sign_and_zero_round_trip():
    jm = harness.JointMap(full_map(), C)
    rng = np.random.default_rng(0)
    q = rng.uniform(-1, 1, 14)
    assert np.allclose(jm.steps_to_rad(jm.rad_to_steps(q)), q, atol=1e-12)
    s = jm.rad_to_steps(np.zeros(14))
    assert np.allclose(s, ZERO)
    # sign: +0.1 rad moves the step count by sign * 0.1 / rad_per_step
    d = jm.rad_to_steps(np.full(14, 0.1)) - s
    assert np.allclose(np.sign(d), SIGN)
    assert d[0] == pytest.approx(0.1 / (2 * math.pi / 4096))
    assert d[6] == pytest.approx(0.1 / math.radians(300 / 1024))


# ----------------------------------------------------------------------------- safety


def test_tilt_cutoff_holds_then_releases():
    io = FakeIO(harness.JointMap(full_map(), C))
    h = make_h(io)
    h.startup(ping=False)
    rate = math.radians(4) / 0.02  # falling forward at 3.5 rad/s from tick 20 on

    def on_tick(hh, r):
        if hh.tick >= 20:
            th = (hh.tick - 19) * math.radians(4)
            io.g_body = np.array([math.sin(th), 0.0, -math.cos(th)])
            io.w_body = np.array([0.0, rate, 0.0])

    with pytest.raises(harness.Fault, match="tilt"):
        h.run_policy(duration=5.0, on_tick=on_tick)
    assert h.tick <= 30  # 35 deg is passed at tick ~28: the gyro-led filter follows a fall at once
    io.calls.clear()
    h.stop_sequence("tilt", choice="r")
    assert io.calls.index("write") < io.calls.index("torque_False")  # hold first, then release


def test_tilt_35_not_34():
    io = FakeIO(harness.JointMap(full_map(), C))
    h = make_h(io, gravity_mode="accel")
    h.startup(ping=False)
    for deg, faults in ((34.0, False), (36.0, True)):
        a = math.radians(deg)
        io.g_body = np.array([0.0, math.sin(a), -math.cos(a)])
        h.read_imu()
        if faults:
            with pytest.raises(harness.Fault):
                h.check_faults()
        else:
            h.check_faults()


def test_stop_file(tmp_path):
    f = tmp_path / "stop"
    io = FakeIO(harness.JointMap(full_map(), C))
    h = make_h(io, stop_file=str(f))
    h.startup(ping=False)
    h.run_policy(max_ticks=5)
    f.write_text("")
    with pytest.raises(harness.Fault, match="stop file"):
        h.run_policy(max_ticks=5)


def test_temperature_needs_three_hot_checks_and_ignores_jumps():
    io = FakeIO(harness.JointMap(full_map(), C))
    h = make_h(io)
    h.startup(ping=False)

    def check(t):
        io.temps[0] = [t]
        h._temp_i = 0
        h.check_faults()

    check(36)
    check(78)  # 36 -> 78 C between two checks: a garbled reply (seen on the robot), ignored
    check(36)
    for t in (45, 55, 62, 64):  # real heating: rises gradually
        check(t)
    with pytest.raises(harness.Fault, match="66 C"):
        check(66)  # third hot check in a row


def test_read_failures_reuse_last_then_stop_after_five():
    io = FakeIO(harness.JointMap(full_map(), C))
    h = make_h(io)
    h.startup(ping=False)
    q_before = h.q.copy()
    io.fail_reads = {3}
    for _ in range(4):
        q, _ = h.read_joints()
        assert q[3] == q_before[3]
    with pytest.raises(harness.Fault, match="left_knee"):
        h.read_joints()
    io.fail_reads = set()
    h.fail[:] = 0
    h.read_joints()


def test_targets_clamped_to_trained_range():
    io = FakeIO(harness.JointMap(full_map(), C))
    h = make_h(io)
    q, n = h.send(HOME + 10.0, policy=True)  # a scripted write this far would be refused as a step
    assert n == 14 and np.allclose(q, np.asarray(C["joint_range_rad"])[:, 1])


def test_kp_mismatch_is_reported():
    io = FakeIO(harness.JointMap(full_map(), C))
    h = make_h(io)
    msgs = h.check_gains()
    assert any("left_knee: P gain 16" in m and "MISMATCH" in m for m in msgs)
    assert any("head_pitch: P register address unknown" in m for m in msgs)


# ----------------------------------------------------------------------------- contract


def test_phase_obs_matches_training_rule():
    pytest.importorskip("mjlab_microduck")
    from mjlab_microduck.phase_walk import reference as ref

    ob = harness.ObsBuilder(C)
    for tick in range(0, 400, 7):
        for tw in ([0, 0, 0], [0.001, 0, 0], [0.0011, 0, 0], [0.2, 0, 0], [0, 0, -0.05]):
            want = ref.phase_obs(np.array(tw), ref.phase_at(tick))
            assert np.allclose(ob.phase_obs(np.array(tw), tick), want, atol=1e-6)


def test_obs_layout():
    ob = harness.ObsBuilder(C)
    q = HOME + 0.1
    o = ob.build(np.array([1, 2, 3.]), np.array([4, 5, 6.]), q, np.full(14, 7.), np.full(14, 8.), [0.2, 0, 0], 0)
    assert np.allclose(o[0:3], [1, 2, 3]) and np.allclose(o[3:6], [4, 5, 6])
    assert np.allclose(o[6:20], 0.1) and np.allclose(o[20:34], 7) and np.allclose(o[34:48], 8)
    assert np.allclose(o[48:51], [0.2, 0, 0]) and np.allclose(o[51:61], 0)
    assert np.allclose(o[61:63], [0, 1])  # tick 0: sin 0, cos 0


def test_command_ramp():
    r = harness.CommandRamp(step=0.05, interval_ticks=10, cap=0.2)
    r.set_target(0.3)
    assert r.target == 0.2
    v = [r.tick() for _ in range(60)]
    assert v[0] == 0.05 and v[9] == 0.05 and v[10] == 0.1 and v[30] == 0.2 and max(v) == 0.2
    assert max(np.diff(v)) <= 0.05 + 1e-12
    r.set_target(0.0)
    v = [r.tick() for _ in range(60)]
    assert min(np.diff([0.2] + v)) >= -0.05 - 1e-12 and v[-1] == 0.0
    r.set_target(-0.1)
    assert r.target == 0.0  # trained forward-only


def test_walk_keys_and_quit():
    io = FakeIO(harness.JointMap(full_map(), C))
    h = make_h(io, ramp=harness.CommandRamp(0.05, 10, 0.2))
    h.startup(ping=False)

    class Keys:
        def __init__(self):
            self.k = 0

        def keys(self):
            self.k += 1
            return {1: ["up"], 2: ["w"], 3: ["up", "up", "up"], 60: ["q"]}.get(self.k, [])

    seen = []
    reason, _ = h.run_policy(keyboard=Keys(), duration=20.0, on_tick=lambda hh, r: seen.append(hh.ramp.current))
    assert reason == "quit"
    assert max(seen) == 0.2 and seen[-1] == 0.0


def test_gravity_filter_tracks_rotation_and_ignores_impacts():
    est = harness.GravityEstimator("filter", tau=1.0)
    est.reset(np.array([0, 0, 1.0]))
    w = np.array([0, 0.5, 0])  # pitch forward 0.5 rad/s for 1 s
    for k in range(50):
        th = 0.5 * (k + 1) * 0.02
        g_true = np.array([math.sin(th), 0, -math.cos(th)])
        est.update(-g_true, w, 0.02)
    assert np.degrees(np.arccos(est.g @ g_true)) < 0.5
    g0 = est.g.copy()
    est.update(np.array([3.0, 0, 0]), np.zeros(3), 0.02)  # 3 g impact sideways: ignored
    assert np.allclose(est.g, g0)


# ----------------------------------------------------------------------------- guided setup


@pytest.mark.parametrize("opt", range(8))
def test_imu_mount_solver_finds_each_flat_option(opt):
    up_s, fwd, label = harness.FLAT_BOARD_OPTIONS[opt]
    up, fwd = np.array([0, 0, up_s], float), np.array(fwd, float)
    y = np.cross(up, fwd)
    tilt = math.radians(30)
    a_up = up * 1.0 + np.array([0.01, -0.02, 0.0])
    a_tilt = math.cos(tilt) * up - math.sin(tilt) * fwd  # leaning forward: reading gains a backward part
    got_up, got_fwd, got_label, rep = harness.solve_imu_mount(a_up, a_tilt, tilt * y)
    assert got_label == label and rep["ok"]
    assert np.allclose(got_up, up) and np.allclose(got_fwd, fwd)
    # body gravity upright through the found frame is (0, 0, -1)
    f = harness.ImuFrame(got_up, got_fwd)
    assert np.allclose(-f.to_body(a_up / np.linalg.norm(a_up)), [0, 0, -1], atol=0.03)
    _, _, _, rep = harness.solve_imu_mount(a_up, a_tilt, -tilt * y)  # gyro disagrees
    assert not rep["ok"]


def test_default_imu_is_the_photographed_mount():
    f = harness.ImuFrame(RMAP["imu"]["up"], RMAP["imu"]["fwd"])
    assert np.allclose(f.R, np.diag([-1, -1, 1]))  # body x = -chip x, body y = -chip y, body z = chip z


class SetupIO(FakeIO):
    """Raw-ID robot for check --setup: the user's hand is simulated from the prompts."""

    def __init__(self, jm_true):
        super().__init__(jm_true, q=REF.copy())
        self.moving = None

    def scan(self, ids):
        return [i for i in ids if i in IDS]

    has_head_driver = True

    def read_raw(self, servo, sid):
        j = IDS.index(sid)
        if self.jm_true.servo[j] != servo:
            return None
        q = self.q.copy()
        return float(self.jm_true.rad_to_steps(q)[j])

    def torque_ids(self, servo, ids, on):
        self.calls.append(f"torque_ids_{servo}_{on}")


class HandUI(Silent):
    def __init__(self, io, names, upside_down=False):
        super().__init__({"Write them": "y", "torque OFF": "y"})
        self.io, self.names = io, names

    def say(self, msg=""):
        super().say(msg)
        for i, n in enumerate(self.names):
            if msg.startswith(f"\n== {n}:") or msg.startswith(f"\n== {n} ("):
                self.io.q = REF.copy()
                self.io.q[i] += math.radians(25) * (1 if i != 4 else 1)  # move in the + direction
                self.io.t += 0.0
        if "put it back" in msg:
            self.io.q = REF.copy()

    def ask(self, msg, default=""):
        if "TILT IT FORWARD" in msg:
            tilt = math.radians(30)
            self.io.g_body = np.array([math.sin(tilt), 0, -math.cos(tilt)])
        return super().ask(msg, default)


def _setup_map(tmp_path, m=None):
    m = copy.deepcopy(RMAP) if m is None else m
    m["servo_types"]["scs0009"].update(steps_per_rev=1024, range_deg=300.0)
    p = tmp_path / "robot_map.json"
    p.write_text(json.dumps(m))
    return m, p


def test_robot_map_ids_confirmed_signs_not():
    by = {j["name"]: j for j in RMAP["joints"]}
    want = dict(left_hip_yaw=3, left_hip_roll=5, left_hip_pitch=9, left_knee=2, left_ankle=8, neck_pitch=15,
                right_hip_yaw=4, right_hip_roll=1, right_hip_pitch=7, right_knee=6, right_ankle=10)
    for n, sid in want.items():
        assert by[n]["id"] == sid and by[n]["id_confirmed"] is True, n
    for n, sid in dict(head_roll=12, head_yaw=13, head_pitch=14).items():  # engineer table; setup confirms
        assert by[n]["id"] == sid and by[n]["id_confirmed"] is False, n
    assert all(j["sign_zero_confirmed"] is False and "confirmed" not in j for j in RMAP["joints"])
    assert RMAP["bus"]["head_read_every"] == 1 and RMAP["bus"]["sync_read_timeout_s"] > 0


def test_guided_setup_finds_signs_zeros_and_head_ids(tmp_path):
    jm_true = harness.JointMap(full_map(), C)
    io = SetupIO(jm_true)
    m, p = _setup_map(tmp_path)  # IDs from the photos (confirmed), head IDs unknown, all signs/zeros null
    jm = harness.JointMap(m, C)
    io.bind(jm)
    ui = HandUI(io, C["joint_names"])
    args = harness.build_parser().parse_args(["check", "--setup", "--map", str(p), "--only", "joints"])
    assert harness.check_setup(io, jm, C, m, args, ui) == 0
    out = json.loads(p.read_text())
    for i, j in enumerate(out["joints"]):
        assert j["id"] == IDS[i], (j["name"], j["id"])
        assert j["sign"] == SIGN[i], j["name"]
        assert abs(j["zero_steps"] - ZERO[i]) <= 0.5, (j["name"], j["zero_steps"])
        assert j["sign_zero_confirmed"] is True and j["id_confirmed"] is True
    assert harness.JointMap(out, C).problems() == []
    text = "\n".join(ui.lines)
    assert "new ID for head_pitch: 14 -> 21" in text and "DIRECTION CHECK (about 2 minutes)" in text
    assert "STOP" not in text


def test_keep_signs_skips_the_hand_move_for_preset_joints(tmp_path):
    jm_true = harness.JointMap(full_map(), C)
    io = SetupIO(jm_true)
    m = copy.deepcopy(RMAP)
    for i, j in enumerate(m["joints"]):
        j["sign"] = SIGN[i] if j["servo"] == "st3215" and j["name"] != "neck_pitch" else None
    m, p = _setup_map(tmp_path, m)
    jm = harness.JointMap(m, C)
    io.bind(jm)
    ui = HandUI(io, C["joint_names"])
    args = harness.build_parser().parse_args(["check", "--setup", "--map", str(p), "--only", "joints", "--keep-signs"])
    assert harness.check_setup(io, jm, C, m, args, ui) == 0
    out = json.loads(p.read_text())
    for i, j in enumerate(out["joints"]):
        assert j["sign"] == SIGN[i] and abs(j["zero_steps"] - ZERO[i]) <= 0.5, j["name"]
        assert j["sign_zero_confirmed"] is True
    text = "\n".join(ui.lines)
    assert "-- left_knee (servo ID 2): sign -1 from robot_map.json (--keep-signs)" in text
    assert "== neck_pitch (servo ID 15): move it" in text and "STOP" not in text


def test_motor_dirs_turns_the_servo_and_asks(tmp_path):
    class MotorIO(SetupIO):
        def write_steps(self, steps, mask, slow=False):
            for j in np.flatnonzero(mask):
                rps = self.jm_true.rad_per_step[j]
                self.q[j] = SIGN[j] * (steps[j] - ZERO[j]) * rps

        def torque(self, on, mask):
            self.calls.append(f"torque_{on}_{list(np.flatnonzero(mask))}")

    class EyeUI(Silent):
        def __init__(self, io):
            super().__init__({"Write them": "y", "torque OFF": "y"})
            self.io = io

        def ask(self, msg, default=""):
            if msg.strip().startswith("Did the"):
                j = next(k for k, n in enumerate(C["joint_names"]) if f"{n} (" in self.last)
                return "y" if self.io.peak[j] > REF[j] else "n"
            return super().ask(msg, default)

        def say(self, msg=""):
            super().say(msg)
            if msg.startswith("\n== "):
                self.last = msg

    jm_true = harness.JointMap(full_map(), C)
    io = MotorIO(jm_true)
    io.peak = REF.copy()
    orig = io.write_steps

    def track(steps, mask, slow=False):
        orig(steps, mask, slow)
        for j in np.flatnonzero(mask):
            if abs(io.q[j] - REF[j]) > abs(io.peak[j] - REF[j]):
                io.peak[j] = io.q[j]
    io.write_steps = track
    m = copy.deepcopy(RMAP)
    for i, j in enumerate(m["joints"]):
        j["id"] = IDS[i]
        j["sign"] = SIGN[i] if j["servo"] == "st3215" and j["name"] != "neck_pitch" else None
    m, p = _setup_map(tmp_path, m)
    jm = harness.JointMap(m, C)
    io.bind(jm)
    ui = EyeUI(io)
    args = harness.build_parser().parse_args(["check", "--setup", "--map", str(p), "--only", "joints",
                                              "--keep-signs", "--motor-dirs"])
    assert harness.check_setup(io, jm, C, m, args, ui) == 0
    out = json.loads(p.read_text())
    for i, j in enumerate(out["joints"]):
        assert j["sign"] == SIGN[i] and abs(j["zero_steps"] - ZERO[i]) <= 0.5, j["name"]
        assert j["sign_zero_confirmed"] is True
    assert any(c.startswith("torque_False") for c in io.calls)
    assert np.allclose(io.q, REF, atol=1e-6)  # every servo went back


def test_setup_stops_when_the_wiring_disagrees_with_a_confirmed_id(tmp_path):
    jm_true = harness.JointMap(full_map(), C)
    io = SetupIO(jm_true)
    m = copy.deepcopy(RMAP)
    m["joints"][2]["id"], m["joints"][3]["id"] = 2, 9  # the map says hip_pitch 2 / knee 9, the robot is wired 9 / 2
    m, p = _setup_map(tmp_path, m)
    before = p.read_text()
    jm = harness.JointMap(m, C)
    io.bind(jm)
    ui = HandUI(io, C["joint_names"])
    args = harness.build_parser().parse_args(["check", "--setup", "--map", str(p), "--only", "joints"])
    assert harness.check_setup(io, jm, C, m, args, ui) == 4
    assert p.read_text() == before  # nothing written, IDs not rewritten
    text = "\n".join(ui.lines)
    assert "servo ID 9 moved, not ID 2" in text and "wiring and the photo disagree" in text


def test_reference_reading_is_a_2s_average_and_rejects_motion(tmp_path):
    jm_true = harness.JointMap(full_map(), C)

    class Shaky(SetupIO):
        shake_deg = 0.0
        reads = 0

        def read_raw(self, servo, sid):
            v = super().read_raw(servo, sid)
            if v is None:
                return v
            self.reads += 1
            return v + (self.shake_deg / (360 / 4096)) * math.sin(self.t * 7.0)  # hand tremor on every servo

    io = Shaky(jm_true)
    io.shake_deg = 0.4  # +-0.4 deg = 0.8 deg peak to peak > 0.5: rejected three times
    m, p = _setup_map(tmp_path)
    jm = harness.JointMap(m, C)
    io.bind(jm)
    ui = HandUI(io, C["joint_names"])
    args = harness.build_parser().parse_args(["check", "--setup", "--map", str(p), "--only", "joints"])
    assert harness.check_setup(io, jm, C, m, args, ui) == 1
    assert sum("MOVED during the reading" in x for x in ui.lines) == 3
    # +-0.2 deg tremor (0.4 peak to peak) is accepted and averages out over the 2 s
    io = Shaky(jm_true)
    io.shake_deg = 0.2
    t0 = io.t
    io.bind(jm)
    mean, moved, _acc, ok = harness._still_average(io, harness._raw_reader(io, "st3215", [3, 2]), np.full(2, 360 / 4096))
    assert ok and 1.9 <= io.t - t0 <= 2.1 and 0.3 < moved.max() <= 0.5
    want = jm_true.rad_to_steps(REF)[[0, 3]]
    assert np.all(np.abs(mean - want) < 0.05 / (360 / 4096))  # within 0.05 deg


def test_setup_takes_the_reference_from_the_named_ref_pose(tmp_path):
    """A jig pose replaces ref_pose in policy_constants.json: the zeros follow with no code change."""
    c = copy.deepcopy(C)
    jig = REF + np.radians([5, -3, 10, 20, 7, 4, 0, 0, 0, -5, 3, -10, -20, -7])
    c["ref_pose"].update(name="jig_v1", q_rad=jig.tolist(), instructions="Put the robot in the jig.", picture="jig.png")
    jm_true = harness.JointMap(full_map(), C)
    io = SetupIO(jm_true)
    io.q = jig.copy()
    m, p = _setup_map(tmp_path)
    jm = harness.JointMap(m, c)
    io.bind(jm)

    class JigHand(HandUI):
        def say(self, msg=""):
            Silent.say(self, msg)
            for i, n in enumerate(self.names):
                if msg.startswith((f"\n== {n}:", f"\n== {n} (")):
                    self.io.q = jig.copy()
                    self.io.q[i] += math.radians(25)
            if "put it back" in msg:
                self.io.q = jig.copy()

    ui = JigHand(io, C["joint_names"])
    args = harness.build_parser().parse_args(["check", "--setup", "--map", str(p), "--only", "joints",
                                              "--joints", "left_knee", "right_ankle"])
    harness.check_setup(io, jm, c, m, args, ui)
    out = {j["name"]: j for j in json.loads(p.read_text())["joints"]}
    assert abs(out["left_knee"]["zero_steps"] - ZERO[3]) <= 0.5 and abs(out["right_ankle"]["zero_steps"] - ZERO[13]) <= 0.5
    assert any("REFERENCE POSE 'jig_v1' (jig.png)" in x and "Put the robot in the jig." in x for x in ui.lines)


# ----------------------------------------------------------------------------- feet-flat check


def test_leg_kinematics_matches_mujoco():
    mujoco = pytest.importorskip("mujoco")
    m = mujoco.MjModel.from_xml_path(os.path.join(ROOT, "src/mjlab_microduck/robot/microduck/scene_walk.xml"))
    d = mujoco.MjData(m)
    qadr = [int(m.jnt_qposadr[m.actuator_trnid[i, 0]]) for i in range(m.nu)]
    kin = harness.LegKinematics(C)
    assert sorted(kin.joint_idx) == [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]
    tb = m.body(C["feet_kinematics"]["trunk_body"]).id
    rng = np.random.default_rng(0)
    for _ in range(10):
        q = rng.uniform(-0.6, 0.6, 14)
        d.qpos[:] = 0
        d.qpos[3] = 1.0
        d.qpos[qadr] = q
        mujoco.mj_kinematics(m, d)
        for side in ("left", "right"):
            R, pos = kin.sole(side, q)
            s = m.site(f"{side}_foot").id
            assert np.allclose(R, d.site_xmat[s].reshape(3, 3), atol=1e-7)
            assert np.allclose(pos, d.site_xpos[s] - d.xpos[tb], atol=1e-7)
    for q in (REF, HOME):  # both poses have flat, level feet at the same height
        mt = kin.metrics(q, np.array([0, 0, 1.0]))
        assert np.abs(np.degrees(np.r_[mt["left"], mt["right"]])).max() < 1e-4 and abs(mt["dz"]) < 1e-6


def _flat_io(zero_err_deg=None):
    """FakeIO standing feet-flat at REF with the trunk upright, read through a map whose zeros
    carry the given errors (deg per joint)."""
    jm_true = harness.JointMap(full_map(), C)
    io = FakeIO(jm_true, q=REF.copy())
    m = full_map()
    if zero_err_deg is not None:
        for i, e in enumerate(zero_err_deg):
            # reading error e: zero shifted so that q_meas = q_true + e
            m["joints"][i]["zero_steps"] = ZERO[i] - SIGN[i] * math.radians(e) / jm_true.rad_per_step[i]
    return io, m


def test_feet_flat_check_ok_with_true_zeros_and_warns_on_a_2deg_knee_error():
    io, m = _flat_io()
    jm = harness.JointMap(m, C)
    io.bind(jm)
    ui = Silent()
    mt = harness.feet_flat_check(io, jm, C, ui, harness.ImuFrame([0, 0, 1], [-1, 0, 0]))
    assert mt["warn"] == [] and np.abs(mt["residual_left_deg"]).max() < 0.05 and abs(mt["dz"]) < 1e-4
    assert any("feet-flat check OK" in x for x in ui.lines)
    err = np.zeros(14)
    err[3] = 2.0  # left_knee reads 2 deg off
    io, m = _flat_io(err)
    jm = harness.JointMap(m, C)
    io.bind(jm)
    ui = Silent()
    mt = harness.feet_flat_check(io, jm, C, ui, harness.ImuFrame([0, 0, 1], [-1, 0, 0]))
    assert abs(abs(mt["residual_left_deg"][0]) - 2.0) < 0.05 and np.abs(mt["residual_right_deg"]).max() < 0.05
    assert "left pitch" in mt["warn"] and "left-right pitch" in mt["warn"] and "right pitch" not in mt["warn"]
    assert any("WARNING: over 1 deg" in x for x in ui.lines)
    err = np.zeros(14)
    err[10] = 1.5  # right_hip_roll
    io, m = _flat_io(err)
    jm = harness.JointMap(m, C)
    io.bind(jm)
    mt = harness.feet_flat_check(io, jm, C, Silent(), harness.ImuFrame([0, 0, 1], [-1, 0, 0]))
    assert abs(abs(mt["residual_right_deg"][1]) - 1.5) < 0.05 and "right roll" in mt["warn"]


def test_feet_flat_check_follows_a_tilted_trunk():
    """Trunk leaning forward 8 deg with the feet flat: the legs compensate, the IMU sees the lean, residual 0."""
    io, m = _flat_io()
    q = REF.copy()
    kin = harness.LegKinematics(C)
    # find the ankle change that makes each sole level for an 8 deg forward trunk lean
    th = math.radians(8)
    up = np.array([-math.sin(th), 0.0, math.cos(th)])  # world up seen from a trunk pitched forward
    for a in (4, 13):
        best = min(np.linspace(-0.3, 0.3, 6001), key=lambda x: abs(
            kin.metrics(np.where(np.arange(14) == a, q + x, q), up)["left" if a == 4 else "right"][0] - th))
        q[a] += best
    io.q = q
    io.g_body = -up
    jm = harness.JointMap(m, C)
    io.bind(jm)
    mt = harness.feet_flat_check(io, jm, C, Silent(), harness.ImuFrame([0, 0, 1], [-1, 0, 0]))
    assert math.degrees(mt["imu"][0]) == pytest.approx(8.0, abs=0.01)
    assert np.abs(mt["residual_left_deg"]).max() < 0.02 and np.abs(mt["residual_right_deg"]).max() < 0.02


# ----------------------------------------------------------------------------- against the sim


@needs_onnx
@pytest.mark.skip(reason="battery policy retired (no battery, 2026-12-18) and src HOME is now backward-knee; "
                         "the no-battery check is 'sim_verify.py equivalence --nobatt'")
def test_equivalence_with_infer_policy():
    pytest.importorskip("mujoco")
    import sim_verify

    r = sim_verify.equivalence(ONNX, steps=250, schedule=((0, 0.0), (80, 0.2), (180, 0.1), (220, 0.0)))
    assert r["max_obs_diff"] < 1e-5 and r["max_action_diff"] < 1e-5 and r["max_phase_diff"] < 1e-6
    assert r["phase_nonzero_ticks"] == 140
    assert r["fell_at_tick"] is None


@needs_onnx
@pytest.mark.xfail(strict=False, reason="lightdr_749 was trained on the pre-2026-12-19 servo model (no PWM slew, "
                   "10-30 ms delay); on the robot-fitted model it falls. Retrain, then point ONNX at the new policy")
def test_closed_loop_walks_and_ramped_stop_holds():
    pytest.importorskip("mujoco")
    import sim_verify

    rows = sim_verify.walk(ONNX, seeds=1, T=8.0)
    assert rows[0]["fell"] is None and 0.15 < rows[0]["speed"] < 0.26
    assert rows[0]["grav_err_rms_deg"] < 5.5  # 1.6 deg with the stand-in head, 4.1-4.9 with the designer head (Dec 16); walks either way
    res = sim_verify.stop(ONNX, seeds=2, speeds=(0.25,), walk_s=5.0, after_s=3.0)
    assert res["ramped stop from 0.25"].startswith("0/2")


# ----------------------------------------------------------------------------- hardware adapter (fake drivers)


class FakeBus:
    """Byte-level stand-in for the shared serial port: answers STS SYNC READ (0x82) like the servos
    (one status packet per ID, in ID order); drop = IDs that do not answer, corrupt = IDs whose reply
    has a bad checksum, echo = the adapter echoes our own packet, garbage = junk before the replies."""

    is_open = True

    def __init__(self, pos, drop=(), corrupt=(), echo=False, garbage=b"", answer_sync=True):
        self.pos, self.drop, self.corrupt, self.echo, self.garbage = pos, set(drop), set(corrupt), echo, garbage
        self.answer_sync = answer_sync
        self.timeout = 0.05
        self.rx = bytearray()
        self.sent = []

    def reset_input_buffer(self):
        self.rx.clear()

    def flush(self):
        pass

    def close(self):
        self.is_open = False

    def write(self, pkt):
        pkt = bytes(pkt)
        self.sent.append(pkt)
        if self.echo:
            self.rx += pkt
        if pkt[2] == 0xFE and pkt[4] == 0x82 and self.answer_sync:
            n, ids = pkt[6], list(pkt[7:-1])
            self.rx += self.garbage
            for sid in ids:
                if sid in self.drop or sid not in self.pos:
                    continue
                v = self.pos[sid]
                params = [v & 0xFF, v >> 8, 0x05, 0x80, 0x10, 0x00, 121, 37, 0, 0x20, 1, 0, 0, 0x2C, 0x01][:n]
                body = [sid, len(params) + 2, 0, *params]
                chk = (~sum(body)) & 0xFF
                self.rx += bytes([0xFF, 0xFF, *body, chk ^ (0x5A if sid in self.corrupt else 0)])

    def read(self, k):
        out = bytes(self.rx[:k])
        del self.rx[:k]
        return out


def test_sync_read_packet_layout():
    import robot_io_hw as hw

    pkt = hw.build_sync_read([1, 2, 3], 56, 2)
    body = [0xFE, 7, 0x82, 56, 2, 1, 2, 3]
    assert pkt == bytes([0xFF, 0xFF, *body, (~sum(body)) & 0xFF])
    assert hw.build_sync_read([5], 56, 8)[3:7] == bytes([5, 0x82, 56, 8])
    with pytest.raises(ValueError):
        hw.build_sync_read([], 56, 2)


def test_sync_read_parse_missing_reply_bad_checksum_echo_garbage():
    import robot_io_hw as hw

    ids = [1, 2, 3, 4, 5]
    pos = {1: 2048, 2: 100, 3: 4095, 4: 0x1FF, 5: 3000}
    bus = FakeBus(pos, drop={4}, corrupt={2}, echo=True, garbage=b"\x00\xff\x13\xff")
    r = hw.StsSyncReader(bus, timeout_s=0.001)
    got = r.positions(ids)
    assert got == {1: 2048, 3: 4095, 5: 3000}  # 2 corrupt, 4 silent: absent, the rest intact
    assert r.stats["missing"] == {2: 1, 4: 1} and r.stats["bad_checksum"] == 1
    assert bus.timeout == 0.05  # the port's own timeout is restored
    # truncated last reply: that ID is missing, the others survive
    bus = FakeBus(pos)
    bus.write(hw.build_sync_read(ids, 56, 2))
    raw = bytes(bus.rx[:-3])
    got, miss, _bad = hw.decode_sync_reply(raw, ids, 2)
    assert sorted(got) == [1, 2, 3, 4] and miss == [5]
    # a reply of the wrong length (asked 2 bytes) is not taken
    got, miss, _ = hw.decode_sync_reply(bytes([0xFF, 0xFF, 1, 3, 0, 7, (~(1 + 3 + 0 + 7)) & 0xFF]), [1], 2)
    assert got == {} and miss == [1]
    # 8 bytes: pos, signed speed/load, volt, temp
    st = hw.StsSyncReader(FakeBus(pos), 0.001).statuses([1, 5])
    assert st[1] == dict(pos=2048, speed=-5, load=16, volt=12.1, temp=37) and st[5]["pos"] == 3000


def _hw_io(monkeypatch, bus=None, m=None, delays=None, use_head=True):
    """robot_io_hw.HardwareRobotIO against stand-ins for pyserial, smbus2, st3215.py and scs0009.py.
    bus = the FakeBus behind the ST3215 port; every other port gets its own FakeBus.
    delays = {"st_sync": s, "scs_read": s, "st_write": s, "scs_write": s}: simulated wire time."""
    import threading
    import time as _time
    import types

    log = []
    dl = dict(delays or {})
    pos = {sid: 2048 for sid in [*range(1, 11), 15]}
    pos.update({21: 500, 22: 512, 23: 530, 24: 400})
    ports = []  # [(device, FakeBus)] in open order
    m = m or full_map()

    def Serial(port, *a, **k):
        s = bus if (bus is not None and port == m["ports"]["st"]) else FakeBus(pos)
        if dl.get("st_sync") and port == m["ports"]["st"]:
            w0 = s.write

            def w(pkt, w0=w0):
                if bytes(pkt)[4] == 0x82:
                    _time.sleep(dl["st_sync"])
                return w0(pkt)

            s.write = w
        ports.append((port, s))
        return s

    serial = types.ModuleType("serial")
    serial.Serial = Serial
    monkeypatch.setitem(sys.modules, "serial", serial)

    def driver(name, steps, rng):
        mod = types.ModuleType(name)
        mod.STEPS_PER_REV, mod.CENTER, mod.RANGE_DEG = steps, steps // 2, rng

        class Drv:
            def __init__(self, port, baud=1_000_000, timeout=0.05):
                self.ser = serial.Serial(port, baud, timeout=timeout)

            def ping(self, sid):  # ST3215 on the leg bus (1..10 + neck 15), SCS0009 head + jaw on the head bus (21..24)
                return sid in pos and (sid <= 15) == (name == "st3215")

            def position(self, sid):
                log.append((name, "position", sid, threading.current_thread().name))
                if name == "scs0009" and dl.get("scs_read"):
                    _time.sleep(dl["scs_read"])
                return pos.get(sid)

            def status(self, sid):  # full-status head reads: one read per servo, like position()
                log.append((name, "position", sid, threading.current_thread().name))
                if name == "scs0009" and dl.get("scs_read"):
                    _time.sleep(dl["scs_read"])
                return None if pos.get(sid) is None else dict(pos=pos[sid], speed=0, load=0, volt=12.0, temp=31)

            def read(self, sid, addr, n):
                return [16] if addr == 21 else None

            def write(self, sid, addr, data):
                log.append((name, "write", sid, addr, data))

            def torque(self, sid, on=True):
                log.append((name, "torque", sid, on))

            def sync_move(self, targets, speed=1000, acc=50):
                d = dl.get("st_write" if name == "st3215" else "scs_write")
                if d:
                    _time.sleep(d)
                log.append((name, "sync", dict(targets), speed, acc, threading.current_thread().name))

            def close(self):
                log.append("close")
                self.ser.close()

        setattr(mod, "ST3215" if name == "st3215" else "SCS0009", Drv)
        return mod

    monkeypatch.setitem(sys.modules, "st3215", driver("st3215", 4096, 360))
    monkeypatch.setitem(sys.modules, "scs0009", driver("scs0009", 1024, 300))

    class Bus:
        def __init__(self, n):
            pass

        def write_byte_data(self, a, r, v):
            log.append(("i2c", r, v))

        def read_i2c_block_data(self, a, r, n):
            ax, ay, az = 0, 0, 8192  # +1 g on chip z
            gx = 655  # 10 deg/s on chip x
            w = lambda v: [(v >> 8) & 0xFF, v & 0xFF]  # noqa: E731
            return w(ax) + w(ay) + w(az) + [0, 0] + w(gx) + w(0) + w(0)

    smbus2 = types.ModuleType("smbus2")
    smbus2.SMBus = Bus
    monkeypatch.setitem(sys.modules, "smbus2", smbus2)
    sys.modules.pop("robot_io_hw", None)
    import robot_io_hw

    m["servo_types"]["scs0009"].update(steps_per_rev=None, range_deg=None)  # filled from the driver
    io = robot_io_hw.HardwareRobotIO(m, use_head=use_head)
    m["servo_types"]["scs0009"].update(io.servo_types()["scs0009"])
    return io, m, log, pos, ports


def test_hardware_adapter_with_fake_drivers(monkeypatch, capsys):
    io, m, log, _pos, ports = _hw_io(monkeypatch)
    assert [p for p, _ in ports] == ["/dev/ttyS3", "/dev/ttyS5"], "two UARTs: ST3215 legs+neck, SCS0009 head"
    assert ports[0][1] is not ports[1][1] and io.st.ser is ports[0][1] and io.scs.ser is ports[1][1]
    assert ports[0][1].timeout == 0.015 and ports[1][1].timeout == 0.015
    ports = [b for _, b in ports]
    assert io.servo_types() == {"scs0009": {"steps_per_rev": 1024, "range_deg": 300.0}}
    jm = harness.JointMap(m, C)
    io.bind(jm)
    assert io.read_method == "sync" and "ONE SYNC READ packet for 11 ST3215" in capsys.readouterr().out
    log.clear()
    ports[0].sent.clear()
    s = io.read_steps(jm.active)
    assert s[0] == 2048 and s[6] == 500
    assert len(ports[0].sent) == 1 and ports[0].sent[0][4] == 0x82  # the 11 ST3215: one packet
    assert sorted(e[2] for e in log if e[:2] == ("st3215", "position")) == []
    assert sorted(e[2] for e in log if e[:2] == ("scs0009", "position")) == [21, 22, 23]  # head: one read each
    assert ports[1].sent == []  # nothing of the ST3215 traffic reaches the head UART
    io.write_steps(jm.rad_to_steps(HOME), jm.active)
    st = [e for e in log if e[:2] == ("st3215", "sync")][-1]
    sc = [e for e in log if e[:2] == ("scs0009", "sync")][-1]
    assert sorted(st[2]) == sorted(i for i in IDS if i <= 15) and st[3] == 0 and st[4] == 0
    assert sorted(sc[2]) == [21, 22, 23]
    assert all(isinstance(v, int) and 0 <= v < 4096 for v in st[2].values())
    io.write_steps(jm.rad_to_steps(HOME), jm.active, slow=True)
    st = [e for e in log if e[:2] == ("st3215", "sync")][-1]
    assert st[3] == 1000 and st[4] == 30
    io.torque(False, jm.active)
    assert sum(1 for e in log if e[1:2] == ("torque",)) == 14
    assert io.scan(range(0, 31)) == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 21, 22, 23, 24]
    assert io.scan_buses(range(0, 31)) == {"st3215": [*range(1, 11), 15], "scs0009": [21, 22, 23, 24]}
    a, w = io.read_imu()
    assert np.allclose(a, [0, 0, 1]) and np.allclose(np.degrees(w), [10, 0, 0], atol=0.01)
    assert io.read_register(0, 21, 1) == [16]
    assert io.read_raw_many("st3215", [3, 9, 30]) == {3: 2048.0, 9: 2048.0, 30: None}
    st8 = io.read_status_many([0, 3])
    assert st8[0]["pos"] == 2048 and st8[0]["temp"] == 37
    t = io.bus_timing(jm.active, n=5)
    assert len(t) == 5 and all(mx >= mean >= 0 for mean, mx in t.values())
    assert any("in parallel" in k for k in t) and any("one after the other" in k for k in t)
    assert any("SYNC READ" in k for k in t) and any("single reads" in k and "ST3215" in k for k in t)
    io.close()
    assert log.count("close") == 2  # both UARTs


def test_hardware_missing_sync_reply_keeps_last_value_and_counts(monkeypatch):
    pos = {sid: 2048 for sid in [*range(1, 11), 15]}
    pos.update({21: 500, 22: 512, 23: 530})
    bus = FakeBus(pos)
    io, m, _log, _, _ = _hw_io(monkeypatch, bus=bus)
    jm = harness.JointMap(m, C)
    h = make_h(io, m=m)
    assert io.read_method == "sync"
    h.startup(ping=False)
    q0 = h.q.copy()
    pos[2] = 2048 + 200  # left_knee (ID 2) moves ...
    bus.drop = {2}  # ... but its reply is lost
    q, _ = h.read_joints()
    assert q[3] == q0[3] and h.fail[3] == 1 and h.fail.sum() == 1
    assert io.sync.stats["missing"] == {2: 1}
    bus.drop = set()
    q, _ = h.read_joints()
    assert h.fail[3] == 0 and q[3] == pytest.approx(jm.steps_to_rad(np.full(14, 2248.0))[3])


def test_hardware_falls_back_to_single_reads(monkeypatch, capsys):
    pos = {sid: 2048 for sid in [*range(1, 11), 15]}
    pos.update({21: 500, 22: 512, 23: 530})
    io, m, log, _, _ = _hw_io(monkeypatch, bus=FakeBus(pos, answer_sync=False))
    jm = harness.JointMap(m, C)
    io.bind(jm)
    assert io.read_method == "single"
    assert "single reads of 11 ST3215 (sync read failed" in capsys.readouterr().out
    log.clear()
    s = io.read_steps(jm.active)
    assert np.all(s[jm.active] == np.array([2048] * 6 + [500, 512, 530] + [2048] * 5)[jm.active])
    assert sorted(e[2] for e in log if e[:2] == ("st3215", "position")) == [*range(1, 11), 15]


def test_head_read_every_other_tick_extrapolates(monkeypatch):
    m = full_map()
    m["bus"]["head_read_every"] = 2
    io, m, log, pos, _ = _hw_io(monkeypatch, m=m)
    jm = harness.JointMap(m, C)
    io.bind(jm)
    seen, reads = [], []
    for k in range(6):
        pos[21] = 500 + 10 * k  # head_pitch moving 10 steps per tick
        log.clear()
        seen.append(io.read_steps(jm.active)[6])
        reads.append(sum(1 for e in log if e[:2] == ("scs0009", "position")))
    assert reads == [3, 3, 0, 3, 0, 3]  # after the first reading: 3 head reads on every other tick
    assert np.allclose(seen, [500, 510, 520, 530, 540, 550])  # skipped ticks extrapolated (exact for steady motion)


def test_check_mode_prints_bus_read_time(tmp_path, capsys):
    p = tmp_path / "map.json"
    p.write_text(json.dumps(full_map()))

    class TimedIO(FakeIO):
        def bus_timing(self, mask, n=100):
            self.timing_n = n
            return {"ST3215 x11: SYNC READ (1 packet)": (1.2, 1.9), "ST3215 x11: single reads": (8.8, 12.0)}

    io = TimedIO(harness.JointMap(full_map(), C))
    assert harness.main(["check", "--yes", "--max-ticks", "1", "--map", str(p)], io=io) == 0
    out = capsys.readouterr().out
    assert io.timing_n == 100
    assert "policy step is 20 ms" in out and "SYNC READ (1 packet)" in out and "mean  1.20 ms   max  1.90 ms" in out
    assert "deg vs REF" in out


# ----------------------------------------------------------------------------- two UARTs: ports, preflight


def test_port_config_parsing():
    assert RMAP["ports"]["st"] == "/dev/ttyS3" and RMAP["ports"]["scs"] == "/dev/ttyS5"
    assert "port" not in RMAP["bus"]  # no shared port any more
    assert {j["bus"] for j in RMAP["joints"] if j["servo"] == "st3215"} == {"st"}
    assert {j["bus"] for j in RMAP["joints"] if j["servo"] == "scs0009"} == {"scs"}
    assert harness.bus_ports(RMAP) == {"st3215": "/dev/ttyS3", "scs0009": "/dev/ttyS5"}
    # CLI overrides (this run only)
    args = harness.build_parser().parse_args(["check", "--st-port", "/dev/ttyS4", "--scs-port", "/dev/ttyUSB0",
                                              "--i2c-bus", "3"])
    m = harness.apply_overrides(copy.deepcopy(RMAP), args)
    assert harness.bus_ports(m) == {"st3215": "/dev/ttyS4", "scs0009": "/dev/ttyUSB0"} and m["imu"]["i2c_bus"] == 3
    m = harness.apply_overrides(copy.deepcopy(RMAP), harness.build_parser().parse_args(["check"]))
    assert m["ports"] == RMAP["ports"] and m["imu"]["i2c_bus"] == RMAP["imu"]["i2c_bus"]

    def bad(edit, text, use_head=True):
        m = copy.deepcopy(RMAP)
        edit(m)
        with pytest.raises(harness.MapError, match=text):
            harness.bus_ports(m, use_head)

    bad(lambda m: m.pop("ports"), "no \"ports\" section")
    bad(lambda m: m["joints"][0].update(bus="uart9"), "left_hip_yaw: bus 'uart9'")
    bad(lambda m: m["joints"][0].pop("bus"), "left_hip_yaw: bus None")
    bad(lambda m: m["joints"][1].update(bus="scs"), "all st3215 joints must be on one bus")
    bad(lambda m: [j.update(bus="st") for j in m["joints"]], "both on bus 'st'")
    bad(lambda m: m["ports"].update(scs=None), "SCS0009 head\\) is not set")
    bad(lambda m: m["ports"].update(scs="/dev/ttyS3"), "both on /dev/ttyS3")
    bad(lambda m: m["ports"].update(st=""), "ST3215 legs\\+neck\\) is not set")
    m = copy.deepcopy(RMAP)
    m["ports"]["scs"] = None
    assert harness.bus_ports(m, use_head=False)["st3215"] == "/dev/ttyS3"  # --no-head: no head port needed


class FakeSys(harness.SysView):
    """A Radxa as the preflight sees it: /dev nodes, /proc/cmdline, I2C buses with WHO_AM_I."""

    def __init__(self, devs=("/dev/ttyS3", "/dev/ttyS5"), cmdline="root=/dev/mmcblk0p3 console=ttyS2,1500000n8 rw",
                 i2c=None, links=None, no_access=()):
        self.devs, self.cmd, self.links, self.no_access = set(devs), cmdline, dict(links or {}), set(no_access)
        self.i2c = {4: 0x68} if i2c is None else i2c  # bus -> WHO_AM_I (None = nothing at 0x68)
        self.opened = []

    def exists(self, path):
        return path in self.devs or path in self.links

    def access(self, path):
        return path not in self.no_access

    def realpath(self, path):
        return self.links.get(path, path)

    def cmdline(self):
        return self.cmd

    def i2c_buses(self):
        return sorted(self.i2c)

    def who_am_i(self, bus, addr):
        self.opened.append(("i2c", bus, addr))
        v = self.i2c.get(bus)
        return (v, None) if v is not None else (None, "no answer ([Errno 121] Remote I/O error)")


def _pre(m=None, use_head=True, **kw):
    lines = []
    probs = harness.preflight(copy.deepcopy(m or RMAP), use_head=use_head, sysview=FakeSys(**kw), say=lines.append)
    return probs, "\n".join(lines)


def test_preflight_ok_reports_ports_console_and_imu_bus():
    probs, out = _pre(i2c={0: None, 4: 0x68})
    assert probs == []
    assert "ST3215 legs+neck   /dev/ttyS3" in out and "SCS0009 head       /dev/ttyS5" in out
    assert "console (never opened): ttyS2" in out
    assert "/dev/i2c-4: MPU6050 (WHO_AM_I 0x68)" in out and "on /dev/i2c-4 (imu.i2c_bus) OK" in out


def test_preflight_missing_head_uart_says_enable_overlay():
    probs, out = _pre(devs=("/dev/ttyS3",))
    assert len(probs) == 1 and "/dev/ttyS5 does not exist" in probs[0]
    assert "uart5-m1" in probs[0] and "rsetup" in probs[0] and "reboot" in probs[0]
    probs, _ = _pre(devs=("/dev/ttyS5",))
    assert len(probs) == 1 and "uart3-m0" in probs[0]
    probs, out = _pre(devs=("/dev/ttyS3",), use_head=False)  # --no-head: the head UART is not needed
    assert probs == [] and "not used (--no-head)" in out


def test_preflight_refuses_the_console():
    m = copy.deepcopy(RMAP)
    m["ports"]["scs"] = "/dev/ttyS2"  # UART2 pins 8/10: always refused, even if cmdline does not name it
    probs, _ = _pre(m, devs=("/dev/ttyS2", "/dev/ttyS3"), cmdline="root=/dev/mmcblk0p3 rw")
    assert len(probs) == 1 and "console" in probs[0] and "refusing" in probs[0]
    # whatever /proc/cmdline names as console= is refused too, also through a symlink
    m = copy.deepcopy(RMAP)
    m["ports"]["st"] = "/dev/serial-legs"
    probs, out = _pre(m, cmdline="console=ttyFIQ0 console=ttyS3,115200 rw", links={"/dev/serial-legs": "/dev/ttyS3"})
    assert len(probs) == 1 and "ST3215 legs+neck: /dev/serial-legs is the kernel/debug console (ttyS3" in probs[0]
    assert "ttyFIQ0" in out
    assert harness.console_ttys("console=ttyS2,1500000n8 console=tty1 earlycon=uart8250,mmio32,0xfe660000") == {"ttyS2", "tty1"}


def test_preflight_same_device_and_permissions():
    m = copy.deepcopy(RMAP)
    m["ports"]["scs"] = "/dev/head"
    probs, _ = _pre(m, links={"/dev/head": "/dev/ttyS3"})
    assert len(probs) == 1 and "same device" in probs[0]
    probs, _ = _pre(no_access={"/dev/ttyS5"})
    assert len(probs) == 1 and "dialout" in probs[0]


def test_preflight_scans_i2c_for_the_mpu6050():
    probs, out = _pre(i2c={1: None, 3: 0x68, 4: None})  # map says bus 4, the IMU is on bus 3
    assert len(probs) == 1 and "answers on /dev/i2c-3" in probs[0] and "--i2c-bus 3" in probs[0]
    probs, out = _pre(i2c={4: 0x70})  # something else at 0x68 (an MPU6500 says 0x70)
    assert len(probs) == 1 and "no MPU6050" in probs[0] and "i2c4-m0" in probs[0]
    assert "WHO_AM_I 0x70 (not an MPU6050)" in out
    probs, _ = _pre(i2c={})
    assert len(probs) == 1 and "no /dev/i2c-*" in probs[0] and "i2c4-m0" in probs[0]
    m = copy.deepcopy(RMAP)
    m["imu"]["i2c_bus"] = 3
    assert _pre(m, i2c={3: 0x68})[0] == []
    sv = FakeSys(i2c={1: None, 4: 0x68})
    harness.preflight(copy.deepcopy(RMAP), sysview=sv, say=lambda s: None)
    assert sv.opened == [("i2c", 1, 0x68), ("i2c", 4, 0x68)]  # every bus probed, WHO_AM_I read only


def test_check_runs_preflight_before_opening_anything(tmp_path, monkeypatch, capsys):
    import types

    p = tmp_path / "map.json"
    p.write_text(json.dumps(full_map()))
    hw = types.ModuleType("robot_io_hw")

    class Never:
        def __init__(self, *a, **k):
            raise AssertionError("a port was opened before the preflight passed")

    hw.HardwareRobotIO = Never
    monkeypatch.setitem(sys.modules, "robot_io_hw", hw)
    monkeypatch.setattr(harness, "SysView", lambda: FakeSys(devs=("/dev/ttyS3",)))
    with pytest.raises(harness.MapError, match="preflight failed") as e:
        harness.main(["check", "--yes", "--map", str(p)])
    assert "uart5-m1" in str(e.value)
    out = capsys.readouterr().out
    assert "3.3 V logic" in out and "grounds must be common" in out  # the wiring reminder
    # --scs-port fixes it for this run; the adapter then gets the overridden map
    seen = {}

    class Stop(Exception):
        pass

    class Record:
        def __init__(self, rmap, use_head=True):
            seen.update(ports=dict(rmap["ports"]), i2c=rmap["imu"]["i2c_bus"], use_head=use_head)
            raise Stop

    hw.HardwareRobotIO = Record
    monkeypatch.setattr(harness, "SysView", lambda: FakeSys(devs=("/dev/ttyS3", "/dev/ttyS1"), i2c={2: 0x68}))
    with pytest.raises(Stop):
        harness.main(["check", "--yes", "--map", str(p), "--scs-port", "/dev/ttyS1", "--i2c-bus", "2"])
    assert seen == {"ports": {**RMAP["ports"], "scs": "/dev/ttyS1"}, "i2c": 2, "use_head": True}
    assert json.loads(p.read_text())["ports"]["scs"] == "/dev/ttyS5"  # overrides are never written


def test_missing_scs_port_is_an_error_not_a_fallback(monkeypatch):
    m = full_map()
    m["ports"]["scs"] = None
    with pytest.raises(harness.MapError, match="SCS0009 head\\) is not set"):
        _hw_io(monkeypatch, m=m)
    io, m, log, _, ports = _hw_io(monkeypatch, m=m, use_head=False)  # --no-head: legs only, on purpose
    assert [p for p, _ in ports] == ["/dev/ttyS3"] and io.scs is None and not io.has_head_driver
    io.close()


def test_two_bus_policy_steps_drive_each_bus_once_per_tick(monkeypatch):
    io, m, log, _pos, ports = _hw_io(monkeypatch)
    h = make_h(io, m=m)
    assert io.parallel
    st_bus = ports[0][1]
    h.startup(ping=False)
    for _ in range(5):
        log.clear()
        st_bus.sent.clear()
        h.policy_step(np.array([0.1, 0.0, 0.0]))
        st_sync_reads = [p for p in st_bus.sent if p[4] == 0x82]
        assert len(st_sync_reads) == 1  # ST3215 bus: one sync read ...
        assert len([e for e in log if e[:2] == ("st3215", "sync")]) == 1  # ... one sync write
        head_reads = [e for e in log if e[:2] == ("scs0009", "position")]
        assert sorted(e[2] for e in head_reads) == [21, 22, 23]  # SCS0009 bus: each head servo read once ...
        head_writes = [e for e in log if e[:2] == ("scs0009", "sync")]
        assert len(head_writes) == 1 and sorted(head_writes[0][2]) == [21, 22, 23]  # ... one sync write
        assert all(e[-1].startswith("scs-bus") for e in head_reads + head_writes)  # on the head UART's worker
        assert [e[-1] for e in log if e[:2] == ("st3215", "sync")] == ["MainThread"]
    io.close()


def test_two_buses_overlap_in_time(monkeypatch):
    import time as _time

    delays = dict(st_sync=0.008, scs_read=0.003, st_write=0.002, scs_write=0.002)
    io, m, log, _pos, _ = _hw_io(monkeypatch, delays=delays)
    jm = harness.JointMap(m, C)
    io.bind(jm)

    def tick_ms(parallel):
        io.parallel = parallel
        best = 1e9
        for _ in range(5):
            t0 = _time.perf_counter()
            s = io.read_steps(jm.active)
            io.write_steps(s, jm.active)
            best = min(best, 1000 * (_time.perf_counter() - t0))
        return best

    seq, par = tick_ms(False), tick_ms(True)
    # sequential: 8 + 3*3 + 2 + 2 = 21 ms; parallel: max(8, 9) + max(2, 2) = 11 ms
    assert seq > 19 and par < 0.75 * seq, (seq, par)
    io.close()


def test_policy_log_records_read_to_write_timing(tmp_path):
    """Every policy tick logs joint read / IMU / infer / write times and read->write (the harness's delay)."""
    import csv
    io = FakeIO(harness.JointMap(full_map(), C))
    h = make_h(io)
    h.log_path = str(tmp_path / "p.csv")
    h.startup(ping=False)
    h.open_log(h.policy_header())
    _, stats = h.run_policy(max_ticks=4)
    h.close_log()
    rows = list(csv.reader(open(h.log_path)))
    assert rows[0][-5:] == harness.TIMING_COLS
    assert len(rows) == 5 and all(len(r) == len(rows[0]) for r in rows)
    for r in rows[1:]:
        parts, total = [float(x) for x in r[-5:-1]], float(r[-1])
        assert min(parts) >= 0 and total >= max(parts) and abs(total - sum(parts)) < 1e-3
    assert stats["read_to_write_ms_median"] is not None


def test_head_async_keeps_head_reads_out_of_the_read_to_write_path(monkeypatch):
    """head_async: the head is read right after each write, so the next tick's read waits only for the legs."""
    import time as _time

    m = full_map()
    m["bus"]["head_async"] = True
    delays = dict(st_sync=0.002, scs_read=0.004, st_write=0.001, scs_write=0.001)  # head reads: 3 x 4 ms
    io, m, log, pos, _ = _hw_io(monkeypatch, m=m, delays=delays)
    jm = harness.JointMap(m, C)
    io.bind(jm)
    assert io.head_async
    s = io.read_steps(jm.active)  # first tick: no head reading yet -> read in parallel as before
    assert s[6] == 500
    pos[21] = 600
    io.write_steps(s, jm.active)  # starts the head read for the next tick
    _time.sleep(0.03)  # the tick's idle time: the head read finishes here
    t0 = _time.perf_counter()
    s = io.read_steps(jm.active)
    ms = 1000 * (_time.perf_counter() - t0)
    assert s[6] == 600 and ms < 8, ms  # fresh head value, and only the ~2 ms leg read on the path
    assert not np.isnan(s).any()
    io.close()


def test_hold_mode_logs_without_a_policy(tmp_path):
    """hold: glide to HOME, servos only, log IMU + positions + loads, then release; no policy is loaded."""
    p = tmp_path / "map.json"
    p.write_text(json.dumps(full_map()))
    io = FakeIO(harness.JointMap(full_map(), C))
    assert harness.main(["hold", "--yes", "--map", str(p), "--seconds", "1", "--log-dir", str(tmp_path),
                         "--onnx", "/nonexistent.onnx"], io=io) == 0
    logs = [p for p in tmp_path.glob("hold_*.csv") if not p.stem.endswith(("_full", "_events"))]
    assert len(logs) == 1
    rows = list(csv.DictReader(open(logs[0])))
    assert 40 <= len(rows) <= 60 and "load_left_knee" in rows[0] and "pitch_deg" in rows[0]
    assert abs(float(rows[-1]["q_left_knee"]) - math.degrees(HOME[3])) < 0.2
    assert "torque_False" not in io.calls[-3:]   # --yes keeps holding at the end (torque off only on a typed r)


def test_sts_load_sign_is_bit_10():
    import robot_io_hw
    lo = lambda v: [0, 8, 0, 0, v & 0xFF, v >> 8, 120, 30]
    assert robot_io_hw.sts_status(lo(44))["load"] == 44
    assert robot_io_hw.sts_status(lo(1024 + 44))["load"] == -44


class TippingIO(FakeIO):
    """Tips (fast pitch rate) once the left ankle is past +3.5 deg (back) or -6.5 deg (forward) from HOME;
    the body pitch follows the ankle lean 1:1 (lean back = pitch negative)."""

    def read_imu(self):
        lean = math.degrees(self.q[4] - HOME[4])
        p = math.radians(-lean)
        self.g_body = np.array([math.sin(p), 0.0, -math.cos(p)])
        self.w_body = np.array([0.0, 2.0 if (lean > 3.5 or lean < -6.5) else 0.0, 0.0])
        return super().read_imu()


class LoadIO(FakeIO):
    """Ankle load = 20 %/deg x (lean - 1.0 deg), right mirrored: the CoM sits over the ankles at +1 deg."""

    def read_status(self, j):
        st = super().read_status(j)
        lean = math.degrees(self.q[4] - HOME[4])
        if j in (4, 13):
            st["load"] = int(round(10 * 20 * (lean - 1.0) * (1 if j == 4 else -1)))
        return st

    def status_snapshot(self):  # what the hardware hands the full log after each sync read
        return {j: self.read_status(j) for j in range(14)}


def test_every_powered_run_writes_a_full_log_and_index(tmp_path):
    p = tmp_path / "map.json"
    p.write_text(json.dumps(full_map()))
    for k in range(2):  # same second twice: nothing is overwritten
        io = LoadIO(harness.JointMap(full_map(), C))
        assert harness.main(["hold", "--yes", "--map", str(p), "--log-dir", str(tmp_path), "--onnx", "/nonexistent.onnx",
                             "--seconds", "2", "--purpose", f"test run {k}"], io=io) == 0
    fulls = sorted(tmp_path.glob("hold_*_full.csv"))
    assert len(fulls) == 2 and len(list(tmp_path.glob("hold_*_meta.json"))) == 2
    rows = list(csv.DictReader(open(fulls[0])))
    assert len(rows) > 100
    names = harness.JointMap(full_map(), C).names
    for n in names:
        for col in ("cmd_", "q_", "load_", "current_", "volt_", "temp_", "status_", "speed_"):
            assert col + n in rows[0]
    held = [r for r in rows if r["cmd_left_knee"] != ""][-50:]
    assert held and all(r["acc_z"] and r["gyr_y"] and r["g_body_z"] for r in held)
    assert any(float(r["load_left_ankle"]) != 0 for r in held if r["load_left_ankle"])
    assert any(r["t_write"] for r in held) and all(float(r["read_ms"]) >= 0 for r in rows)
    meta = json.load(open(str(fulls[0]).replace("_full.csv", "_meta.json")))
    assert meta["outcome"] == "ended rc=0" and meta["map_md5"] and meta["constants_md5"]
    assert meta["loop"]["ticks"] == len(rows) and "registers_start" in meta and "registers_end" in meta
    ev = list(csv.DictReader(open(str(fulls[0]).replace("_full.csv", "_events.csv"))))
    assert {"ask", "answer", "say", "end"} <= {e["kind"] for e in ev}
    idx = (tmp_path / "index.tsv").read_text().splitlines()
    assert idx[0].startswith("stamp\tmode") and len(idx) == 3 and "test run 1" in idx[2] and "ended rc=0" in idx[1]


def test_full_status_block_decode():
    import robot_io_hw as hw

    p = [0x00, 0x08, 0x05, 0x80, 0x10, 0x04, 121, 37, 0, 0x20, 1, 0, 0, 0x2C, 0x81]
    d = hw.sts_status_full(p)
    assert d == dict(pos=2048, speed=-5, load=-16, volt=12.1, temp=37, status=0x20, moving=1, current=-300)


class RegIO(FakeIO):
    """P registers that keep what is written (and log it)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.P = {j: 16 for j in range(14)}
        self.p_writes = []

    def read_register(self, j, addr, n):
        return [self.P[j]] if addr == 21 and self.jm_true.servo[j] == "st3215" else super().read_register(j, addr, n)

    def write_register(self, j, addr, data):
        if addr == 21:
            self.P[j] = int(data[0])
            self.p_writes.append((j, int(data[0]), "torque_True" in self.calls))
        return True


def test_char_refuses_when_the_gain_cannot_be_set(tmp_path):
    p = tmp_path / "map.json"
    p.write_text(json.dumps(full_map()))
    io = FakeIO(harness.JointMap(full_map(), C))  # P reads 16 whatever is written
    with pytest.raises(harness.MapError, match="P gain must be 32"):
        harness.main(["char", "--yes", "--map", str(p), "--log-dir", str(tmp_path), "--onnx", "/nonexistent.onnx"], io=io)
    assert "torque_True" not in io.calls


# ----------------------------------------------------------------------------- one-robot 51/53 layouts
def _onerobot(layout):
    return json.load(open(os.path.join(DEPLOY, f"policy_constants_onerobot{layout}_friend.json")))


@pytest.mark.parametrize("layout", [53])
def test_onerobot_obs_layout(layout):
    c = _onerobot(layout)
    assert c["obs_dim"] == layout and sum(n for _, n in c["obs_layout"]) == layout
    names = [n for n, _ in c["obs_layout"]]
    assert "head_pose_command" not in names and "body_pose_command" not in names
    assert ("gait_phase_sin_cos" in names) == (layout == 53)
    ob = harness.ObsBuilder(c)
    home = np.array(c["home_rad"])
    o = ob.build(np.array([1, 2, 3.]), np.array([4, 5, 6.]), home + 0.1, np.full(14, 7.), np.full(14, 8.), [0.2, 0, 0], 0)
    assert o.shape == (layout,)
    assert np.allclose(o[0:3], [1, 2, 3]) and np.allclose(o[3:6], [4, 5, 6])
    assert np.allclose(o[6:20], 0.1) and np.allclose(o[20:34], 7) and np.allclose(o[34:48], 8)
    assert np.allclose(o[48:51], [0.2, 0, 0])
    if layout == 53:
        assert np.allclose(o[51:53], [0, 1])  # tick 0: sin 0, cos 0
        assert np.allclose(ob.build(np.zeros(3), np.zeros(3), home, np.zeros(14), np.zeros(14), [0, 0, 0], 5)[51:53], 0)


@pytest.mark.parametrize("layout", [53])
def test_onerobot_constants_stand_in_the_friend_pose(layout):
    c = _onerobot(layout)
    f = json.load(open(os.path.join(DEPLOY, "pose_friend_steps.json")))
    assert f["map_md5"] == "eb560ae0537d4447e64f918568ac7bec"
    assert c["joint_names"] == f["joint_names"] and np.allclose(c["home_rad"], f["q_rad"])
    assert c["onnx"] is None and "No ONNX is paired" in c["_doc"]  # never run without its policy
    lo, hi = np.array(c["joint_range_rad"]).T
    assert np.all(lo < np.array(c["home_rad"])) and np.all(np.array(c["home_rad"]) < hi)


def test_obs_builder_refuses_an_unknown_or_reordered_layout():
    c = dict(_onerobot(53))
    c["obs_layout"] = [c["obs_layout"][1], c["obs_layout"][0]] + c["obs_layout"][2:]
    with pytest.raises(harness.MapError):
        harness.ObsBuilder(c)
    c["obs_layout"] = _onerobot(53)["obs_layout"][:-1] + [["gait_phase", 2]]
    with pytest.raises(harness.MapError):
        harness.ObsBuilder(c)


# ----------------------------------------------------------------------------- no steps (2026-12-21)

def test_scripted_step_is_refused_before_anything_is_written():
    """User rule: no instant setpoint jumps on the robot. A scripted write > max_step_deg is refused."""
    io = FakeIO(harness.JointMap(full_map(), C))
    h = make_h(io)
    h.startup(ping=False)
    h.send(h.q.copy())                      # hold where it is: never a jump
    n_writes = io.writes
    q = h.last_cmd.copy()
    q[3] += np.radians(5.0)
    with pytest.raises(harness.StepRefused):
        h.send(q)
    assert isinstance(harness.StepRefused("x"), harness.Fault)   # handled like any Fault (stop sequence)
    assert io.writes == n_writes
    q[3] = h.last_cmd[3] + np.radians(3.5)  # a ramp increment is fine
    h.send(q)


def test_ramp_to_passes_the_step_guard_from_far_away():
    io = FakeIO(harness.JointMap(full_map(), C))
    h = make_h(io)
    h.startup(ping=False)
    goal = h.q + np.radians(30.0) * (np.arange(14) % 2)
    h.ramp_to(np.clip(goal, h.lo, h.hi), seconds=1.0)


def test_policy_jerk_is_flagged_not_refused(tmp_path):
    import csv
    io = FakeIO(harness.JointMap(full_map(), C))
    h = make_h(io)
    h.verbose = False
    h.startup(ping=False)
    h.jerk_deg = 5.0
    big = [np.zeros(14, np.float32), np.full(14, 0.5, np.float32), np.full(14, 0.5, np.float32)]
    h.policy = lambda obs: big[min(h.tick, 2)]
    h.log_path = str(tmp_path / "p.csv")
    h.open_log(h.policy_header())
    _, stats = h.run_policy(max_ticks=3)
    h.close_log()
    assert stats["jerk_ticks"] == 1 and stats["jerk_worst_deg"] > 5.0
    rows = list(csv.reader(open(h.log_path)))
    col = rows[0].index("max_tgt_jump_deg")
    assert abs(float(rows[2][col]) - stats["jerk_worst_deg"]) < 1e-3 and float(rows[3][col]) < 1e-6


def test_char_has_no_step_parts():
    import inspect
    import charrun
    src = inspect.getsource(charrun)
    assert "def step_test" not in src and "def fullspeed" not in src
    assert "self.step_test(" not in src and "self.fullspeed(" not in src


def test_pose_G_constants_stand_in_pose_G():
    G = json.load(open(os.path.join(DEPLOY, "pose_G.json")))
    F = json.load(open(os.path.join(DEPLOY, "pose_friend_steps.json")))
    for layout in (53,):
        c = json.load(open(os.path.join(DEPLOY, f"policy_constants_onerobot{layout}_G.json")))
        assert c["obs_dim"] == layout and c["joint_names"] == G["joint_names"] and c["onnx"] is None
        assert np.allclose(c["home_rad"], G["q_rad"], atol=1e-6)
        lo, hi = np.asarray(c["joint_range_rad"]).T
        assert np.all(np.asarray(G["q_rad"]) > lo + np.radians(10)) and np.all(np.asarray(G["q_rad"]) < hi - np.radians(10))
    d = {n: math.degrees(g - f) for n, g, f in zip(G["joint_names"], G["q_rad"], F["q_rad"])}
    for n, v in d.items():
        want = {"hip_pitch": 15.67, "knee": 30.0, "ankle": 14.32}.get(n.split("_", 1)[1], 0.0) * (1 if n.startswith("left") else -1)
        assert abs(v - want) < 0.02, (n, v, want)


def test_char_runs_with_constants_that_have_no_onnx(tmp_path, capsys):
    """2026-12-21 robot crash: the one-robot constants carry onnx null; servo-only modes must still start."""
    p = tmp_path / "map.json"
    p.write_text(json.dumps(full_map()))
    cp = tmp_path / "c.json"
    c = dict(C); c["onnx"] = None
    cp.write_text(json.dumps(c))
    io = RegIO(harness.JointMap(full_map(), C))
    assert harness.main(["char", "--yes", "--map", str(p), "--log-dir", str(tmp_path), "--constants", str(cp),
                         "--char-parts", "still_table"], io=io) == 0
    with pytest.raises(SystemExit, match="no ONNX paired"):
        harness.main(["stand", "--yes", "--map", str(p), "--log-dir", str(tmp_path), "--constants", str(cp)], io=io)


def test_ramp_to_brings_a_joint_in_from_outside_the_range_without_a_snap():
    """2026-12-21: the left ankle hung at 66 deg (range ends at 55.2); clamping the first target snapped it
    10.8 deg and the step guard refused. ramp_to must glide it in from where it is."""
    io = FakeIO(harness.JointMap(full_map(), C))
    h = make_h(io)
    h.startup(ping=False)
    j = h.jm.names.index("left_ankle")
    start = h.q.copy()
    start[j] = h.hi[j] + np.radians(10.8)
    io.q_true = getattr(io, "q_true", None)
    h.read_joints = lambda: (start.copy(), np.zeros(14))
    h.q = start.copy()
    h.ramp_to(h.home, seconds=2.0)
    assert abs(h.last_cmd[j] - h.home[j]) < 1e-9
    h.q = start.copy(); h.last_cmd = None
    h.stop_sequence("test", choice="r")   # holding a pose past the range is not a jump either


# ----------------------------------------------------------------------------- sit before power-off, bus guard


class FadeIO(FakeIO):
    """FakeIO with the ST3215 torque_limit register (48, 2 bytes)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.lim = {}
        self.reg_writes = []

    def read_register(self, j, addr, n):
        if addr == harness.ST_TORQUE_LIMIT_ADDR and n == 2 and self.jm_true.servo[j] == "st3215":
            v = self.lim.get(j, 1000)
            return [v & 0xFF, v >> 8]
        return super().read_register(j, addr, n)

    def write_register(self, j, addr, data):
        if addr == harness.ST_TORQUE_LIMIT_ADDR:
            self.lim[j] = data[0] | (data[1] << 8)
            self.reg_writes.append((len(self.calls), j, self.lim[j]))
            self.calls.append(f"lim_{self.lim[j]}")
            return True
        return False


def _cmd_trace(io, h, fn):
    qs = []
    orig = io.write_steps

    def rec(steps, mask, slow=False):
        orig(steps, mask, slow)
        qs.append(io.q.copy())
    io.write_steps = rec
    fn()
    io.write_steps = orig
    return np.array(qs)


C53F = json.load(open(os.path.join(DEPLOY, "policy_constants_onerobot53_friend.json")))


def make_h53(io):
    m = full_map()
    jm = harness.JointMap(m, C53F)
    io.bind(jm)
    return harness.Harness(io, jm, C53F, m, policy=ZeroPolicy(), ui=Silent(), stop_file=None, verbose=False)


@pytest.mark.parametrize("release", [True, False])
def test_stop_sits_down_smoothly_then_fades_or_keeps_holding(release):
    jm = harness.JointMap(full_map(), C53F)
    io = FadeIO(jm)
    h = make_h53(io)
    h.startup(ping=False)
    h.ui.ask = lambda msg, default="": ("f" if release else "k") if "SITTING" in msg else default
    qs = _cmd_trace(io, h, lambda: h.stop_sequence("end of run"))
    names = list(jm.names)
    goal = harness.sit_pose(names, h.home)
    assert np.allclose(qs[-1][h.mask], goal[h.mask], atol=math.radians(0.2))
    assert float(np.max(np.abs(np.diff(qs, axis=0)))) <= math.radians(harness.MAX_SCRIPT_STEP_DEG) + 1e-9
    # the sit pose: left knee 119.7, right mirrored about the friend's pose, inside the trained range
    assert abs(math.degrees(goal[names.index("left_knee")]) - 119.7) < 1e-6
    assert abs(math.degrees(goal[names.index("right_knee")]) - (-55.75 - (119.7 - 54.68))) < 1e-6
    assert np.all(goal[h.mask] >= h.lo[h.mask] - 1e-9) and np.all(goal[h.mask] <= h.hi[h.mask] + 1e-9)
    if release:
        lims = [c for c in io.calls if c.startswith("lim_")]
        st = sum(1 for j in np.flatnonzero(h.mask) if jm.servo[j] == "st3215")
        assert lims[:st] == ["lim_900"] * st and "lim_0" in lims       # ramped down 1000 -> 0 in steps
        i_off = io.calls.index("torque_False")
        assert io.calls.index("lim_0") < i_off                            # torque off only after the fade
        assert all(v == 1000 for v in io.lim.values())                    # limit restored (torque already off)
    else:
        assert "torque_False" not in io.calls and not io.reg_writes


def test_stop_does_not_sit_a_fallen_robot():
    jm = harness.JointMap(full_map(), C53F)
    io = FadeIO(jm)
    h = make_h53(io)
    h.startup(ping=False)
    h.g_b = np.array([math.sin(math.radians(60)), 0.0, -math.cos(math.radians(60))])
    io.calls.clear()
    h.stop_sequence("tilt")
    assert "torque_False" in io.calls and not io.reg_writes
    assert io.writes <= 2   # held, no glide


def test_yes_mode_exit_sits_and_keeps_holding(tmp_path):
    p = tmp_path / "map.json"
    p.write_text(json.dumps(full_map()))
    io = RegIO(harness.JointMap(full_map(), C))
    assert harness.main(["hold", "--yes", "--map", str(p), "--log-dir", str(tmp_path), "--onnx", "/nonexistent.onnx",
                         "--constants", os.path.join(DEPLOY, "policy_constants_onerobot53_friend.json"),
                         "--seconds", "1"], io=io) == 0
    ev = list(csv.DictReader(open(next(tmp_path.glob("hold_*_events.csv")))))
    kinds = [e["kind"] for e in ev]
    assert "sit" in kinds and any("torque stays ON" in e["text"] for e in ev)


def test_old_forward_knee_constants_do_not_sit():
    jm = harness.JointMap(full_map(), C)
    io = FadeIO(jm)
    h = make_h(io)
    h.startup(ping=False)
    io.calls.clear()
    h.stop_sequence("end")
    # standing and no crouch in these constants: it holds (torque off only on a typed r, rule 2026-12-21)
    assert "torque_False" not in io.calls and io.writes <= 2
    assert any("outside these constants" in l for l in h.ui.lines)


def test_preflight_refuses_a_bus_held_by_talk_py():
    class Held(FakeSys):
        def holders(self, path):
            return [(4242, "python3 /home/radxa/robot_scripts/talk.py hello.wav")] if path == "/dev/ttyS5" else []
    lines = []
    probs = harness.preflight(copy.deepcopy(RMAP), use_head=True, sysview=Held(), say=lines.append)
    assert len(probs) == 1 and "talk.py" in probs[0] and "kill 4242" in probs[0] and "/dev/ttyS5" in probs[0]


def test_holders_finds_nothing_without_proc():
    assert harness.SysView().holders("/dev/ttyS3") == [] or os.path.exists("/proc")


# ----------------------------------------------------------------------------- speech: jaw from a WAV


def _wav(path, bursts, sr=16000, total=2.0, amp=0.5):
    """A 220 Hz tone on [(t0, t1), ...], silence elsewhere."""
    import wave
    t = np.arange(int(total * sr)) / sr
    x = np.zeros_like(t)
    for a, b in bursts:
        x[(t >= a) & (t < b)] = amp * np.sin(2 * np.pi * 220 * t[(t >= a) & (t < b)])
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    return str(path)


def test_jaw_envelope_opens_on_sound_and_closes_in_silence(tmp_path):
    import jaw
    x, sr = jaw.read_wav(_wav(tmp_path / "a.wav", [(0.5, 1.0)]))
    env = jaw.envelope(x, sr)
    t = np.arange(len(env)) * jaw.WIN_S
    assert len(env) == 100
    assert env[t < 0.5].max() == 0.0                                     # quiet gate: shut before the sound
    assert env[(t >= 0.56) & (t < 1.0)].min() > 0.95                      # open within ~3 windows (fast attack)
    assert 0.0 < env[(t >= 1.0) & (t < 1.04)].max() < 1.0                 # slower close...
    assert env[t >= 1.4].max() < 0.02                                     # ...but shut again
    assert jaw.opening_to_steps(0) == 202 and jaw.opening_to_steps(1) == 170 and jaw.opening_to_steps(7) == 170


def test_say_moves_the_jaw_with_the_policy_and_the_latency(tmp_path):
    io = FakeIO(harness.JointMap(full_map(), C))
    h = make_h(io)
    h.startup(ping=False)
    h.say_play, h.say_latency, h.say_file = False, 0.3, str(tmp_path / "say")
    h.say_queue = [_wav(tmp_path / "a.wav", [(0.5, 1.0)])]
    jaw_log = []
    orig = io.set_jaw

    def rec(v):
        orig(v)
        jaw_log.append((io.now(), v))
    io.set_jaw = rec
    q_log = []
    h.run_policy(duration=3.0, on_tick=lambda hh, r: q_log.append(r["target"].copy()))
    t0 = jaw_log[0][0]
    opened = [t - t0 for t, v in jaw_log if v <= 175]
    assert opened and 0.78 <= opened[0] <= 0.9                              # 0.3 s latency + 0.5 s of silence
    assert all(v == 202 for t, v in jaw_log if t - t0 < 0.79)
    assert jaw_log[-1][1] == 202 and h.talker is None                          # closed and finished
    assert all(170 <= v <= 202 for _, v in jaw_log)
    # the jaw is not a policy joint: 14 targets, identical to a run without speech
    io2 = FakeIO(harness.JointMap(full_map(), C))
    h2 = make_h(io2)
    h2.startup(ping=False)
    q2 = []
    h2.run_policy(duration=3.0, on_tick=lambda hh, r: q2.append(r["target"].copy()))
    assert np.allclose(np.array(q_log), np.array(q2))


def test_say_file_starts_a_clip_during_any_motion_and_stop_closes_the_jaw(tmp_path):
    io = FakeIO(harness.JointMap(full_map(), C))
    h = make_h(io)
    h.startup(ping=False)
    h.say_play, h.say_latency, h.say_file = False, 0.0, str(tmp_path / "say")
    (tmp_path / "say").write_text(_wav(tmp_path / "b.wav", [(0.0, 3.0)], total=3.0) + "\n")
    h.hold(1.0) if hasattr(h, "hold") else h.run_policy(duration=1.0)
    assert not (tmp_path / "say").exists() and h.talker is not None and io.jaw_goal <= 175
    h.stop_sequence("end", choice="r")
    assert io.jaw_goal == 202 and h.talker is None


def test_say_missing_file_is_refused_before_anything_moves(tmp_path):
    p = tmp_path / "map.json"
    p.write_text(json.dumps(full_map()))
    with pytest.raises(harness.MapError, match="--say"):
        harness.main(["stand", "--yes", "--map", str(p), "--log-dir", str(tmp_path), "--onnx", "/nonexistent.onnx",
                      "--say", str(tmp_path / "nope.wav")], io=RegIO(harness.JointMap(full_map(), C)))


def test_hardware_sends_the_jaw_in_the_head_packet_only_when_it_changes(monkeypatch):
    io, m, log, _pos, _ = _hw_io(monkeypatch)
    jm = harness.JointMap(m, C)
    io.bind(jm)
    io.set_jaw(185)
    io.write_steps(jm.rad_to_steps(HOME), jm.active)
    sc = [e for e in log if e[:2] == ("scs0009", "sync")]
    assert sc[-1][2][11] == 185 and sorted(sc[-1][2]) == [11, 21, 22, 23]
    io.write_steps(jm.rad_to_steps(HOME), jm.active)
    assert 11 not in [e for e in log if e[:2] == ("scs0009", "sync")][-1][2]   # unchanged: not resent
    io.set_jaw(100)                                                            # outside 170..202: clamped
    io.write_steps(jm.rad_to_steps(HOME), jm.active)
    assert [e for e in log if e[:2] == ("scs0009", "sync")][-1][2][11] == 170
    io.close()


# ----------------------------------------------------------------------------- loop health: CPU log, overruns, slow fault


def test_cpuwatch_reads_a_fake_linux(tmp_path):
    import syswatch
    r = tmp_path
    for i, (t, ty) in enumerate(((61500, "soc-thermal"), (59000, "gpu-thermal"))):
        d = r / f"sys/class/thermal/thermal_zone{i}"; d.mkdir(parents=True)
        (d / "temp").write_text(str(t)); (d / "type").write_text(ty)
    for c, f in ((0, 1800000), (1, 1104000)):
        d = r / f"sys/devices/system/cpu/cpu{c}/cpufreq"; d.mkdir(parents=True)
        (d / "scaling_cur_freq").write_text(str(f)); (d / "cpuinfo_max_freq").write_text("1800000")
    (r / "proc").mkdir()
    (r / "proc/meminfo").write_text("MemTotal: 2000000 kB\nMemAvailable: 1024000 kB\n")
    (r / "proc/stat").write_text("cpu 0 0 0 0\ncpu0 100 0 0 900 0\ncpu1 0 0 0 1000 0\n")
    w = syswatch.CpuWatch(root=str(r))
    a = w.sample()
    assert a["temp_c"] == {"soc-thermal": 61.5, "gpu-thermal": 59.0} and a["mhz"] == {"cpu0": 1800, "cpu1": 1104}
    assert a["throttled"] is True and a["mem_avail_mb"] == 1000 and "load_pct" not in a
    (r / "proc/stat").write_text("cpu 0 0 0 0\ncpu0 150 0 0 950 0\ncpu1 0 0 0 1100 0\n")
    assert w.sample()["load_pct"] == {"cpu0": 50.0, "cpu1": 0.0}


class SlowIO(FakeIO):
    """Reads take `slow_s` of (fake) time once t passes `after`."""

    def __init__(self, *a, slow_s=0.0, after=0.0, **k):
        super().__init__(*a, **k)
        self.slow_s, self.after = slow_s, after

    def read_steps(self, mask):
        if self.t >= self.after:
            self.t += self.slow_s
        return super().read_steps(mask)


def test_overruns_are_counted_and_a_slow_policy_loop_faults_into_sit():
    io = SlowIO(harness.JointMap(full_map(), C), slow_s=0.026, after=2.0)   # 20 -> 26 ms ticks (38 Hz) after 2 s
    h = make_h(io)
    h.cpu = type("Cpu", (), {"sample": lambda self: {"temp_c": {"soc": 70.0}}})()
    h.startup(ping=False)
    with pytest.raises(harness.Fault, match="loop too slow"):
        h.run_policy(duration=30.0)
    assert h.overruns > 100 and 25 < h.overrun_worst_ms < 28
    assert 4.5 < io.t < 9.0                         # caught within ~5 s of the slowdown
    assert any("OVERRUN #1" in l and "soc" in l for l in h.ui.lines)


def test_a_healthy_loop_has_no_overruns_and_logs_cpu_each_second(tmp_path):
    p = tmp_path / "map.json"
    p.write_text(json.dumps(full_map()))
    io = RegIO(harness.JointMap(full_map(), C))
    assert harness.main(["hold", "--yes", "--map", str(p), "--log-dir", str(tmp_path), "--onnx", "/nonexistent.onnx",
                         "--seconds", "3"], io=io) == 0
    ev = list(csv.DictReader(open(next(tmp_path.glob("hold_*_events.csv")))))
    assert not [e for e in ev if e["kind"] == "overrun"]
    meta = json.load(open(next(tmp_path.glob("hold_*_meta.json"))))
    assert meta["realtime"] == "fake IO: not pinned" and "cpu_start" in meta


# ----------------------------------------------------------------------------- show mode: protocol v1 over UDP


class FakeLink:
    """The coordinator as a script: msg_at(t) -> raw cmd dict or None (silence); polled once per tick."""

    def __init__(self, io, msg_at):
        self.io, self.msg_at, self.seq, self.sent = io, msg_at, 0, []

    def poll(self):
        m = self.msg_at(self.io.now())
        if m is None:
            return []
        self.seq += 1
        return [(self.io.now(), {"v": 1, "type": "cmd", "seq": self.seq, "t": 0.0, "ttl": 0.3, **m})]

    def send(self, st):
        self.sent.append((self.io.now(), st))


def _show(msg_at, tmp_path, **kw):
    import show
    jm = harness.JointMap(full_map(), C53F)
    io = FadeIO(jm)
    h = make_h53(io)
    link = FakeLink(io, msg_at)
    s = show.Show(h, link, stop_file=str(tmp_path / "stop"), wall=io.now, **kw)
    qs = []
    orig = io.write_steps

    def rec(steps, mask, slow=False):
        orig(steps, mask, slow)
        qs.append((io.t, io.q.copy()))
    io.write_steps = rec
    return s, io, link, qs


def test_show_sits_at_start_then_stands_and_looks_within_limits(tmp_path):
    def msg(t):
        return None if t < 2.0 else {"mode": "look", "head_yaw": 2.0, "head_pitch": 0.3}   # yaw beyond the 0.8 cap
    s, io, link, qs = _show(msg, tmp_path)
    s.run(duration=20.0)
    names = s.names
    q = np.array([x for _, x in qs])
    assert float(np.max(np.abs(np.diff(q, axis=0)))) <= math.radians(harness.MAX_SCRIPT_STEP_DEG) + 1e-9
    st = [x for _, x in link.sent]
    assert st[0]["pose"] in ("sitting", "unknown") and st[-1]["pose"] == "standing" and st[-1]["mode"] == "look"
    assert abs(st[-1]["head_yaw"] - 0.8) < 0.01 and abs(st[-1]["head_pitch"] - 0.3) < 0.01   # measured, clamped
    yaw = q[:, names.index("head_yaw")]
    assert float(np.max(np.abs(np.diff(yaw)))) <= 2.0 * 0.02 + 1e-9                          # head speed <= 2 rad/s
    assert float(np.max(np.abs(np.diff(yaw, 2)))) <= 8.0 * 0.02 * 0.02 * 1.001               # accel <= 8 rad/s^2
    legs = [names.index(n) for n in ("left_knee", "right_knee")]
    assert np.allclose(q[-1, legs], s.stance[legs], atol=1e-6)                                  # the held stance
    ts = [t for t, _ in link.sent]
    assert 0.09 < float(np.median(np.diff(ts))) < 0.11                                          # state at 10 Hz
    assert st[-1]["faults"] == []


def test_show_lost_link_holds_head_then_sits(tmp_path):
    s, io, link, qs = _show(lambda t: {"mode": "look", "head_yaw": 0.4} if t < 18.0 else None, tmp_path)
    s.run(duration=30.0)
    st = {round(t, 2): x for t, x in link.sent}
    at = lambda T: st[min(st, key=lambda k: abs(k - T))]  # noqa: E731
    assert at(17.9)["pose"] == "standing"
    assert at(18.5)["pose"] == "standing" and "cmd stale: head held" in at(18.5)["notes"]
    assert abs(at(18.5)["head_yaw"] - 0.4) < 0.02                                    # held, not centred
    assert any("lost link" in f for f in at(21.0)["notes"]) and at(29.9)["pose"] == "sitting"


def test_show_estop_file_sits_and_clears(tmp_path):
    stop = tmp_path / "stop"
    s, io, link, qs = _show(lambda t: {"mode": "stand"}, tmp_path)

    def msg(t):
        if 16.0 <= t < 26.0:
            stop.touch()
        elif stop.exists():
            stop.unlink()
        return {"mode": "stand"}
    link.msg_at = msg
    s.run(duration=45.0)
    st = {round(t, 2): x for t, x in link.sent}
    at = lambda T: st[min(st, key=lambda k: abs(k - T))]  # noqa: E731
    assert at(15.9)["pose"] == "standing" and at(16.2)["estop"] is True
    assert at(25.0)["pose"] == "sitting" and at(44.9)["pose"] == "standing" and at(44.9)["estop"] is False


def test_show_thermal_rest_and_resume(tmp_path):
    s, io, link, qs = _show(lambda t: {"mode": "stand"}, tmp_path)
    jm = s.h.jm
    io.temps = {j: 50 for j in range(jm.n)}
    hot = jm.names.index("left_knee")

    def msg(t):
        io.temps[hot] = 56 if 16.0 <= t < 30.0 else (50 if t < 16.0 else 44)
        if t >= 30.0:
            io.temps = {j: 44 for j in range(jm.n)}
        return {"mode": "stand"}
    link.msg_at = msg
    s.run(duration=50.0)
    st = {round(t, 2): x for t, x in link.sent}
    at = lambda T: st[min(st, key=lambda k: abs(k - T))]  # noqa: E731
    assert at(15.9)["pose"] == "standing"
    # rest = the friend's tall pose (sim: largest holding torque 0.18 Nm vs 0.59 in G and 0.57 in the crouch)
    assert any("thermal rest" in f for f in at(29.0)["faults"]) and at(29.0)["mode"] == "sit"
    assert at(49.9)["pose"] == "standing" and at(49.9)["temps_c"]["max"] == 44
    q = np.array([x for _, x in qs])
    assert float(np.max(np.abs(np.diff(q, axis=0)))) <= math.radians(harness.MAX_SCRIPT_STEP_DEG) + 1e-9


def test_show_thermal_rest_goes_to_the_friend_pose_or_fades_on_the_prop(tmp_path):
    for prop in (False, True):
        s, io, link, qs = _show(lambda t: {"mode": "stand"}, tmp_path)
        s.prop = prop
        jm = s.h.jm
        ik = jm.names.index("left_knee")
        io.temps = {j: 50 for j in range(jm.n)}
        knee_at, torque_at = {}, {}

        def msg(t):
            io.temps = {j: (56 if 16.0 <= t < 40.0 else 44) for j in range(jm.n)}
            knee_at[round(t, 1)] = math.degrees(io.q[ik])
            return {"mode": "stand"}
        link.msg_at = msg
        s.run(duration=60.0)
        k = knee_at[min(knee_at, key=lambda x: abs(x - 38.0))]
        want = harness.SIT_PROP_LEFT_DEG["knee"] if prop else harness.FRIEND_LEFT_DEG["knee"]
        assert abs(k - want) < 1.0, (prop, k)
        assert ("torque_False" in io.calls) == prop
        q = np.array([x for _, x in qs])
        assert s.at == "stance" and float(np.max(np.abs(np.diff(q, axis=0)))) <= math.radians(4.0) + 1e-9


def test_show_says_each_id_once_and_refuses_walk_and_bad_paths(tmp_path):
    import show
    (tmp_path / "audio").mkdir()
    _wav(tmp_path / "audio" / "hi.wav", [(0.0, 0.5)], total=0.6)
    s, io, link, qs = _show(lambda t: {"mode": "walk", "vx": 0.3, "say": {"id": 7, "wav": "hi.wav"}}, tmp_path,
                            audio_dir=str(tmp_path / "audio"))
    s.h.say_play = False
    starts = []
    orig = s.h.start_say
    s.h.start_say = lambda p: (starts.append(p), orig(p))[1]
    s.run(duration=12.0)
    assert starts == [str(tmp_path / "audio" / "hi.wav")]
    st = link.sent[-1][1]
    assert st["mode"] == "look" and st["said_id"] == 7 and any("walk not available" in f for f in st["notes"]) and st["faults"] == []
    for bad in ("../x.wav", "/etc/x.wav", "a/b.wav", "x.mp3"):
        assert show.sanitize({"v": 1, "type": "cmd", "say": {"id": 1, "wav": bad}})["say"] is None
    assert show.sanitize({"v": 1, "type": "cmd", "mode": "look", "yaw_rate": 0.3})["yaw_rate"] == 0.0
    assert show.sanitize({"v": 1, "type": "cmd", "mode": "walk", "yaw_rate": 0.3})["yaw_rate"] == 0.0   # switch off
    c = show.sanitize({"v": 1, "type": "cmd", "mode": "walk", "vx": 0.3, "vy": 0.2, "yaw_rate": 3}, walk_allowed=True)
    assert c["vx"] == 0.10 and c["vy"] == 0.0 and c["yaw_rate"] == 0.5
    assert show.sanitize({"v": 1, "type": "cmd", "mode": "walk", "vx": 0.3})["vx"] == 0.0     # walk switch off
    assert show.sanitize({"v": 2, "type": "cmd"}) is None and show.sanitize({"v": 1, "type": "state"}) is None


def test_show_fallen_at_start_keeps_torque_off(tmp_path):
    s, io, link, qs = _show(lambda t: {"mode": "stand"}, tmp_path)
    io.g_body = np.array([math.sin(math.radians(80)), 0.0, -math.cos(math.radians(80))])
    s.run(duration=2.0)
    assert "torque_True" not in io.calls and not qs and link.sent[-1][1]["pose"] == "fallen"


def test_cmdlink_udp_round_trip_newest_wins():
    import show
    import socket as so
    rx = so.socket(so.AF_INET, so.SOCK_DGRAM); rx.bind(("127.0.0.1", 0)); rx.settimeout(1.0)
    link = show.CmdLink(0, ("127.0.0.1", rx.getsockname()[1]), bind="127.0.0.1")
    port = link.sock.getsockname()[1]
    tx = so.socket(so.AF_INET, so.SOCK_DGRAM)
    for seq in (1, 3, 2):
        tx.sendto(json.dumps({"v": 1, "type": "cmd", "seq": seq, "mode": "look"}).encode(), ("127.0.0.1", port))
    tx.sendto(b"not json", ("127.0.0.1", port))
    import time as _t
    _t.sleep(0.05)
    got = link.poll()
    assert [m["seq"] for _, m in got] == [1, 3, 2] and link.n_bad == 1
    link.send({"v": 1, "type": "state", "seq": 1})
    assert json.loads(rx.recv(2048))["type"] == "state"
    link.close(); tx.close(); rx.close()


def test_show_overrun_flag_only_when_the_loop_really_falls_behind(tmp_path):
    s, io, link, qs = _show(lambda t: {"mode": "stand"}, tmp_path)
    g = s.h._gaps
    g.clear(); g.extend([0.02] * 45 + [0.026] + [0.014] + [0.02] * 3)    # one late wake-up, caught up
    assert not s.loop_behind()
    g.clear(); g.extend([0.026] * 50)                                    # 38 Hz for a second
    assert s.loop_behind()
    g.clear(); g.extend([0.02] * 47 + [0.045, 0.02, 0.02])              # one lost tick: logged only
    assert not s.loop_behind()


def test_show_accepts_a_restarted_coordinator_at_once_and_replays_its_first_say(tmp_path):
    (tmp_path / "audio").mkdir()
    _wav(tmp_path / "audio" / "hi.wav", [(0.0, 0.2)], total=0.3)
    seqs = {"n": 0}

    def msg(t):
        if 20.0 <= t < 21.5:
            return None                                                  # brain killed 1.5 s
        seqs["n"] = 1 if t >= 21.5 and seqs.get("r") is None else seqs["n"] + 1
        if t >= 21.5:
            seqs["r"] = 1
        return {"mode": "look", "head_yaw": 0.3 if t >= 21.5 else 0.0, "seq": seqs["n"],
                "say": {"id": 1, "wav": "hi.wav"}}
    s, io, link, qs = _show(msg, tmp_path, audio_dir=str(tmp_path / "audio"))
    s.h.say_play = False
    starts = []
    orig = s.h.start_say
    s.h.start_say = lambda p: (starts.append(io.t), orig(p))[1]
    s.run(duration=26.0)
    st = link.sent[-1][1]
    assert abs(st["head_yaw"] - 0.3) < 0.01            # the restarted brain (seq from 1 again) is obeyed
    assert len(starts) == 2 and starts[1] >= 21.5     # its id 1 is a new hello, played once


def test_head_filter_is_smooth_ignores_noise_and_does_not_overshoot():
    import show
    dt = 0.02
    f = show.HeadFilter([0.0, 0.0], dt)
    xs = []
    rng = np.random.default_rng(0)
    for k in range(250):                              # 1-2 deg detection noise around 0: no motion at all
        f.set_goal(np.radians(rng.uniform(-2.0, 2.0, 2)))
        xs.append(f.step().copy())
    assert np.allclose(xs, 0.0)
    for k in range(150):                              # a 0.8 rad target jump (worst case: a new person)
        f.set_goal([0.8, -0.3])
        xs.append(f.step().copy())
    x = np.array(xs)
    v = np.diff(x, axis=0) / dt
    a = np.diff(v, axis=0) / dt
    assert np.abs(v).max() <= 2.0 + 1e-9 and np.abs(a).max() <= show.HEAD_ACC * 1.001
    assert math.degrees(np.abs(np.diff(x, axis=0)).max()) < 2.3
    assert np.allclose(x[-1], [0.8, -0.3], atol=1e-3)
    assert x[:, 0].max() <= 0.8 + 1e-3 and x[:, 1].min() >= -0.3 - 1e-3   # no overshoot


def test_show_soc_temperature_warns_then_rests_and_asks_the_brain_to_pause(tmp_path):
    s, io, link, qs = _show(lambda t: {"mode": "look", "head_yaw": 0.2}, tmp_path)
    soc = {"v": 60.0}

    def cpu_at():
        t = io.t
        soc["v"] = 60.0 if t < 20 else (78.0 if t < 30 else (86.0 if t < 45 else 70.0))
        return {"temp_c": {"soc-thermal": soc["v"], "gpu-thermal": soc["v"] - 2}}
    s.h.cpu.sample = cpu_at
    s.h.cpu_every_s = 0.2
    s.run(duration=65.0)
    st = {round(t, 2): x for t, x in link.sent}
    at = lambda T: st[min(st, key=lambda k: abs(k - T))]  # noqa: E731
    assert at(19.0)["soc_c"] == 60.0 and at(19.0)["notes"] == [] and at(19.0)["pose"] == "standing"
    a = at(28.0)
    assert a["soc_c"] == 78.0 and any(n.startswith("soc hot") for n in a["notes"]) and a["faults"] == []
    b = at(44.0)
    assert any(f.startswith("thermal rest (soc") for f in b["faults"]) and any(n.startswith("pause detection") for n in b["notes"])
    assert b["mode"] == "sit"
    c = at(64.0)
    assert c["faults"] == [] and c["pose"] == "standing" and c["mode"] == "look"


def test_show_sits_when_seconds_run_out(tmp_path):
    import show
    s, io, link, qs = _show(lambda t: {"mode": "stand"}, tmp_path)
    h = s.h
    calls = []
    h.stop_sequence = lambda reason, choice=None: calls.append((reason, choice))
    s.run = lambda duration=None: None

    class A:
        state_to, cmd_port, cmd_bind, allow_walk, audio_dir, lost_sit_s, seconds, yes = (
            "127.0.0.1:5999", 0, "127.0.0.1", False, "~/audio", 2.0, 1.0, True)
    orig = show.Show
    show.Show = lambda *a, **k: s
    try:
        show.mode_show(io, h.jm, None, None, A, h.ui, h)
    finally:
        show.Show = orig
    assert calls == [("show ended (--seconds)", "s")]


def _bench_run(tmp_path, part, joints="left_knee,right_ankle,left_hip_roll"):
    p = tmp_path / "map.json"
    p.write_text(json.dumps(full_map()))
    io = RegIO(harness.JointMap(full_map(), C))
    assert harness.main(["char", "--yes", "--map", str(p), "--log-dir", str(tmp_path), "--onnx", "/nonexistent.onnx",
                         "--char-parts", part, "--char-joints", joints], io=io) == 0
    return next(tmp_path.glob("char_*_full.csv"))


def test_bare_enter_at_the_stop_menu_sits_and_keeps_torque_on(monkeypatch):
    """2026-12-21: Enter at 'Robot is HOLDING its pose. [Enter] sit down ...' released the torque while standing.
    A bare Enter must give the prompt's default (sit), never a release."""
    ui = harness.ConsoleUI(yes=False)
    monkeypatch.setattr("builtins.input", lambda msg="": "")
    assert ui.ask("Robot is HOLDING its pose. [Enter] sit down, [h] ramp to HOME first, [r] release torque now:", "s") == "s"
    monkeypatch.setattr("builtins.input", lambda msg="": "R ")
    assert ui.ask("x", "s") == "r"


@pytest.mark.parametrize("answers,released", [
    (["", "k"], False),            # bare Enter at the menu = sit, then keep
    (["x", "k"], False),           # unknown menu answer = sit
    (["h", ""], False),            # HOME, then Enter = keep holding
    (["h", "y"], False),           # HOME, unknown = keep holding
    (["h", "r"], True),            # HOME, typed r = release
    (["r"], True),                 # typed r at the menu = release now
])
def test_stop_menu_releases_torque_only_on_a_typed_r(monkeypatch, answers, released):
    """2026-12-21 rule: no prompt path turns the torque off from standing without a typed 'r'."""
    io = FakeIO(harness.JointMap(full_map(), C))
    h = make_h(io)
    h.startup(ping=False)
    h.ui = harness.ConsoleUI(yes=False)
    it = iter(answers + ["k"] * 5)
    monkeypatch.setattr("builtins.input", lambda msg="": next(it))
    off = []
    real = h.io.torque
    monkeypatch.setattr(h.io, "torque", lambda on, mask=None: (off.append(on), real(on, mask))[1])
    h.sit = lambda *a, **k: None          # the sit itself is tested elsewhere
    h.stop_sequence("test")
    assert (False in off) is released, (answers, off)


def test_one_3s_rise_and_sit_in_every_standing_part(tmp_path):
    """User 2026-12-22 ("just keep one"): one stand-up and one sit duration everywhere, 3 s minimum jerk each, the
    rise under the pitch watch. necktip's rise sit -> G and its sit at the end are 3 s, smooth, start and end at
    ~zero speed; the harness torque-on ramp (sit -> G before hold/walk) is 3 s too."""
    import charrun
    assert charrun.POSE_GLIDE_S == charrun.RISE_SIT_S == 3.0 and harness.MOVE_S["home_s"] == 3.0
    assert harness.MOVE_S["sit_s"] == 3.0 and charrun.RISE_WATCH_DEG > 0
    assert not hasattr(charrun.Char, "rises")
    assert "rises" not in charrun.TABLE + charrun.AIR and "rises" not in charrun.EST_S and "rises" not in charrun.PURPOSE
    p = tmp_path / "map.json"
    p.write_text(json.dumps(full_map()))
    io = RegIO(harness.JointMap(full_map(), C53F))
    assert harness.main(["char", "--yes", "--map", str(p), "--log-dir", str(tmp_path), "--onnx", "/nonexistent.onnx",
                         "--constants", os.path.join(DEPLOY, "policy_constants_onerobot53_G.json"),
                         "--char-parts", "necktip"], io=io) == 0
    rows = [r for r in csv.DictReader(open(next(tmp_path.glob("char_*_full.csv")))) if r["cmd_left_knee"] != ""]
    lab = [r["label"] for r in rows]
    knee = np.array([float(r["cmd_left_knee"]) for r in rows])
    G = dict(zip(*(lambda f: (f["joint_names"], np.degrees(f["q_rad"])))(json.load(open(os.path.join(DEPLOY, "pose_G.json"))))))
    sit_knee = harness.SIT_LEFT_DEG["knee"]
    for name, a, b in (("necktip rise sit -> G", sit_knee, G["left_knee"]), ("necktip sit at end", None, sit_knee)):
        i = [k for k, l in enumerate(lab) if l == name]
        assert abs(len(i) * 0.02 - 3.0) < 0.03, (name, len(i))
        a = knee[i[0] - 1] if a is None else a
        assert abs(knee[i[0] - 1] - a) < 0.05 and abs(knee[i[-1]] - b) < 0.05, name
        d = np.abs(np.diff(knee[i[0] - 1:i[-1] + 1]))
        dist = abs(b - a)
        assert d.max() <= 1.875 * dist / 3.0 * 0.02 * 1.01, name    # min-jerk peak speed, never more
        assert d[0] < 0.01 * dist and d[-1] < 0.01 * dist, name       # starts and ends at ~zero speed
    assert abs(knee[-1] - sit_knee) < 1.0                            # ends in the sit, torque on


@pytest.mark.parametrize("part,must", [("necktip", ("necktip G still", "necktip tip neck forward", "necktip sit at end")),
                                       ("weighair", ("weighair left_knee up", "weighair neck_pitch down",
                                                     "weighair right_knee up back")),
                                       ("weighlean", ("weighlean rise sit -> G", "weighlean lean fwd 1",
                                                      "weighlean lean back 2", "weighlean sit at end"))])
def test_next_visit_parts_run_on_the_fake_robot(tmp_path, part, must):
    """Next-visit parts (2026-12-22): necktip (rise, G still, neck-only forward tip, sit), weighair, weighlean."""
    import charrun
    p = tmp_path / "map.json"
    p.write_text(json.dumps(full_map()))
    io = RegIO(harness.JointMap(full_map(), C53F))
    assert harness.main(["char", "--yes", "--map", str(p), "--log-dir", str(tmp_path), "--onnx", "/nonexistent.onnx",
                         "--constants", os.path.join(DEPLOY, "policy_constants_onerobot53_G.json"),
                         "--char-parts", part], io=io) == 0
    labs = {r["label"] for r in csv.DictReader(open(next(tmp_path.glob("char_*_full.csv"))))}
    for m in must:
        assert any(l.startswith(m) for l in labs), (m, sorted(labs)[:40])
    if part == "necktip":   # neck only: no leg lean, no sway; the way back is one slow minimum-jerk glide
        assert not any(("side lean" in l) or ("knees" in l) or ("hips" in l) or l.startswith("sway") for l in labs)
        rows = [r for r in csv.DictReader(open(next(tmp_path.glob("char_*_full.csv")))) if r["cmd_neck_pitch"] != ""]
        back = np.array([float(r["cmd_neck_pitch"]) for r in rows if r["label"] == "necktip tip neck forward back"])
        out = np.array([float(r["cmd_neck_pitch"]) for r in rows if r["label"].startswith("necktip tip neck forward -")])
        assert len(back) * 0.02 >= (back[0] - back[-1] if back[0] > back[-1] else back[-1] - back[0]) / charrun.NECK_BACK_DPS * 0.9
        dv = np.abs(np.diff(back)) / 0.02
        assert dv.max() <= 1.875 * charrun.NECK_BACK_DPS * 1.05 and dv[0] < 1.0 and dv[-1] < 1.0
        assert out.min() < back.max() - 20 or out.max() > back.min() + 20   # the way back covers the way out
    assert part in charrun.PURPOSE and len(charrun.PURPOSE[part]) == 3


def test_question_mark_prints_the_purpose_and_asks_again(monkeypatch):
    import charrun
    out = []
    ui = harness.ConsoleUI(yes=False)
    monkeypatch.setattr(ui, "say", lambda m="": out.append(m))
    it = iter(["?", ""])
    monkeypatch.setattr("builtins.input", lambda msg="": next(it))
    pu = charrun.PurposeUI(ui, type("H", (), {"full": None})())
    pu.part = "necktip"
    assert pu.ask("Enter:", "") == ""
    assert any(charrun.PURPOSE["necktip"][0] in l for l in out)


def test_removed_parts_and_modes_are_refused_and_parts_go_sit_G_sit(tmp_path):
    """2026-12-22 clean-up: the robot has two states, sit and pose G. Old part names and the lean mode are gone;
    every standing part never commands the friend's pose, starts by rising from the sit and ends sitting."""
    import charrun
    assert set(charrun.AIR + charrun.TABLE) == {"weighair", "still_table", "necktip", "weighlean", "wsquat", "wlean", "wsway", "heelback", "heelpaper"}
    p = tmp_path / "map.json"
    p.write_text(json.dumps(full_map()))
    args = ["char", "--yes", "--map", str(p), "--log-dir", str(tmp_path), "--onnx", "/nonexistent.onnx",
            "--constants", os.path.join(DEPLOY, "policy_constants_onerobot53_G.json")]
    for part in ("poseG", "easyG", "crouchG", "tipjoints", "sway", "suite", "bench", "benchG", "squat", "seg_table",
                 "tipsnext", "swayfast", "rises", "yawsign"):
        io = RegIO(harness.JointMap(full_map(), C53F))
        with pytest.raises(harness.MapError, match="unknown --char-parts"):
            harness.main(args + ["--char-parts", part], io=io)
    with pytest.raises(SystemExit):
        harness.main(["lean", "--yes", "--map", str(p)], io=RegIO(harness.JointMap(full_map(), C53F)))
    F = json.load(open(os.path.join(DEPLOY, "pose_friend_steps.json")))
    sit_knee = harness.SIT_LEFT_DEG["knee"]
    legs = [n for n in F["joint_names"] if any(n.endswith(k) for k in ("hip_pitch", "knee", "ankle"))]
    fq = dict(zip(F["joint_names"], np.degrees(F["q_rad"])))
    for part in ("necktip",):
        d = tmp_path / part
        d.mkdir()
        io = RegIO(harness.JointMap(full_map(), C53F))
        assert harness.main(args[:5] + [str(d)] + args[6:] + ["--char-parts", part], io=io) == 0, part
        rows = [r for r in csv.DictReader(open(next(d.glob("char_*_full.csv")))) if r["cmd_left_knee"] != ""]
        assert not any("friend" in r["label"] for r in rows), part
        Q = np.array([[float(r["cmd_" + n]) for n in legs] for r in rows])
        dist = np.max(np.abs(Q - np.array([fq[n] for n in legs])), axis=1)
        assert dist.min() > 1.0, (part, dist.min())                       # never AT the friend's pose
        assert abs(float(rows[-1]["cmd_left_knee"]) - sit_knee) < 1.0, part  # ends sitting


def _char_rows(tmp_path, part):
    p = tmp_path / "map.json"
    p.write_text(json.dumps(full_map()))
    io = RegIO(harness.JointMap(full_map(), C53F))
    assert harness.main(["char", "--yes", "--map", str(p), "--log-dir", str(tmp_path), "--onnx", "/nonexistent.onnx",
                         "--constants", os.path.join(DEPLOY, "policy_constants_onerobot53_G.json"),
                         "--char-parts", part], io=io) == 0
    return [r for r in csv.DictReader(open(next(tmp_path.glob("char_*_full.csv")))) if r["cmd_left_knee"] != ""]


def test_weighair_sweeps_each_joint_both_ways_smoothly_and_skips_hip_yaw_and_ankles(tmp_path):
    """User 2026-12-22: each weighed joint G -> +A -> -A -> G by minimum jerk (both directions cross the same angles,
    peak speed 1.875 x the mean, zero speed at the ends); the other joints stay at G; hip yaws never move."""
    import charrun
    rows = _char_rows(tmp_path, "weighair")
    G = dict(zip(*(lambda f: (f["joint_names"], np.degrees(f["q_rad"])))(json.load(open(os.path.join(DEPLOY, "pose_G.json"))))))
    sw = [r for r in rows if r["label"].startswith("weighair ")]
    for n in ("left_hip_yaw", "right_hip_yaw", "left_ankle", "right_ankle"):
        assert max(abs(float(r["cmd_" + n]) - G[n]) for r in sw) < 1e-3, n
    for n in charrun.WEIGH_JOINTS:
        seg = [r for r in sw if r["label"].startswith(f"weighair {n} ")]
        c = np.array([float(r["cmd_" + n]) for r in seg])
        up, dn = c.max() - G[n], G[n] - c.min()
        dn0, up0 = charrun.WEIGH_TRAVEL[n.replace("right_", "left_")]
        if n.startswith("right_"):
            dn0, up0 = up0, dn0
        assert abs(up - up0) < 0.01 and abs(dn - dn0) < 0.01, (n, up, dn)          # none clipped by the range
        v = np.abs(np.diff(c)) / 0.02
        assert v.max() <= 1.875 * charrun.WEIGH_DPS * 1.05, (n, v.max())
        assert abs(c[-1] - G[n]) < 0.05
        others = [m for m in G if m != n and "cmd_" + m in seg[0]]
        assert max(abs(float(r["cmd_" + m]) - G[m]) for r in seg for m in others) < 1e-3, n
        for lab in ("up", "down", "up back"):     # every leg of the sweep starts and ends at ~zero speed
            cc = np.array([float(r["cmd_" + n]) for r in seg if r["label"] == f"weighair {n} {lab}"])
            assert abs(cc[1] - cc[0]) / 0.02 < 0.5 and abs(cc[-1] - cc[-2]) / 0.02 < 0.5, (n, lab)


def test_weighlean_leans_forward_first_inside_the_window_and_ends_sitting(tmp_path):
    """Both ankles mirrored (forward = left ankle down, right up, as the Dec 21 tip windows), +-LEAN_AMP_DEG, minimum
    jerk, LEAN_REPS times, from the 3 s rise into G; ends in the sit."""
    import charrun
    rows = _char_rows(tmp_path, "weighlean")
    G = dict(zip(*(lambda f: (f["joint_names"], np.degrees(f["q_rad"])))(json.load(open(os.path.join(DEPLOY, "pose_G.json"))))))
    ln = [r for r in rows if " lean " in r["label"]]
    L = np.array([float(r["cmd_left_ankle"]) for r in ln]) - G["left_ankle"]
    R = np.array([float(r["cmd_right_ankle"]) for r in ln]) - G["right_ankle"]
    assert np.allclose(L, -R, atol=1e-3)
    assert abs(L.min() + charrun.LEAN_AMP_DEG) < 0.01 and abs(L.max() - charrun.LEAN_AMP_DEG) < 0.01
    first = [float(r["cmd_left_ankle"]) - G["left_ankle"] for r in ln if r["label"] == "weighlean lean fwd 1"]
    assert first[-1] < -4.0                                         # forward first
    assert max(np.abs(np.diff(L))) / 0.02 <= 1.875 * charrun.LEAN_AMP_DEG / charrun.LEAN_LEG_S * 1.05
    assert sum(1 for r in ln if r["label"].startswith("weighlean lean fwd")) and \
        {r["label"] for r in ln if r["label"].startswith("weighlean lean fwd")} == {f"weighlean lean fwd {i + 1}" for i in range(charrun.LEAN_REPS)}
    assert abs(float(rows[-1]["cmd_left_knee"]) - harness.SIT_LEFT_DEG["knee"]) < 1.0


def _wpose(name):
    f = json.load(open(os.path.join(DEPLOY, "pose_weigh.json")))
    return dict(zip(f["joint_names"], np.degrees(f["poses"][name]["q_rad"])))


def _speeds(rows, names):
    c = np.array([[float(r["cmd_" + n]) for n in names] for r in rows])
    return np.abs(np.diff(c, axis=0)) / 0.02, c


def test_weigh_poses_mirror_the_legs_and_move_only_sagittal_leg_joints():
    """pose_weigh.json (make_weigh_poses.py): every pose differs from G only in hip pitch, knee and ankle; the
    left/right changes are near mirror images (same physical motion, opposite joint signs, within 3 deg)."""
    G = dict(zip(*(lambda f: (f["joint_names"], np.degrees(f["q_rad"])))(json.load(open(os.path.join(DEPLOY, "pose_G.json"))))))
    f = json.load(open(os.path.join(DEPLOY, "pose_weigh.json")))
    assert set(f["poses"]) == {"M0"} | {f"lean{l:+d} {t}" for l in (-8, 0, 8) for t in ("low", "deep")}
    for name, p in f["poses"].items():
        q = _wpose(name)
        assert p["ik_err"] < 1e-5, name
        assert abs(p["com_ahead_of_feet_mm"] - f["poses"]["M0"]["com_ahead_of_feet_mm"]) < 0.5, name
        for n in G:
            if not any(n.endswith(j) for j in ("hip_pitch", "knee", "ankle")):
                assert abs(q[n] - G[n]) < 1e-9, (name, n)
        for j in ("hip_pitch", "knee", "ankle"):
            dl, dr = q[f"left_{j}"] - G[f"left_{j}"], q[f"right_{j}"] - G[f"right_{j}"]
            if name != "M0":
                dl, dr = dl - (_wpose("M0")[f"left_{j}"] - G[f"left_{j}"]), dr - (_wpose("M0")[f"right_{j}"] - G[f"right_{j}"])
                assert abs(dl + dr) < 3.0, (name, j, dl, dr)
        assert abs(p["sole_pitch_deg"][0] - p["sole_pitch_deg"][1]) < 0.01, name


def test_wsquat_visits_every_lean_low_and_deep_slowly_and_ends_sitting(tmp_path):
    import charrun
    rows = _char_rows(tmp_path, "wsquat")
    names = [k[4:] for k in rows[0] if k.startswith("cmd_")]
    w = [r for r in rows if r["label"].startswith("wsquat ") and "sit" not in r["label"] and "rise" not in r["label"]]
    v, c = _speeds(w, names)
    assert v.max() <= 1.875 * charrun.W_DPS * 1.05, v.max()
    assert not any("abort" in r["label"] for r in rows)
    for lean in (-8, 0, 8):
        for tag, lab in (("deep", f"wsquat lean{lean:+d} down 2"), ("low", f"wsquat lean{lean:+d} up 2")):
            last = [r for r in w if r["label"] == lab][-1]
            q = _wpose(f"lean{lean:+d} {tag}")
            assert max(abs(float(last["cmd_" + n]) - q[n]) for n in names) < 0.01, (lean, tag)
    assert abs(float(rows[-1]["cmd_left_knee"]) - harness.SIT_LEFT_DEG["knee"]) < 1.0


def test_wlean_mirrored_ankles_at_two_neck_angles(tmp_path):
    import charrun
    rows = _char_rows(tmp_path, "wlean")
    M0 = _wpose("M0")
    for nk in charrun.WLEAN_NECK_DEG:
        seg = [r for r in rows if r["label"].startswith(f"wlean neck{nk:+.0f} ") and "to" != r["label"].split()[-1]]
        L = np.array([float(r["cmd_left_ankle"]) for r in seg]) - M0["left_ankle"]
        R = np.array([float(r["cmd_right_ankle"]) for r in seg]) - M0["right_ankle"]
        assert np.allclose(L, -R, atol=1e-3)
        assert abs(L.min() + charrun.WLEAN_DEG) < 0.01 and abs(L.max() - charrun.WLEAN_DEG) < 0.01
        assert abs(float(seg[-1]["cmd_neck_pitch"]) - (M0["neck_pitch"] + nk)) < 0.01
    names = [k[4:] for k in rows[0] if k.startswith("cmd_")]
    v, _ = _speeds([r for r in rows if r["label"].startswith("wlean ") and "sit" not in r["label"]
                    and "rise" not in r["label"]], names)
    assert v.max() <= 1.875 * charrun.W_DPS * 1.05


def test_wsway_moves_both_hip_rolls_together_smoothly_within_amplitude(tmp_path):
    import charrun
    rows = _char_rows(tmp_path, "wsway")
    M0 = _wpose("M0")
    for A in charrun.WSWAY_AMPS:
        seg = [r for r in rows if r["label"] == f"wsway amp{A:g}"]
        L = np.array([float(r["cmd_left_hip_roll"]) for r in seg]) - M0["left_hip_roll"]
        R = np.array([float(r["cmd_right_hip_roll"]) for r in seg]) - M0["right_hip_roll"]
        assert np.allclose(L, R, atol=1e-3) and A - 0.3 < np.abs(L).max() <= A + 1e-3
        assert abs(L[0]) < 0.05 and abs(L[-1]) < 0.05
        assert np.abs(np.diff(L)).max() / 0.02 <= 2 * math.pi * A / charrun.WSWAY_T * 1.3
        for n in ("left_knee", "right_ankle", "neck_pitch", "left_hip_pitch"):
            assert max(abs(float(r["cmd_" + n]) - M0[n]) for r in seg) < 1e-3


def test_heelback_pause_then_m0_and_slack_back_tips_mirrored_and_ends_sitting(tmp_path):
    import charrun
    rows = _char_rows(tmp_path, "heelback")
    labs = [r["label"] for r in rows]
    for want in ("heel C after", "heel G -> M0", "heel M0 -> G"):
        assert want in labs
    assert any(l.startswith("heel A M0 back +") for l in labs) and any(l.startswith("heel B slack back +") for l in labs)
    M0 = _wpose("M0")
    seg = [r for r in rows if r["label"].startswith("heel A M0 back +")]
    L = np.array([float(r["cmd_left_ankle"]) for r in seg]) - M0["left_ankle"]
    R = np.array([float(r["cmd_right_ankle"]) for r in seg]) - M0["right_ankle"]
    assert np.allclose(L, -R, atol=1e-3) and L.min() > -1e-3
    c = [float(r["cmd_left_ankle"]) for r in rows if r["label"] == "heel C after"]
    names = [k[4:] for k in rows[0] if k.startswith("cmd_")]
    v, _ = _speeds(rows, names)
    assert v.max() < 60.0
    assert any(l.startswith("heel sit at end") for l in labs)


def test_heelpaper_holds_still_g_logs_and_ends_sitting(tmp_path):
    rows = _char_rows(tmp_path, "heelpaper")
    labs = [r["label"] for r in rows]
    assert "paper G still" in labs and "paper G after" in labs
    assert any(l.startswith("paper sit at end") for l in labs)

"""deploy/selfcal.py (`harness.py calibrate`): the solve, the outputs, the CLI routing, the CAD constants.

The full blind proof in the deployment sim is too slow for the suite (minutes); these lock the maths:
a synthetic record built from known errors through the CAD sole chain must be recovered exactly.
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPLOY = os.path.join(ROOT, "deploy")
sys.path.insert(0, DEPLOY)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import harness  # noqa: E402
import selfcal as sc  # noqa: E402
from test_deploy_harness import C, FakeIO, full_map  # noqa: E402

C_NB = json.load(open(os.path.join(DEPLOY, "policy_constants_nobatt.json")))
L, R = sc.L, sc.R


def test_decode_load_register_and_signed():
    assert sc.decode_load(150) == 150
    assert sc.decode_load(-150) == -150
    assert sc.decode_load(0x400 | 150) == -150  # bit 10 = direction, bits 0-9 = magnitude (0.1 %)
    assert sc.decode_load(0x0800 | 150) == 150   # stray higher bits are not magnitude
    assert np.isnan(sc.decode_load(None))


def test_wls_reports_unidentified_as_inf():
    x, s = sc.wls([([1, 1, 0], 3.0, 1.0), ([-1, 0, 1], 1.0, 1.0)], 3)  # stops alone: rank 2 of 3
    assert np.isinf(s).all()
    assert x[1] + x[2] == pytest.approx(4.0)
    x, s = sc.wls([([1, 1, 0], 3.0, 1.0), ([-1, 0, 1], 1.0, 1.0), ([0, 1, 0], 2.0, 1.0)], 3)
    assert x[1:] == pytest.approx([2.0, 2.0]) and np.isfinite(s).all()


def test_new_map_moves_zero_by_the_error():
    m = full_map()
    m2 = sc.new_map(m, {"left_knee": 10.0})
    jm, jm2 = harness.JointMap(m, C), harness.JointMap(m2, C)
    steps = jm.rad_to_steps(np.asarray(C["home_rad"]))
    assert math.degrees(jm.steps_to_rad(steps)[3] - jm2.steps_to_rad(steps)[3]) == pytest.approx(10.0, abs=0.01)


def synthetic(err, bias=(4.0, -2.5), photo=True, holds=((2.0, 1.0), (-3.0, -1.5))):
    """A record as MapCal writes it, from the CAD chain and known errors e (believed - true, deg)."""
    rmap = full_map()
    rmap["imu"].update(up=[0, 0, 1], fwd=[1, 0, 0])
    jm = harness.JointMap(rmap, C_NB)
    home = np.degrees(C_NB["home_rad"])
    e = np.zeros(14)
    for n, v in err.items():
        e[jm.names.index(n)] = v
    st = lambda q_true_deg: jm.rad_to_steps(np.radians(np.asarray(q_true_deg) + e)).tolist()  # noqa: E731
    rec = dict(stops={}, hand={}, stand=[], photo_pitch=[], meta=dict(rmap0=rmap, date="test"))
    centre = dict(knee=-10.0, ankle=-5.0, roll=1.5, yaw=3.0)
    width = dict(knee=200.0, ankle=120.0, roll=48.0, yaw=72.0)
    for k in sc.STOP_JOINTS:
        for side, sg in (("left", 1), ("right", -1)):
            n = sc.joint_name(side, k)
            j = jm.names.index(n)
            c = sg * centre[k] + e[j]
            rec["stops"][n] = dict(lo_deg=c - width[k] / 2, hi_deg=c + width[k] / 2, reasons=["load", "load"])
    for side, sg in (("left", 1), ("right", -1)):
        rec["hand"][side] = {k: sg * sc.HAND_REF[k] + e[jm.names.index(sc.joint_name(side, k))]
                             for k in ("knee", "ankle", "yaw")}
    for th, ph in holds:  # true trunk pitch / roll held by the user; flat soles -> hips by the chain
        q = home.copy()
        for side, sg in (("left", 1), ("right", -1)):
            J = sc.SIDES[side]
            q[J["pitch"]] = home[J["pitch"]] - sg * th
            q[J["roll"]] = home[J["roll"]] + ph * math.cos(math.radians(th))
        g_old = np.array([math.tan(math.radians(th + bias[0])), math.tan(math.radians(ph + bias[1])), -1.0])
        acc = jm_frame(rmap).R.T @ (-g_old / np.linalg.norm(g_old))
        rec["stand"].append(dict(steps=st(q), acc=acc.tolist()))
        rec["photo_pitch"].append(th)
    if not photo:
        rec["photo_pitch"] = []
    return rec


def jm_frame(rmap):
    return harness.ImuFrame(rmap["imu"]["up"], rmap["imu"]["fwd"])


ERR = {"left_knee": 15.0, "right_knee": -2.0, "left_ankle": 6.7, "right_ankle": 1.0, "left_hip_roll": 5.0,
       "right_hip_roll": -5.0, "left_hip_yaw": -5.0, "right_hip_yaw": 5.0, "left_hip_pitch": 12.0,
       "right_hip_pitch": -18.0}


def test_synthetic_record_is_recovered_exactly():
    cal = sc.MapCal.from_record(synthetic(ERR), C_NB)
    res = cal.solve()
    for n, v in ERR.items():
        assert res["errors"][n][0] == pytest.approx(v, abs=0.2), n
    lv = res["level"]
    assert (lv["pitch"], lv["roll"]) == pytest.approx((4.0, -2.5), abs=0.1)
    # the new level makes a level trunk read level
    f = harness.ImuFrame([0, 0, 1], [1, 0, 0], res["map"]["imu"]["level_accel"])
    g_old = np.array([math.tan(math.radians(4.0)), math.tan(math.radians(-2.5)), -1.0])
    acc_level = jm_frame(res["map"]).R.T @ (-g_old / np.linalg.norm(g_old))  # chip reading, trunk level
    p, r = harness.pitch_roll_deg(-f.to_body(acc_level))
    assert abs(p) < 0.05 and abs(r) < 0.05
    rep = cal.report()
    assert "identifiable only as a sum" in rep and "left_hip_pitch" in rep


def test_without_photo_only_the_sum_is_known():
    cal = sc.MapCal.from_record(synthetic(ERR, photo=False), C_NB)
    res = cal.solve()
    e_l, e_r = res["errors"]["left_hip_pitch"][0], res["errors"]["right_hip_pitch"][0]
    b = cal.sol["pitch"]["b"]
    assert e_l + b == pytest.approx(12.0 + 4.0, abs=0.2)   # left: e + bias
    assert e_r - b == pytest.approx(-18.0 - 4.0, abs=0.2)  # right: e - bias
    assert "NO PHOTO" in cal.report()
    # the photo later fixes the split
    cal.set_photo("2.0,-3.0")
    res = cal.solve()
    assert res["errors"]["left_hip_pitch"][0] == pytest.approx(12.0, abs=0.2)


def test_hip_roll_needs_no_imu_reference():
    """Stops give e_L + e_R (the trunk-roll mode); the flat stand gives e_L - e_R; so a wrong IMU roll
    bias cannot leak into the hip rolls."""
    for bias in ((0.0, 0.0), (0.0, 7.0)):
        res = sc.MapCal.from_record(synthetic(ERR, bias=bias), C_NB).solve()
        assert res["errors"]["left_hip_roll"][0] == pytest.approx(5.0, abs=0.2)
        assert res["level"]["roll"] == pytest.approx(bias[1], abs=0.1)


def test_limits_and_facts(tmp_path):
    cal = sc.MapCal.from_record(synthetic(ERR), C_NB)
    res = cal.solve()
    assert res["limits"]["left_knee"] == pytest.approx([-110.0, 90.0], abs=0.2)  # true frame, not the believed one
    assert res["limits"]["right_knee"] == pytest.approx([-90.0, 110.0], abs=0.2)
    p = tmp_path / "facts.json"
    p.write_text(json.dumps({"joint_limits_deg": {"left_knee": [0, 0], "keep": 1}, "other": 2}))
    sc.write_facts(str(p), res["limits"], "2026-12-20", "test")
    f = json.loads(p.read_text())
    assert f["other"] == 2 and f["joint_limits_deg"]["keep"] == 1
    assert f["joint_limits_deg"]["left_knee"] == res["limits"]["left_knee"]
    assert "2026-12-20" in f["joint_limits_deg"]["_source_powered_stops"]


def test_hold_log_implication_signs():
    d = sc.hold_log_implication(-6.6, -3.7, 1.0, 0.0)
    assert d["left_hip_pitch"] == pytest.approx(7.6) and d["right_hip_pitch"] == pytest.approx(-7.6)
    assert d["left_hip_roll"] == d["right_hip_roll"] == pytest.approx(-3.7)
    assert sc.hold_log_implication(-6.6, -3.7, 1.0, 0.0, bias=(-7.6, -3.7))["left_hip_pitch"] == pytest.approx(0.0)


def test_calibrate_routes(monkeypatch, tmp_path):
    p = tmp_path / "map.json"
    p.write_text(json.dumps(full_map()))
    seen = []
    monkeypatch.setattr(sc, "mode_selfcal", lambda *a, **k: seen.append("selfcal") or 0)
    io = FakeIO(harness.JointMap(full_map(), C))
    harness.main(["calibrate", "--yes", "--map", str(p), "--log-dir", str(tmp_path), "--facts", ""], io=io)
    assert seen == ["selfcal"]   # the old --hand-pose / --sweeps routes were removed 2026-12-22


def test_cad_constants_match_the_hard_coded_ones():
    pytest.importorskip("mujoco")
    pytest.importorskip("scipy")
    k = sc.cad_constants()
    assert k["top_edge_front_down_deg"] == pytest.approx(sc.TOP_EDGE_FRONT_DOWN_DEG, abs=0.02)
    assert k["top_edge_len_mm"] > 55
    assert k["stand_ref_deg"] == pytest.approx(sc.STAND_REF_DEG, abs=0.05)
    assert k["ankle_square_left_deg"] == pytest.approx(sc.HAND_REF["ankle"], abs=0.1)
    assert k["ankle_square_right_deg"] == pytest.approx(sc.HAND_REF["ankle"], abs=0.1)
    np.testing.assert_allclose(k["sole_chain_left"], [[0, 0, 1, -1, 1], [0, -1, 0, 0, 0]], atol=0.02)
    np.testing.assert_allclose(k["sole_chain_right"], [[0, 0, -1, 1, -1], [0, -1, 0, 0, 0]], atol=0.02)

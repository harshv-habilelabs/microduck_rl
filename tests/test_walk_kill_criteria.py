"""scripts/walk_kill_criteria.py: each criterion fails on the fault it exists for."""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
wk = pytest.importorskip("walk_kill_criteria")

DT = 0.02
LIM = np.tile(np.radians([[-60.0, 60.0]]), (14, 1))
CAP = 5.55


def _rec(period=0.6, swing=0.2, amp_deg=10.0, vx=0.2, seconds=10.0, both_feet=True, hop=False):
    """A synthetic walk: left/right swings half a cycle apart, sinusoidal joints."""
    n = int(seconds / DT)
    t = np.arange(n) * DT
    ph = (t / period) % 1.0
    con = np.ones((n, 2), bool)
    con[:, 0] = ~(ph < swing / period)
    right = (ph + (0.0 if hop else 0.5)) % 1.0
    if both_feet:
        con[:, 1] = ~(right < swing / period)
    q = np.radians(amp_deg) * np.sin(2 * np.pi * ph)[:, None] * np.ones((1, 14))
    vel = np.tile([vx, 0.0, 0.0], (n, 1))
    return dict(contact=con, joints=q, vel=vel)


def _judge(cmd=0.2, **kw):
    runs = [wk.run_numbers(_rec(**kw), None, LIM) for _ in range(2)]
    return {k: p for k, (p, _) in wk.judge(cmd, runs, CAP).items()}


def test_a_clean_walk_passes_everything():
    res = _judge()
    assert res == dict(falls=True, limits=True, joint_speed=True, speed=True, alternation=True, cycle=True)
    n = wk.run_numbers(_rec(), None, LIM)
    assert n["cycle_s"] == pytest.approx(0.6, abs=0.021) and n["steps_per_s"] == pytest.approx(2 / 0.6, abs=0.2)
    assert n["joint_speed"] == pytest.approx(math.radians(10) * 2 * math.pi / 0.6, rel=0.05)


def test_a_fall_fails():
    runs = [wk.run_numbers(_rec(), None, LIM), wk.run_numbers(_rec(), 4.2, LIM)]
    passed, detail = wk.judge(0.2, runs, CAP)["falls"]
    assert not passed and "1/2" in detail


def test_not_tracking_the_command_fails():
    assert not _judge(cmd=0.2, vx=0.05)["speed"]
    assert _judge(cmd=0.2, vx=0.16)["speed"] and not _judge(cmd=0.2, vx=0.14)["speed"]


def test_one_footed_and_hopping_gaits_fail_alternation():
    assert not _judge(both_feet=False)["alternation"]       # only the left foot ever swings
    assert not _judge(hop=True)["alternation"]              # both feet leave together: flight


@pytest.mark.parametrize("period,ok", [(0.35, False), (0.45, True), (0.6, True), (1.0, False)])
def test_cycle_band(period, ok):
    assert _judge(period=period, swing=period / 3, amp_deg=5.0)["cycle"] is ok


def test_a_nine_hz_flick_fails_the_cycle_and_the_speed():
    res = _judge(period=0.11, swing=0.06, amp_deg=8.0)
    assert not res["cycle"] and not res["joint_speed"]


def test_joint_speed_and_limit_margin():
    assert not _judge(amp_deg=40.0)["joint_speed"]          # 40 deg at 0.6 s = 7.3 rad/s
    assert _judge(amp_deg=49.0, period=0.9, swing=0.3)["limits"]       # 11 deg from the 60 deg limit
    assert not _judge(amp_deg=51.0, period=0.9, swing=0.3)["limits"]   # 9 deg


def test_standing_must_be_still():
    still = dict(contact=np.ones((500, 2), bool), joints=np.zeros((500, 14)), vel=np.zeros((500, 3)))
    ok = wk.judge(0.0, [wk.run_numbers(still, None, LIM)], CAP)
    assert all(p for p, _ in ok.values()) and "stand" in ok
    stepping = wk.judge(0.0, [wk.run_numbers(_rec(vx=0.0), None, LIM)], CAP)
    assert not stepping["stand"][0]
    drifting = dict(still, vel=np.tile([0.05, 0.0, 0.0], (500, 1)))
    assert not wk.judge(0.0, [wk.run_numbers(drifting, None, LIM)], CAP)["stand"][0]


def test_limits_come_from_the_facts_file_where_measured():
    lim, n = wk.limits_for("nobatt", ["left_knee", "left_ankle"])
    assert lim.shape == (2, 2) and 0 <= n <= 2

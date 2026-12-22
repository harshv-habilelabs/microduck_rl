"""The pre-training gate (src/mjlab_microduck/pretrain_gate.py).

Two things are locked here: each check fails on the fault it exists for and passes
on a gait the hardware can do, and `train <walk task>` really is refused (-Phase
tasks on every check, the reference-free NoBatt walk on the model checks).
"""

import copy
import math
import sys

import numpy as np
import pytest

from mjlab_microduck import pretrain_gate as pg

LEGS = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
        "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"]


def _reference(period=0.6, amp_deg=15.0, home_knee=0.6, bins=60):
    """A sinusoidal gait: every leg joint swings +-amp_deg about HOME once per cycle."""
    phase = 2 * np.pi * np.arange(bins) / bins
    wave = math.radians(amp_deg) * np.sin(phase)
    table = np.tile(wave[None, :, None], (2, 1, 10))
    home = [0.0] * 14
    home[3], home[12] = home_knee, -home_knee
    return {"gait_period_s": period, "num_bins": bins, "leg_joint_order": LEGS, "home": home,
            "speeds": [0.0, 0.2], "joint_pos": table.tolist(), "action": table.tolist(),
            "stance": np.ones((2, bins, 2)).tolist()}


def _inputs(reference=None, facts=None, limit_deg=90.0, **kw):
    lim = math.radians(limit_deg)
    reference = reference or _reference()
    deploy = {"home_rad": list(reference["home"]), "gait_period_s": reference["gait_period_s"]}
    args = dict(robot="test", reference=reference, limits_rad={j: (-lim, lim) for j in pg.JOINTS},
                facts=facts, deploy_constants=deploy, scene=None, sim_delay_ms=(20.0, 60.0),
                sim_kp_fw=32.0, servo_speed_rad_s=11.1)
    args.update(kw)
    return pg.GateInputs(**args)


def test_peak_speed_of_a_sine_is_amplitude_times_omega():
    ref = _reference(period=0.6, amp_deg=15.0)
    peak = pg._peak_speed(np.asarray(ref["joint_pos"]), 0.6)
    assert peak == pytest.approx(math.radians(15.0) * 2 * math.pi / 0.6, rel=0.01)


def test_a_gait_the_servo_can_follow_passes():
    inp = _inputs()  # 15 deg at 0.6 s = 2.7 rad/s; knee HOME 34 deg, 41 deg from a 90 deg limit
    for check in (pg.check_joint_speed, pg.check_target_speed, pg.check_cadence, pg.check_home):
        assert check(inp).status == pg.PASS, check(inp)
    assert pg.check_limit_margin(inp).status == pg.WARN  # passes the margin, but the limits are CAD-only


def test_too_fast_a_joint_fails():
    r = pg.check_joint_speed(_inputs(_reference(period=0.45, amp_deg=30.0)))  # 7.3 rad/s > 5.55
    assert r.status == pg.FAIL and "knee" in r.detail


def test_targets_that_outrun_the_servo_fail():
    ref = _reference()
    ref["action"] = (4.5 * np.asarray(ref["action"])).tolist()  # 12.4 rad/s targets
    assert pg.check_target_speed(_inputs(ref)).status == pg.FAIL


@pytest.mark.parametrize("period,status", [(0.35, pg.FAIL), (0.45, pg.PASS), (0.6, pg.PASS), (1.0, pg.PASS), (1.2, pg.FAIL)])
def test_cadence_band(period, status):
    assert pg.check_cadence(_inputs(_reference(period=period))).status == status


def test_limit_margin_needs_10_deg_cad_or_measured():
    ref = _reference(amp_deg=15.0, home_knee=math.radians(60.0))  # knee reaches 75 deg
    assert pg.LIMIT_MARGIN_CAD_DEG == pg.LIMIT_MARGIN_MEASURED_DEG == 10.0
    assert pg.check_limit_margin(_inputs(ref, limit_deg=90.0)).status == pg.WARN  # 15 deg from a CAD limit: trains, warns until measured
    assert pg.check_limit_margin(_inputs(ref, limit_deg=80.0)).status == pg.FAIL  # 5 deg from a CAD limit
    measured = {"joint_limits_deg": {j: [-90.0, 90.0] for j in LEGS}}
    assert pg.check_limit_margin(_inputs(ref, facts=measured)).status == pg.PASS  # 15 deg from a measured one
    measured["joint_limits_deg"]["left_knee"] = [-90.0, 80.0]  # the real stop is earlier than CAD
    r = pg.check_limit_margin(_inputs(ref, facts=measured))
    assert r.status == pg.FAIL and "left_knee 5.0 deg from its measured limit" in r.detail


def test_home_mismatch_with_deploy_constants_fails():
    inp = _inputs()
    inp.deploy_constants = copy.deepcopy(inp.deploy_constants)
    inp.deploy_constants["home_rad"][3] += 0.1
    assert pg.check_home(inp).status == pg.FAIL


def test_delay_outside_edge_and_inside():
    facts = {"command_delay_ms": {"value": 40}}
    assert pg.check_command_delay(_inputs(facts=facts, sim_delay_ms=(15.0, 30.0))).status == pg.FAIL
    assert pg.check_command_delay(_inputs(facts=facts, sim_delay_ms=(20.0, 40.0))).status == pg.WARN
    assert pg.check_command_delay(_inputs(facts=facts, sim_delay_ms=(20.0, 60.0))).status == pg.PASS


def test_a_crashing_check_counts_as_failed():
    inp = _inputs()
    inp.reference = {}
    results = pg.run_gate(inp)
    assert not pg.passed(results)
    assert any("crashed" in r.detail for r in results)


ARM_A = "Mjlab-Velocity-Flat-Backlash-MicroDuck-NoBatt"


def test_gated_tasks():
    assert pg.gated_robot("Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-NoBatt-LightDR") == "nobatt"
    # the reference-free walk on the no-battery robot is gated too
    assert pg.gated_robot(ARM_A) == "nobatt" and pg.gated_robot(ARM_A + "-LightDR") == "nobatt"
    # 2026-12-20: the robot regression gates ANY training run, stand and get-up included
    assert pg.gated_robot("Mjlab-GetUp-Flat-Backlash-MicroDuck-NoBatt") == "nobatt"
    assert pg.gated_robot("Mjlab-Stand-Flat-Backlash-MicroDuck-NoBatt-LightDR") == "nobatt"
    assert pg.gated_robot("Mjlab-Some-Other-Robot") is None


def test_model_checks_for_every_nobatt_walk_reference_checks_only_for_phase():
    names = lambda checks: [c.__name__.removeprefix("check_") for c in checks]  # noqa: E731
    assert names(pg.MODEL_CHECKS) == ["robot_regression", "mass", "command_delay", "firmware_gain"]
    assert names(pg.REFERENCE_CHECKS) == ["joint_speed", "target_speed", "limit_margin", "cadence", "home"]
    assert pg.checks_for_task(ARM_A) == pg.MODEL_CHECKS == pg.checks_for_task(ARM_A + "-LightDR")
    assert pg.checks_for_task("Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-NoBatt") == pg.CHECKS
    assert pg.checks_for_task("Mjlab-Stand-Flat-Backlash-MicroDuck-NoBatt") == pg.MODEL_CHECKS
    assert pg.checks_for_task("Mjlab-GetUp-Flat-MicroDuck-NoBatt") == pg.MODEL_CHECKS
    assert pg.checks_for_task("Mjlab-Some-Other-Robot") == ()


def test_every_registered_nobatt_walk_task_is_gated():
    import mjlab_microduck.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks

    walks = [t for t in list_tasks() if t.startswith("Mjlab-Velocity-") and "NoBatt" in t]
    assert ARM_A in walks and len(walks) >= 4
    for t in walks:
        assert pg.gated_robot(t) == "nobatt", t
        assert set(pg.MODEL_CHECKS) <= set(pg.checks_for_task(t)), t


def test_a_broken_reference_does_not_stop_the_model_checks():
    inp = pg.load_inputs("nobatt")
    inp.reference = {}
    results = pg.run_gate(inp, pg.MODEL_CHECKS)
    assert [r.check for r in results] == ["robot_regression", "mass", "command_delay", "firmware_gain"]
    assert not any("crashed" in r.detail for r in results), results


# --- the files in this repo -------------------------------------------------

def test_real_inputs_load_and_every_check_runs():
    results = pg.run_gate(pg.load_inputs("nobatt"))
    assert [r.check for r in results] == [c.__name__.removeprefix("check_") for c in pg.CHECKS]
    assert not any("crashed" in r.detail for r in results), pg.format_report("nobatt", results)


def test_robot_facts_all_have_a_source():
    facts = pg.load_inputs("nobatt").facts
    assert set(facts["joint_limits_deg"]) - {"_doc"} == set(LEGS)
    for key, entry in facts.items():
        if isinstance(entry, dict) and key not in ("joint_limits_deg", "joint_limits_status", "constants"):
            assert entry.get("source"), f"{key}: a fact without a source is a guess"


# --- the train hook ----------------------------------------------------------

TASK = "Mjlab-Velocity-Flat-Backlash-MicroDuck-Phase-NoBatt-LightDR"


def _blocked(monkeypatch):
    bad = [pg.Result("cadence", pg.FAIL, "too fast", "slow down")]
    monkeypatch.setattr(pg, "load_inputs", lambda robot: robot)
    monkeypatch.setattr(pg, "run_gate", lambda inp, checks=None: bad)


def test_train_is_refused_when_the_gate_fails(monkeypatch, capsys):
    _blocked(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["train", TASK, "--env.scene.num-envs", "64"])
    with pytest.raises(SystemExit) as exc:
        pg.maybe_run_pretrain_gate()
    assert exc.value.code == 1
    assert "Training refused" in capsys.readouterr().err


def test_reference_free_nobatt_train_runs_only_the_model_checks(monkeypatch, capsys):
    seen = {}

    def fake(inp, checks=None):
        seen["checks"] = checks
        return [pg.Result("flat_soles", pg.FAIL, "edge", "")]

    monkeypatch.setattr(pg, "load_inputs", lambda robot: robot)
    monkeypatch.setattr(pg, "run_gate", fake)
    monkeypatch.setattr(sys, "argv", ["train", ARM_A, "--env.scene.num-envs", "64"])
    with pytest.raises(SystemExit) as exc:
        pg.maybe_run_pretrain_gate()
    assert exc.value.code == 1 and seen["checks"] == pg.MODEL_CHECKS
    err = capsys.readouterr().err
    assert "Training refused" in err and "reference checks do not apply" in err


def test_skip_flag_trains_anyway_and_is_consumed(monkeypatch, capsys):
    _blocked(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["train", TASK, pg.SKIP_FLAG])
    pg.maybe_run_pretrain_gate()
    assert sys.argv == ["train", TASK]
    assert "TRAINING ANYWAY" in capsys.readouterr().err


def test_skip_flag_is_forwarded_to_hf_jobs(monkeypatch):
    _blocked(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["train", TASK, pg.SKIP_FLAG, "--hf-jobs"])
    pg.maybe_run_pretrain_gate()
    assert pg.SKIP_FLAG in sys.argv


def test_other_tasks_and_other_commands_are_untouched(monkeypatch):
    monkeypatch.setattr(pg, "load_inputs", lambda robot: pytest.fail("gate ran"))
    monkeypatch.setattr(sys, "argv", ["train", "Mjlab-Some-Other-Robot"])
    pg.maybe_run_pretrain_gate()
    monkeypatch.setattr(sys, "argv", ["play", TASK])
    pg.maybe_run_pretrain_gate()

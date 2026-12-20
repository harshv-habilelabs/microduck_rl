"""Pre-training gate: refuse to train a walk the real robot cannot do.

Why this exists (2026-12-20). The phase-walk reference was baked with a 0.35 s
cycle that asks the knee for more speed than the ST3215-HS has, runs it 3 deg
from its limit, and was trained on a model whose soles touch the floor along an
edge. Every one of those was visible in files in this repo before a single GPU
hour was spent; nothing compared them with the servo, the original Microduck or
the real robot. Tests asked "does it fall, does it track speed", and a gait the
hardware cannot follow passes both in simulation.

So the comparison is code now. Each check answers one question with a number
from the files that will actually be trained, against a number from the real
hardware (robot/robot_facts_<robot>.json: measurements only) or the original
robot:

    joint_speed      can the servo follow the reference at half its top speed?
    target_speed     are the position targets themselves trackable at all?
    limit_margin     does the gait stay clear of the joint limits (measured ones)?
    cadence          is the step rate no faster than the original Microduck's?
    home             do reference, deploy constants and model agree on HOME?
    flat_soles       does the model stand on its soles, not on an edge?
    mass             does the model weigh what the robot weighs?
    command_delay    does the sim's delay range cover the measured delay?
    firmware_gain    (warning) is the robot's servo gain the one the sim trains?

FAIL blocks training. WARN never blocks. `train <walk task>` runs the gate
before anything else (tasks/__init__.py); `--skip-pretrain-gate` overrides it,
loudly. Which checks a task must pass (checks_for_task):

    -Phase tasks (imitate the baked reference)     all of them
    NoBatt velocity tasks (no reference gait)      the model checks: flat_soles,
                                                   mass, command_delay, firmware_gain

By hand:

    uv run python scripts/pretrain_gate.py                # the no-battery robot, every check
    uv run python scripts/pretrain_gate.py --robot battery
    uv run python scripts/pretrain_gate.py --task Mjlab-Velocity-Flat-Backlash-MicroDuck-NoBatt

Torch-free. Only the model checks (flat_soles, mass) import mujoco.
"""

from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_PKG = Path(__file__).resolve().parent
_ROBOT_DIR = _PKG / "robot" / "microduck"
_REPO = _PKG.parents[1]

JOINTS = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
)

# ---------------------------------------------------------------------------
# Thresholds. Each one says where it comes from; change the source, not the
# number.
# ---------------------------------------------------------------------------

#: The reference may use at most this share of the servo's no-load speed.
#: A stock-recipe policy on the original robot peaks at 7.0-8.5 rad/s on the knee
#: (scripts/infer_policy.py, cmd 0.3 / 0.5 m/s, measured 2026-12-20) against an
#: XL330-M288 no-load speed of ~20 rad/s: 35-43 %. No-load speed is with zero
#: torque; a leg carrying the robot has none of that speed to spare.
SPEED_FRACTION = 0.5

#: Position targets may move faster than the joint (a P controller leads), but a
#: target that outruns the servo's no-load speed asks for an error that can only
#: grow. Above this share the reference is not a motion, it is a saturation.
TARGET_SPEED_FRACTION = 1.0

#: Clearance from a MEASURED joint limit: covers the P32 overshoot seen on the
#: robot (targets up to 11 deg/tick, Dec 19) with the backlash on top.
LIMIT_MARGIN_MEASURED_DEG = 10.0
#: Clearance from a limit that only exists in CAD. The same as a measured one
#: (2026-12-20): the printed parts are exactly the CAD, and 20 deg left ~2 mm of
#: foot lift on the backward knee (27.6 deg of room at HOME), which forbids every
#: walk. This gates TRAINING only: DEPLOYMENT still needs the motors-off limit
#: test and measured joint_limits_deg (the check warns until they are filled).
LIMIT_MARGIN_CAD_DEG = 10.0

#: Gait period (one left + right cycle). The original walks a 0.45-0.50 s cycle
#: (same measurement as SPEED_FRACTION); this robot's legs are 1.30x longer
#: (servo_specs.LEG_LENGTH_RATIO), which makes the natural cadence slower, never
#: faster. Above 0.9 s a 15 cm biped is no longer walking dynamically.
PERIOD_MIN_S = 0.45
PERIOD_MAX_S = 0.90

#: Within this height of the lowest sole point, the contact patch must span this
#: share of the sole in both directions. An edge contact spans ~2 % sideways.
SOLE_BAND_M = 0.0005
SOLE_SPAN_FRACTION = 0.5

MASS_TOLERANCE = 0.05          # servo_specs.MEASURED_MASS_TOLERANCE
DELAY_EDGE_MS = 5.0            # measured delay this close to the range edge: warn
HOME_TOL_RAD = 2e-4            # JSON rounding of HOME

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


@dataclass
class Result:
    check: str
    status: str
    detail: str
    fix: str = ""


class GateInputs:
    """Everything the gate reads, loaded once. Tests build one from dicts."""

    def __init__(self, robot: str, reference: dict, limits_rad: dict[str, tuple[float, float]],
                 facts: dict | None, deploy_constants: dict | None, scene: Path | None,
                 sim_delay_ms: tuple[float, float] | None, sim_kp_fw: float | None,
                 servo_speed_rad_s: float, home: list[float] | None = None):
        self.robot = robot
        self.reference = reference
        self.limits_rad = limits_rad
        self.facts = facts
        self.deploy_constants = deploy_constants
        self.scene = scene
        self.sim_delay_ms = sim_delay_ms
        self.sim_kp_fw = sim_kp_fw
        self.servo_speed_rad_s = servo_speed_rad_s
        # HOME for the model checks (14 joints, rad). Default: the reference table's.
        self.home = home if home is not None else (reference or {}).get("home")


def _fact(facts: dict | None, key: str, field: str = "value"):
    if not facts or not isinstance(facts.get(key), dict):
        return None
    return facts[key].get(field)


_JOINT_TAG = re.compile(r"<joint\b[^>]*>")
_ATTR = re.compile(r'(\w+)="([^"]*)"')


def mjcf_joint_limits(robot_xml: Path) -> dict[str, tuple[float, float]]:
    """Joint ranges straight from the MJCF that is trained (radians).

    Read with a regex, not an XML parser: the generated files carry a header
    comment that strict parsers reject, and MuJoCo is not needed for this."""
    out = {}
    for tag in _JOINT_TAG.findall(Path(robot_xml).read_text()):
        attr = dict(_ATTR.findall(tag))
        if attr.get("name") in JOINTS and "range" in attr:
            lo, hi = (float(x) for x in attr["range"].split())
            out[attr["name"]] = (lo, hi)
    missing = [j for j in JOINTS if j not in out]
    if missing:
        raise ValueError(f"{robot_xml}: no range for {missing}")
    return out


def load_inputs(robot: str = "nobatt") -> GateInputs:
    from mjlab_microduck.phase_walk.reference import REFERENCE_PATHS
    from mjlab_microduck.robot import servo_specs

    suffix = "_nobatt" if robot == "nobatt" else ""
    try:
        reference = json.loads(Path(REFERENCE_PATHS[robot]).read_text())
    except (OSError, ValueError):  # the model checks must still run; the reference checks then crash = FAIL
        reference = {}
    limits = mjcf_joint_limits(_ROBOT_DIR / f"robot_walk{suffix}.xml")
    facts_path = _PKG / "robot" / f"robot_facts_{robot}.json"
    facts = json.loads(facts_path.read_text()) if facts_path.exists() else None
    dc_path = _REPO / "deploy" / f"policy_constants{suffix}.json"
    deploy = json.loads(dc_path.read_text()) if dc_path.exists() else None
    scene = _ROBOT_DIR / f"scene_walk{suffix}.xml"

    sim_delay = sim_kp = None
    try:  # motors/__init__.py pulls in mjlab (torch); the gate must still run without it
        from mjlab_microduck import motors
        physics_dt_ms = 5.0  # the delay lags are counted in 5 ms physics steps (servo_specs: "4-10 steps, 20-50 ms")
        sim_delay = (motors.DELAY_MIN_LAG * physics_dt_ms, motors.DELAY_MAX_LAG * physics_dt_ms)
        sim_kp = float(motors.ST3215_KP_FW)
    except Exception:  # noqa: BLE001
        if deploy:
            sim_delay = tuple(deploy.get("sim_command_delay_ms") or ()) or None
            sim_kp = (deploy.get("servo_kp_fw") or {}).get("st3215")

    speed = _fact(facts, "st3215_no_load_speed_rad_s") or servo_specs.ST3215_HS.max_speed_rad_s
    home = reference.get("home") or (deploy or {}).get("home_rad")
    return GateInputs(robot, reference, limits, facts, deploy, scene if scene.exists() else None,
                      sim_delay, sim_kp, float(speed), home=home)


# ---------------------------------------------------------------------------
# Reference-gait checks (pure numpy)
# ---------------------------------------------------------------------------

def _peak_speed(table: np.ndarray, period: float) -> np.ndarray:
    """Peak |d/dt| per joint of a periodic phase-binned table [S, K, J] (central difference)."""
    k = table.shape[1]
    v = (np.roll(table, -1, axis=1) - np.roll(table, 1, axis=1)) / (2.0 * period / k)
    return np.abs(v).max(axis=(0, 1))


def check_joint_speed(inp: GateInputs) -> Result:
    ref = inp.reference
    names = ref["leg_joint_order"]
    peak = _peak_speed(np.asarray(ref["joint_pos"], float), float(ref["gait_period_s"]))
    cap = SPEED_FRACTION * inp.servo_speed_rad_s
    worst = int(peak.argmax())
    detail = (f"fastest joint {names[worst]} {peak[worst]:.1f} rad/s = {100 * peak[worst] / inp.servo_speed_rad_s:.0f} % of the "
              f"servo's {inp.servo_speed_rad_s:.1f} rad/s; allowed {cap:.1f} rad/s ({100 * SPEED_FRACTION:.0f} %)")
    if peak[worst] <= cap:
        return Result("joint_speed", PASS, detail)
    over = [f"{n} {p:.1f}" for n, p in zip(names, peak) if p > cap]
    return Result("joint_speed", FAIL, detail + "; over: " + ", ".join(over),
                  f"slow the gait: period x{peak[worst] / cap:.2f} at this stride, or shorten the stride")


def check_target_speed(inp: GateInputs) -> Result:
    ref = inp.reference
    names = ref["leg_joint_order"]
    peak = _peak_speed(np.asarray(ref["action"], float), float(ref["gait_period_s"]))
    cap = TARGET_SPEED_FRACTION * inp.servo_speed_rad_s
    worst = int(peak.argmax())
    detail = f"fastest target {names[worst]} {peak[worst]:.1f} rad/s; servo top speed {inp.servo_speed_rad_s:.1f} rad/s"
    if peak[worst] <= cap:
        return Result("target_speed", PASS, detail)
    return Result("target_speed", FAIL, detail,
                  "the reference targets outrun the servo: re-bake from a gait whose targets it can follow")


def check_limit_margin(inp: GateInputs) -> Result:
    ref = inp.reference
    names = ref["leg_joint_order"]
    home = np.asarray(ref["home"], float)
    both = np.concatenate([np.asarray(ref["action"], float), np.asarray(ref["joint_pos"], float)], axis=0)
    measured = (inp.facts or {}).get("joint_limits_deg", {})
    bad, tight, unmeasured = [], None, []
    for j, name in enumerate(names):
        h = home[JOINTS.index(name)]
        lo_use, hi_use = math.degrees(h + both[:, :, j].min()), math.degrees(h + both[:, :, j].max())
        m = measured.get(name)
        if m:
            lo, hi, need, kind = float(m[0]), float(m[1]), LIMIT_MARGIN_MEASURED_DEG, "measured"
        else:
            lo, hi = (math.degrees(x) for x in inp.limits_rad[name])
            need, kind = LIMIT_MARGIN_CAD_DEG, "CAD"
            unmeasured.append(name)
        margin = min(lo_use - lo, hi - hi_use)
        if tight is None or margin < tight[1]:
            tight = (name, margin, kind)
        if margin < need:
            bad.append(f"{name} {margin:.1f} deg from its {kind} limit (needs {need:.0f})")
    detail = f"tightest: {tight[0]} {tight[1]:.1f} deg from its {tight[2]} limit"
    if bad:
        return Result("limit_margin", FAIL, detail + "; " + "; ".join(bad),
                      "run the motors-off limit test and fill joint_limits_deg, and/or move HOME or shrink the swing")
    if unmeasured:
        return Result("limit_margin", WARN, detail + f"; {len(unmeasured)} leg joint limits are CAD-only",
                      "before deployment: run the motors-off limit test and fill joint_limits_deg")
    return Result("limit_margin", PASS, detail)


def check_cadence(inp: GateInputs) -> Result:
    t = float(inp.reference["gait_period_s"])
    detail = (f"gait cycle {t:.2f} s = {2 / t:.1f} steps/s; allowed {PERIOD_MIN_S:.2f}-{PERIOD_MAX_S:.2f} s "
              f"(original Microduck: 0.45-0.50 s on shorter legs)")
    if PERIOD_MIN_S <= t <= PERIOD_MAX_S:
        return Result("cadence", PASS, detail)
    return Result("cadence", FAIL, detail, "re-bake the reference with a gait period inside the range (0.50 s walks on the no-battery robot; 0.60 s does not)")


def check_home(inp: GateInputs) -> Result:
    home = np.asarray(inp.reference["home"], float)
    problems = []
    for name, h in zip(JOINTS, home):
        lo, hi = inp.limits_rad.get(name, (-math.inf, math.inf))
        if not lo <= h <= hi:
            problems.append(f"{name} HOME {math.degrees(h):.1f} deg is outside the model's range")
    if inp.deploy_constants is None:
        problems.append("no deploy constants file for this robot")
    else:
        d = np.asarray(inp.deploy_constants["home_rad"], float)
        diff = np.abs(d - home)
        if diff.max() > HOME_TOL_RAD:
            j = int(diff.argmax())
            problems.append(f"deploy constants HOME differs from the reference HOME ({JOINTS[j]}: "
                            f"{math.degrees(d[j]):.1f} vs {math.degrees(home[j]):.1f} deg)")
        t_ref, t_dep = float(inp.reference["gait_period_s"]), inp.deploy_constants.get("gait_period_s")
        if t_dep is not None and abs(float(t_dep) - t_ref) > 1e-9:
            problems.append(f"deploy constants gait period {t_dep} s differs from the reference {t_ref} s")
    if problems:
        return Result("home", FAIL, "; ".join(problems), "regenerate: deploy/make_constants.py and scripts/bake_phase_reference.py")
    return Result("home", PASS, "reference, deploy constants and model agree on HOME and gait period")


# ---------------------------------------------------------------------------
# Model-vs-robot checks
# ---------------------------------------------------------------------------

def sole_contact_spans(scene: Path, home: np.ndarray) -> dict[str, tuple[float, float]]:
    """{foot geom: (x share, y share)} of the sole that lies within SOLE_BAND_M of its
    lowest point, robot upright at HOME. A flat sole gives ~(1, 1); an edge ~(0.5, 0.02)."""
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    for name, h in zip(JOINTS, home):
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        d.qpos[m.jnt_qposadr[j]] = h
    mujoco.mj_forward(m, d)
    out = {}
    for g in range(m.ngeom):
        name = m.geom(g).name
        mid = m.geom_dataid[g]
        if not name.endswith("foot_collision") or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or mid < 0:
            if name.endswith("foot_collision") and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                out[name] = (1.0, 1.0)  # a box sole is flat by construction
            continue
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        w = d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T
        z = w[:, 2] - w[:, 2].min()
        sole, patch = w[z < 0.004], w[z < SOLE_BAND_M]  # the whole sole plate vs what touches
        out[name] = (float(np.ptp(patch[:, 0]) / np.ptp(sole[:, 0])), float(np.ptp(patch[:, 1]) / np.ptp(sole[:, 1])))
    return out


def model_mass_kg(scene: Path) -> float:
    import mujoco

    return float(mujoco.MjModel.from_xml_path(str(scene)).body_mass.sum())


def check_flat_soles(inp: GateInputs) -> Result:
    if inp.scene is None:
        return Result("flat_soles", FAIL, "no walk scene for this robot", "")
    if inp.home is None:
        return Result("flat_soles", FAIL, "no HOME to pose the model at", "")
    spans = sole_contact_spans(inp.scene, np.asarray(inp.home, float))
    if not spans:
        return Result("flat_soles", FAIL, "no *foot_collision geom found in the model", "")
    worst = min(spans.items(), key=lambda kv: min(kv[1]))
    sx, sy = worst[1]
    detail = (f"{worst[0]}: the lowest {SOLE_BAND_M * 1e3:.1f} mm spans {100 * sx:.0f} % of the sole's length and "
              f"{100 * sy:.0f} % of its width; needs {100 * SOLE_SPAN_FRACTION:.0f} % of both")
    tip = (inp.facts or {}).get("tip_over_deg") or {}
    if tip.get("back") is not None:
        detail += f" (the real robot stands flat and tips at ~{tip['back']} deg back / ~{tip.get('forward')} deg forward)"
    if min(sx, sy) >= SOLE_SPAN_FRACTION:
        return Result("flat_soles", PASS, detail)
    return Result("flat_soles", FAIL, detail + ": the model stands on an edge",
                  "fix the sole in the CAD-to-sim generator so the collision is flat at HOME, then regenerate")


def check_mass(inp: GateInputs) -> Result:
    measured = _fact(inp.facts, "mass_g")
    if measured is None or inp.scene is None:
        return Result("mass", WARN, "no measured mass in the robot facts file", "weigh the robot and record it")
    sim = model_mass_kg(inp.scene) * 1000.0
    err = abs(sim - measured) / measured
    detail = f"model {sim:.0f} g, robot {measured:.0f} g ({100 * err:.1f} % apart; allowed {100 * MASS_TOLERANCE:.0f} %)"
    return Result("mass", PASS if err <= MASS_TOLERANCE else FAIL, detail,
                  "" if err <= MASS_TOLERANCE else "refit the model's mass to the weighed robot")


def check_command_delay(inp: GateInputs) -> Result:
    measured = _fact(inp.facts, "command_delay_ms")
    if measured is None or inp.sim_delay_ms is None:
        return Result("command_delay", WARN, "no measured delay, or the sim's delay range could not be read", "")
    lo, hi = inp.sim_delay_ms
    detail = f"robot ~{measured:.0f} ms; sim randomises {lo:.0f}-{hi:.0f} ms"
    if not lo <= measured <= hi:
        return Result("command_delay", FAIL, detail, "widen motors.DELAY_MIN_LAG / DELAY_MAX_LAG to bracket the measured delay")
    if min(measured - lo, hi - measured) < DELAY_EDGE_MS:
        return Result("command_delay", WARN, detail + ": the measured value sits on the edge of the range",
                      f"raise the top of the sim range to ~{measured + 10:.0f} ms so the real delay is inside, not at the limit")
    return Result("command_delay", PASS, detail)


def check_firmware_gain(inp: GateInputs) -> Result:
    on_robot = _fact(inp.facts, "st3215_kp_fw_on_robot")
    if on_robot is None or inp.sim_kp_fw is None:
        return Result("firmware_gain", WARN, "robot gain not recorded, or the sim gain could not be read", "")
    detail = f"sim trains P = {inp.sim_kp_fw:.0f}; robot was last set to P = {on_robot:.0f}"
    if abs(on_robot - inp.sim_kp_fw) < 0.5:
        return Result("firmware_gain", PASS, detail)
    return Result("firmware_gain", WARN, detail,
                  f"the leg servos power up at P = 32; harness --set-kp writes the trained P for that run only (not saved). "
                  f"Deploy this policy with P = {inp.sim_kp_fw:.0f} on the leg servos, then update the facts file")


#: Compare the baked reference gait with the hardware: only for tasks that imitate it.
REFERENCE_CHECKS = (check_joint_speed, check_target_speed, check_limit_margin, check_cadence, check_home)
#: Compare the model that is trained with the measured robot: every walk task.
MODEL_CHECKS = (check_flat_soles, check_mass, check_command_delay, check_firmware_gain)
CHECKS = REFERENCE_CHECKS + MODEL_CHECKS


def run_gate(inp: GateInputs, checks=None) -> list[Result]:
    out = []
    for check in (CHECKS if checks is None else checks):
        try:
            out.append(check(inp))
        except Exception as exc:  # a check that cannot run has not passed
            out.append(Result(check.__name__.removeprefix("check_"), FAIL, f"check crashed: {type(exc).__name__}: {exc}", ""))
    return out


def passed(results: list[Result]) -> bool:
    return all(r.status != FAIL for r in results)


def format_report(robot: str, results: list[Result], task_id: str | None = None) -> str:
    lines = [f"Pre-training gate, robot '{robot}'" + (f", task {task_id}" if task_id else ""), ""]
    if len(results) < len(CHECKS):
        lines += ["  (no reference gait in this task: the reference checks do not apply)", ""]
    for r in results:
        lines.append(f"  [{r.status}] {r.check:<14} {r.detail}")
        if r.fix and r.status != PASS:
            lines.append(f"  {'':<21} -> {r.fix}")
    n_fail = sum(r.status == FAIL for r in results)
    n_warn = sum(r.status == WARN for r in results)
    lines += ["", f"  {'BLOCKED' if n_fail else 'CLEAR TO TRAIN'}: {n_fail} failed, {n_warn} warnings, "
                  f"{len(results) - n_fail - n_warn} passed"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# `train` hook (called from tasks/__init__.py, same route as --hf-jobs)
# ---------------------------------------------------------------------------

SKIP_FLAG = "--skip-pretrain-gate"


def gated_robot(task_id: str) -> str | None:
    """Which robot's gate a task must pass; None = the task is not gated.

    Gated: every phase-walk task (they imitate the baked reference) and every
    NoBatt velocity (walk) task, with or without a reference gait. Not gated:
    get-up and the other tasks, and the battery robot's reference-free velocity
    tasks (that robot no longer exists; there is nothing measured to compare with)."""
    if not task_id.startswith("Mjlab-Velocity-"):
        return None
    if "-Phase" in task_id:
        return "nobatt" if "NoBatt" in task_id else "battery"
    return "nobatt" if "NoBatt" in task_id else None


def checks_for_task(task_id: str):
    """The checks a gated task must pass: the model checks always, the reference
    checks only when the task imitates the reference (-Phase)."""
    if gated_robot(task_id) is None:
        return ()
    return CHECKS if "-Phase" in task_id else MODEL_CHECKS


def maybe_run_pretrain_gate() -> None:
    """On `train <gated walk task>`: run the gate and exit 1 if it fails. No-op otherwise."""
    from mjlab_microduck.train_hook import _invoked_as_train

    if not _invoked_as_train():
        return
    args = sys.argv[1:]
    skip = SKIP_FLAG in args
    if skip and "--hf-jobs" not in args:
        # A `--hf-jobs` submission forwards the flag: the job's own `train` consumes it.
        sys.argv[1:] = [a for a in args if a != SKIP_FLAG]
    task_id = next((a for a in args if gated_robot(a)), None)
    if task_id is None:
        return
    robot = gated_robot(task_id)
    results = run_gate(load_inputs(robot), checks_for_task(task_id))
    print(format_report(robot, results, task_id), file=sys.stderr, flush=True)
    if passed(results):
        return
    if skip:
        print(f"\n  {SKIP_FLAG} given: TRAINING ANYWAY on inputs the gate rejected. "
              "A policy from this run is not expected to work on the robot.\n", file=sys.stderr, flush=True)
        return
    print(f"\n  Training refused. Fix the failed checks, or pass {SKIP_FLAG} for a sim-only experiment.\n",
          file=sys.stderr, flush=True)
    sys.exit(1)


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--robot", default="nobatt", choices=("nobatt", "battery"))
    p.add_argument("--task", help="a task id: run the checks `train` would run for it (overrides --robot)")
    p.add_argument("--json", action="store_true", help="machine-readable results")
    a = p.parse_args(argv)
    robot, checks = a.robot, None
    if a.task:
        robot, checks = gated_robot(a.task), checks_for_task(a.task)
        if robot is None:
            print(f"{a.task} is not a gated task")
            return 0
    results = run_gate(load_inputs(robot), checks)
    if a.json:
        print(json.dumps([r.__dict__ for r in results], indent=2))
    else:
        print(format_report(robot, results, a.task))
    return 0 if passed(results) else 1


if __name__ == "__main__":
    sys.exit(main())

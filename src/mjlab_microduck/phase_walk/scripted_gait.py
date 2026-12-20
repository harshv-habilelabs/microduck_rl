"""Scripted 28-parameter gait family (leg IK + sway + optional balance feedback).

Provenance: written 2026-12 as a scratch tool (`scratchpad/gait/gait.py`) and used by
the run-3/run-4 reward audits (docs/run4_recipe.md). Copied here unchanged in
behaviour because the phase-walk reference (docs/phase_walk.md) is baked from it by
`scripts/bake_phase_reference.py`. Parameter sets live in `data/gait_params_*.json`.

Joint order of every 14-vector is the canonical servo order: 0-4 left leg
(hip_yaw, hip_roll, hip_pitch, knee, ankle), 5-8 neck/head, 9-13 right leg.

Knee branch (2026-12-18): BACKWARD (bird-style) knees, the branch HOME uses
(microduck_constants: knee point behind the hip-ankle line). Until then the IK
kept the knee-forward branch of the old knee-0 HOME. The IK is solved about
HOME: (dx, dz) = (0, 0) gives zero offsets. The backward knee has little travel
past HOME (left knee upper limit 1.553 rad vs HOME 1.0716), so the IK never
shortens the leg past the knee upper limit minus KNEE_MARGIN (a deeper foot lift
is cut off there) and walk_E's 30 mm lift / 9.5 mm crouch do not fit: the
backward-knee parameter set is data/gait_params_walk_E_bk.json (walk_E's timing and
stride, the rest re-searched; provenance in the file).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"
ROBOT_XML = Path(__file__).resolve().parents[1] / "robot" / "microduck" / "scene_walk_nobatt.xml"
KNEE_MARGIN = 0.05  # rad: the IK keeps the knee this far inside its upper (backward-bend) limit

# name, lower bound, upper bound (the CEM search box)
PARAMS = [
    ("f", 1.2, 3.6), ("ds", 0.2, 0.55), ("Ar", -0.25, 0.25), ("pr", -np.pi, np.pi), ("sq", 0.1, 3.0),
    ("h", 0.0, 0.055), ("lp", 0.4, 2.0), ("crouch", 0.0, 0.022), ("splay", -0.12, 0.12), ("x0", -0.025, 0.025),
    ("S", -0.06, 0.06), ("push", 0.0, 0.012), ("d", -0.008, 0.008), ("pd", -np.pi, np.pi),
    ("eroll", -0.2, 0.2), ("lean", -0.15, 0.2), ("fp", -0.3, 0.3), ("xph", -0.25, 0.25),
    ("yaw", -0.2, 0.2), ("neck", -0.3, 0.3),
    ("kr", -1.0, 1.0), ("krd", -0.15, 0.15), ("kp", -1.0, 1.0), ("kpd", -0.15, 0.15),
    ("ka", -1.0, 1.0), ("kad", -0.15, 0.15), ("kl", -0.05, 0.05), ("kld", -0.006, 0.006),
]
NAMES = [p[0] for p in PARAMS]
FEEDBACK = ["kr", "krd", "kp", "kpd", "ka", "kad", "kl", "kld"]


def load_params(name: str) -> dict:
    """Load `data/gait_params_<name>.json` -> parameter dict."""
    return dict(json.loads((DATA_DIR / f"gait_params_{name}.json").read_text())["params"])


def without_feedback(p: dict) -> dict:
    q = dict(p)
    for k in FEEDBACK:
        q[k] = 0.0
    return q


class ScriptedGait:
    """`targets(params, t, feedback)` -> 14 joint position targets (rad, absolute).

    Sagittal 2-link leg IK (thigh l1, shank l2) on the BACKWARD-knee branch: the
    knee point stays behind the hip-ankle line, bend g = shank angle - thigh angle
    >= 0 (left knee joint = straight + g).
    """

    def __init__(self, home: np.ndarray, t1: np.ndarray, t2: np.ndarray, bend_max: float | None = None):
        # t1 = hip_pitch->knee, t2 = knee->ankle, both (x, z) of the left leg at HOME.
        # bend_max: largest backward bend g the IK may use (rad); None = no cap.
        self.home = np.asarray(home, float).copy()
        self.t1, self.t2 = np.asarray(t1, float), np.asarray(t2, float)
        self.l1, self.l2 = np.linalg.norm(self.t1), np.linalg.norm(self.t2)
        self.p10, self.p20 = self._psi(self.t1), self._psi(self.t2)
        self.bend0 = self.p20 - self.p10  # backward bend at HOME
        assert self.bend0 > 0, "HOME knee is not bent backward: this IK is the backward-knee branch"
        self.bend_max = bend_max
        self.r_min = 0.045 if bend_max is None else max(0.045, self._reach(bend_max))
        self.r_max = self.l1 + self.l2 - 2e-5

    def _reach(self, bend):
        """Hip-ankle distance at backward bend `bend`."""
        return float(np.sqrt(self.l1**2 + self.l2**2 + 2 * self.l1 * self.l2 * np.cos(bend)))

    @staticmethod
    def _psi(v):
        return np.arctan2(v[0], -v[1])

    @classmethod
    def from_model(cls, home: np.ndarray, xml: str | Path = ROBOT_XML, knee_margin: float = KNEE_MARGIN) -> "ScriptedGait":
        """Leg geometry and knee range measured off the CAD-built model at HOME
        (never hardcoded). The bend cap is the left knee's upper limit minus
        `knee_margin` (left knee positive = backward)."""
        import mujoco

        m = mujoco.MjModel.from_xml_path(str(xml))
        d = mujoco.MjData(m)
        names = [m.joint(j).name for j in range(m.njnt)
                 if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and not m.joint(j).name.startswith("passive_")]
        assert len(names) == len(home) == 14, names
        for n, q in zip(names, home):
            d.qpos[m.jnt_qposadr[m.joint(n).id]] = q
        mujoco.mj_forward(m, d)
        an = lambda n: d.xanchor[m.joint(n).id][[0, 2]].copy()  # noqa: E731
        g = cls(home, an("left_knee") - an("left_hip_pitch"), an("left_ankle") - an("left_knee"))
        knee_hi = float(m.jnt_range[m.joint("left_knee").id][1])
        straight = home[3] - g.bend0  # left knee joint angle with the leg straight
        return cls(home, g.t1, g.t2, bend_max=knee_hi - knee_margin - straight)

    def ik(self, dx, dz):
        """Ankle displaced by (dx, dz) from HOME in the trunk's sagittal plane ->
        (d(alpha), d(alpha+beta)): minus the change of thigh / shank angle."""
        p = self.t1 + self.t2 + np.array([dx, dz])
        r = np.linalg.norm(p)
        r2 = np.clip(r, self.r_min, self.r_max)
        p = p * r2 / r
        g = np.arccos(np.clip((r2 * r2 - self.l1**2 - self.l2**2) / (2 * self.l1 * self.l2), -1, 1))
        p1 = self._psi(p) - np.arctan2(self.l2 * np.sin(g), self.l1 + self.l2 * np.cos(g))  # thigh behind the line
        p2 = p1 + g  # shank ahead of the thigh: knee point behind the hip-ankle line
        return -(p1 - self.p10), -(p2 - self.p20)  # d(alpha), d(alpha+beta)

    def targets(self, p: dict, t: float, fb=(0.0, 0.0, 0.0, 0.0), phase: float | None = None, ramp: float | None = None):
        """fb = (roll, pitch, roll rate, pitch rate) of the trunk. `phase` overrides
        (f*t) % 1 and `ramp` overrides the 0.6 s start-up ramp (bake uses ramp=1)."""
        roll, pitch, wr, wp = fb
        if ramp is None:
            ramp = min(1.0, t / 0.6)
        ph = (p["f"] * t) % 1.0 if phase is None else phase % 1.0
        DEF = self.home
        out = DEF.copy()
        s = np.sin(2 * np.pi * ph + p["pr"])
        k = p["sq"]
        s = np.tanh(k * s) / np.tanh(k)
        common = ramp * p["Ar"] * s + p["kr"] * roll + p["krd"] * wr
        diffz = ramp * p["d"] * np.sin(2 * np.pi * ph + p["pd"]) + p["kl"] * roll + p["kld"] * wr
        bumps, xs = [], []
        for c in (0.25, 0.75):
            ds = p["ds"]
            u = ((ph - c + ds / 2) % 1.0) / ds
            b = np.sin(np.pi * u) ** (2 * p["lp"]) if u < 1 else 0.0
            v = ((ph + p["xph"] - c + ds / 2) % 1.0) / ds  # stride: swing forward, stance backward
            x = -0.5 * np.cos(np.pi * v) if v < 1 else 0.5 - ((v - 1) * ds / (1 - ds))
            bumps.append(b)
            xs.append(x)
        for leg in range(2):
            sgn = 1 if leg == 0 else -1
            b, bo = bumps[leg], bumps[1 - leg]
            dz = p["crouch"] + ramp * (p["h"] * b - p["push"] * bo) + sgn * diffz
            dx = p["x0"] + ramp * p["S"] * xs[leg]
            dal, dab = self.ik(dx, dz)
            fp = ramp * p["fp"] * b + p["ka"] * pitch + p["kad"] * wp
            lean = p["lean"] - (p["kp"] * pitch + p["kpd"] * wp)
            o = 0 if leg == 0 else 9
            hr = sgn * p["splay"] + common + sgn * ramp * p["eroll"] * b
            out[o + 0] = DEF[o + 0] + ramp * p["yaw"] * xs[leg]
            out[o + 1] = DEF[o + 1] + hr
            out[o + 2] = DEF[o + 2] + sgn * (dal - lean)
            out[o + 3] = DEF[o + 3] - sgn * (dab - dal)
            out[o + 4] = DEF[o + 4] - sgn * dab + sgn * fp
        out[5] += p["neck"]
        return out, bumps

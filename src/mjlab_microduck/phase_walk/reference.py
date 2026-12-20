"""Phase clock + reference-gait table for the phase-walk task (docs/phase_walk.md).

Torch-free on purpose: the training env (tasks/mdp.py), scripts/infer_policy.py
and a robot runtime all use the functions below, so there is ONE definition of
the phase rule.

The rule (everything a runtime must reproduce):

    phase(k)  = frac(phase0 + k * CONTROL_DT / GAIT_PERIOD_S)     k = policy tick, 0 at start
    walking   = max(|vx|, |vy|, |wz|) > ZERO_COMMAND_EPS          (the twist fed to the policy)
    phase_obs = [sin(2 pi phase), cos(2 pi phase)] if walking else [0, 0]

The clock is free-running: it advances every tick whether or not the robot is
commanded to walk, and is never re-synchronised to the command. phase0 is random
per episode in training; a runtime may start at 0.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

# One full left+right cycle: 0.50 s = 25 control ticks, 4 steps/s. THE gait period:
# the bake, the imitation reward, the velocity-averaging window (phase-walk cfg
# VEL_TAU_S) and deploy/make_constants.py all read this constant. It was 0.35 s
# until 2026-12-20: at that cadence the reference needed the knee at 99 % of the
# ST3215-HS's no-load speed (pretrain_gate.py). The original Microduck walks a
# 0.45-0.50 s cycle on legs 1.3x shorter.
GAIT_PERIOD_S = 0.50
CONTROL_DT = 0.02  # policy period (50 Hz)
ZERO_COMMAND_EPS = 1e-3  # twist components at or below this (abs) count as "stand"
REFERENCE_PATH = Path(__file__).resolve().parent / "data" / "phase_walk_reference.json"
# One table per robot: the tables store offsets from that robot's HOME (hip pitch and
# ankle differ between the battery and no-battery HOMEs), and each is baked on its own
# model. Every table records the absolute HOME it was baked about (`home`, 14 joints).
REFERENCE_PATHS = {
    "battery": REFERENCE_PATH,
    "nobatt": REFERENCE_PATH.with_name("phase_walk_reference_nobatt.json"),
}

# Canonical 14-servo order: left leg 0-4, neck/head 5-8, right leg 9-13.
LEG_IDS = (0, 1, 2, 3, 4, 9, 10, 11, 12, 13)
# Mirror of a 10-vector of leg offsets-from-HOME [left5, right5]: swap legs, negate
# every joint (yaw/roll axes flip; pitch joints use opposite-sign frames left/right).
# Same convention as tasks/symmetry.py (_JOINT_PERM / _JOINT_SIGN).
MIRROR_PERM = (5, 6, 7, 8, 9, 0, 1, 2, 3, 4)
MIRROR_SIGN = -1.0


def phase_at(tick, phase0=0.0, control_dt: float = CONTROL_DT, period: float = GAIT_PERIOD_S):
    """Phase in [0, 1) at policy tick `tick` (tick 0 = first inference)."""
    return np.mod(phase0 + np.asarray(tick, dtype=np.float64) * control_dt / period, 1.0)


def is_walking(twist) -> np.ndarray:
    """True where the commanded twist [..., 3] is not the zero ("stand") command."""
    return np.max(np.abs(np.asarray(twist, dtype=np.float64)), axis=-1) > ZERO_COMMAND_EPS


def phase_obs(twist, phase) -> np.ndarray:
    """The two extra actor inputs: [sin, cos] of the phase, or [0, 0] when standing."""
    phase = np.asarray(phase, dtype=np.float64)
    walking = is_walking(twist)
    out = np.stack([np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)], axis=-1)
    return (out * np.asarray(walking, dtype=np.float64)[..., None]).astype(np.float32)


def mirror_legs(x: np.ndarray) -> np.ndarray:
    """Left-right mirror of leg offsets [..., 10]."""
    return MIRROR_SIGN * np.asarray(x)[..., list(MIRROR_PERM)]


class PhaseReference:
    """Reference gait: for each tabulated forward speed, K phase bins of

    - joint_pos [S, K, 10]: leg joint positions, offsets from HOME, what the
      imitation reward compares the (encoder-view) joint angles with;
    - action    [S, K, 10]: leg position-target offsets from HOME that produce it
      (the open-loop replay; equals the policy action for those joints);
    - stance    [S, K, 2]:  1 = that foot (left, right) is on the ground.

    Bin k is phase k/K. Values are linearly interpolated over phase (periodic)
    and over commanded forward speed (clamped to the tabulated range).
    """

    def __init__(self, table: dict):
        self.meta = {k: v for k, v in table.items() if k not in ("joint_pos", "action", "stance")}
        self.home = np.asarray(table["home"], dtype=np.float64) if "home" in table else None  # absolute, 14 joints
        self.period = float(table["gait_period_s"])
        self.speeds = np.asarray(table["speeds"], dtype=np.float64)  # commanded vx per row
        self.joint_pos = np.asarray(table["joint_pos"], dtype=np.float64)
        self.action = np.asarray(table["action"], dtype=np.float64)
        self.stance = np.asarray(table["stance"], dtype=np.float64)
        self.num_bins = self.joint_pos.shape[1]
        assert self.joint_pos.shape == self.action.shape == (len(self.speeds), self.num_bins, 10)
        assert self.stance.shape == (len(self.speeds), self.num_bins, 2)
        assert np.all(np.diff(self.speeds) > 0)
        assert abs(self.period - GAIT_PERIOD_S) < 1e-9, "table baked for another gait period"

    def _weights(self, vx, phase):
        vx = np.clip(np.asarray(vx, dtype=np.float64), self.speeds[0], self.speeds[-1])
        hi = np.clip(np.searchsorted(self.speeds, vx, side="right"), 1, len(self.speeds) - 1)
        lo = hi - 1
        ws = (vx - self.speeds[lo]) / (self.speeds[hi] - self.speeds[lo])
        x = np.mod(np.asarray(phase, dtype=np.float64), 1.0) * self.num_bins
        k0 = np.floor(x).astype(int) % self.num_bins
        k1 = (k0 + 1) % self.num_bins
        wk = x - np.floor(x)
        return lo, hi, ws, k0, k1, wk

    def _lookup(self, arr, vx, phase):
        lo, hi, ws, k0, k1, wk = self._weights(vx, phase)
        ws, wk = ws[..., None], wk[..., None]
        a = arr[lo, k0] * (1 - wk) + arr[lo, k1] * wk
        b = arr[hi, k0] * (1 - wk) + arr[hi, k1] * wk
        return a * (1 - ws) + b * ws

    def lookup(self, twist, phase):
        """(joint_pos [..., 10], stance [..., 2] bool, action [..., 10]) for a commanded
        twist [..., 3] and phase [...]. Zero command -> HOME (zeros), both feet down."""
        twist = np.asarray(twist, dtype=np.float64)
        walking = is_walking(twist)[..., None]
        vx = twist[..., 0]
        q = self._lookup(self.joint_pos, vx, phase) * walking
        a = self._lookup(self.action, vx, phase) * walking
        st = (self._lookup(self.stance, vx, phase) >= 0.5) | ~walking
        return q, st, a

    def full_action(self, twist, phase) -> np.ndarray:
        """14-D policy action (offsets from HOME) replaying the reference; head joints 0."""
        _, _, a = self.lookup(twist, phase)
        out = np.zeros(a.shape[:-1] + (14,), dtype=np.float32)
        out[..., list(LEG_IDS)] = a
        return out


@lru_cache(maxsize=4)
def load_reference(robot: str | None = None) -> PhaseReference:
    """The table of `robot` (a REFERENCE_PATHS key, default "battery") or a file path."""
    path = REFERENCE_PATHS.get(robot or "battery", robot)
    return PhaseReference(json.loads(Path(path).read_text()))

"""EXPLORATION v0, 2026-12-28: ke, R, static gain, rate limit measured; speed term = measured table,
form not settled; friction and armature fitted with the law fixed.

The ST3215-HS position law as measured on this robot, for ``st3215hs.json`` (its 'firmware' block
holds every number used here). NOT the default model: it runs only when that file is selected
(the one ST3215 motor file since 2026-12-28, see ``motors/__init__.py``).

    e      = round(goal in counts) - round(position in counts)            (whole encoder counts)
    target = clip(gain_per_count * (P / p_ref) * sign(e) * max(|e| - dead_band_counts, 0), -1, 1) - kd(|w|) * (P / p_ref) * w
    duty follows target through a rate limit of duty_slew_per_s * (P / p_ref) per second, |duty| <= max_duty

error in encoder counts (4096 per rev), w = joint speed [rad/s], P = the servo's P register (``kp``).
The dead band of 1 count and the whole-count error are DECISION (2026-12-28): in 422 290 still rows of
char_20261220_144029 the duty register is exactly gain * (|e| - 1), no scatter, at P 32 and at P 16.

Choices made here that the measured law does not state (see MOTOR_V0.md):
  - the target is clipped to +-max_duty BEFORE the rate limit;
  - no current limit (``max_current`` is ignored): the law has none;
  - ``target_speed`` (the goal-speed register as a setpoint rate limit) is kept from FeetechActuator.
"""

from __future__ import annotations

import json
import math

from . import FeetechActuator

COUNTS_PER_RAD = 4096.0 / (2.0 * math.pi)


class FeetechV0Actuator(FeetechActuator):
    def __init__(self, fw: dict, kp: float):
        self.fw_gain = float(fw["gain_per_count"])
        self.fw_p_ref = float(fw["p_ref"])
        self.fw_kd_w = [float(x) for x in fw["kd_w_rad_s"]]
        self.fw_kd = [float(x) for x in fw["kd"]]
        self.fw_slew = float(fw["duty_slew_per_s"])
        self.fw_dead = float(fw["dead_band_counts"])
        assert len(self.fw_kd_w) == len(self.fw_kd) and sorted(self.fw_kd_w) == self.fw_kd_w
        super().__init__(self.fw_gain * COUNTS_PER_RAD / self.fw_p_ref, vin=float(fw["vin"]), kp=kp,
                         max_pwm=float(fw["max_duty"]))

    def kd_of(self, w_abs):
        """the speed-term table, linear between points, constant outside (numpy or torch)."""
        out = self.fw_kd[0] + 0.0 * w_abs
        for i in range(len(self.fw_kd) - 1):
            w0, w1 = self.fw_kd_w[i], self.fw_kd_w[i + 1]
            out = out + (self.fw_kd[i + 1] - self.fw_kd[i]) / (w1 - w0) * self.backend.clamp(w_abs - w0, 0.0, w1 - w0)
        return out

    def compute_control(self, q_target, q, dq, dt):
        if self.target_speed:
            fill = q if not type(q).__module__.startswith("torch") else q.expand_as(q_target)
            q_target = self._rate_limit(q_target, self.prev_target, fill, self.target_speed * (dt or 0.0), dt)
            self.prev_target = self._keep(q_target)
        g = self.kp / self.fw_p_ref
        goal_c, pos_c = q_target * COUNTS_PER_RAD + 0.5, q * COUNTS_PER_RAD + 0.5
        err_counts = (goal_c - goal_c % 1.0) - (pos_c - pos_c % 1.0)  # whole counts, as the servo sees them
        err_counts = (self.backend.clamp(err_counts - self.fw_dead, 0.0, 1e9)
                      + self.backend.clamp(err_counts + self.fw_dead, -1e9, 0.0))
        target = self.backend.clamp(self.fw_gain * g * err_counts, -1.0, 1.0) - self.kd_of(abs(dq)) * g * dq
        target = self.backend.clamp(target, -self.max_pwm, self.max_pwm)
        duty = self._rate_limit(target, self.prev_duty, None, self.fw_slew * g * (dt or 0.0), dt)
        self.prev_duty = self._keep(duty)
        return duty * self.vin


def make(json_path: str, kp: float) -> FeetechV0Actuator:
    with open(json_path) as fh:
        return FeetechV0Actuator(json.load(fh)["firmware"], kp)

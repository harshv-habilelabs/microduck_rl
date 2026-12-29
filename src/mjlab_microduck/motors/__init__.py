"""Simulation motor models for the Feetech build (ST3215-HS legs, SCS0009 head).

These are the models training and the viewer run. They are NOT bench fits of the
real parts -- ``mjlab_microduck.bench`` is for that, and its output should replace
the JSON files here.

``st3215hs.json`` (BAM m6 + the firmware law of ``feetech_v0.py``)
    MEASURED ON THIS ROBOT (2026-12-27/28, scale_no_train/AUDIT.md sections 4, 15, 16), each confirmed a second
    way: kt = ke = 0.95 +- 0.06 V.s/rad; R = 4.5 +- 0.5 ohm while moving; static gain 0.008 duty per encoder
    count at P32 (half at P16); duty rate limit about 7.3 per second, scaling with P.
    EXPLORATION v0 (working values, not settled): the firmware's speed term (a measured table: none below
    0.5 rad/s, 0.09-0.115 duty per rad/s above 2; its form is open); armature 0.0033 (weak prior, not fitted);
    friction terms (carried over from the 22 Dec file, not refitted: the 28 Dec fit left its allowed ranges and
    was rejected). Stage 1 on held-out blocks: position and supply current pass, duty FAILS its limit.
    NOT KNOWN: R at standstill rises with duty (3.4 to 7), cause unknown; torque per duty above about 30 % duty;
    the top speed at full duty (the firmware has never given more than 0.75 duty in any log); what the servo does
    at its protection current (register 28 = 1.495 A; the maker's table describes a timed overload rule, not an
    instant clamp; neither is modelled); anything below P16.

``scs0009.json`` (BAM m1)
    No published measurement exists. kt and R from the datasheet (2.3 kg.cm and
    100 rpm at 6 V); armature from ``servo_specs``; friction and the firmware
    gain are ESTIMATES.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

from bam.actuator import VoltageControlledActuator
from bam.actuators import actuators
from bam.parameter import Parameter
from bam.testbench import Pendulum

_HERE = Path(__file__).parent
ST3215HS_JSON = str(_HERE / "st3215hs.json")
SCS0009_JSON = str(_HERE / "scs0009.json")

LEG_JOINTS_EXPR = r"(left|right)_(hip_yaw|hip_roll|hip_pitch|knee|ankle)|neck_pitch"
HEAD_JOINTS_EXPR = r"head_(pitch|yaw|roll)"

# Firmware P gain = the servo's P register. The ST3215 ships with 32. The sim trains at
# 32 and THE ROBOT'S SERVOS MUST BE SET TO THE SAME VALUE. The refit below holds at P32
# only: the gain is not linear in the register (P16 is an open item in the facts file).
ST3215_KP_FW = 32.0
SCS0009_KP_FW = 15.0

# Legs and neck_pitch run off the 12.1 V tether (no battery, so no pack range). The servo
# voltage register over the 2026-12-20 logs (air tests and standing tip tests, 54k rows x
# 11 servos): median 12.1 V, 1st-99th percentile 11.8-12.2 V, lowest 11.3 V.
ST3215_VIN = 12.1
ST3215_VIN_RANGE = (11.8, 12.2)
ST3215_VIN_DROP_GAIN_RANGE = (0.0, 0.2)
ST3215_VIN_MIN = 9.0
SCS0009_VIN_RANGE = (5.8, 6.2)

# Peak speed of a 30 deg move in the air at goal speed 0 (2026-12-20): 440 deg/s on the robot, at 56-75 %
# duty; this model 385 deg/s. NOT A TOP SPEED: the servo's top speed is not measured.
ST3215_SHORT_MOVE_PEAK_RAD_S = 7.68

# Command delay in physics steps (5 ms), from the policy's observation to the servo's
# PWM reacting. Measured on the robot 2026-12-20:
#   - servo dead time 12.8 ms (refit; was 17.4 ms on 2026-12-19);
#   - harness: joints read -> goals written 12.5 ms (p10 11.8, p90 13.3; the char runs,
#     no policy in the loop). 2026-12-19 logs with a policy: 11-20 ms, worst 29 ms.
# So the robot sits at about 25 ms today, up to ~42 ms on a bad tick, and at ~13-18 ms
# once the harness delay is cut (it is to be cut: nothing may rely on a long delay).
# 15-45 ms brackets all three. Was 20-50 ms. Keep the FTDI latency timer at 1 ms.
DELAY_MIN_LAG = 3
DELAY_MAX_LAG = 9

# STS3215 firmware gain measured by Rhoban with an oscilloscope (position error -> PWM duty, per unit of kp).
# Used only for the SCS0009 head servo estimate below. The ST3215 leg servo's gain is in st3215hs.json.
_STS3215_ERROR_GAIN = 0.166 * 1.0737
# ESTIMATE: SCS0009 saturates at the same position error as an STS3215 at kp 32.
_SC_ERROR_GAIN = _STS3215_ERROR_GAIN * 32.0 / SCS0009_KP_FW


class FeetechActuator(VoltageControlledActuator):
    """P position loop -> PWM -> DC motor, with the firmware's PWM slew limit.

    ``max_current`` [A]: the firmware current limit (BAM's duty-window limiter).
    ``duty_slew`` [duty/s]: the PWM output can only change this fast. Measured on
    the robot (2026-12-19, deploy/calibrate_20261219_110540.csv, 'load' register =
    PWM duty): after a position step the duty starts moving ~20 ms after the
    command and then ramps at ~5.7 /s; it is what makes the 4 Hz / 8 deg sines lose
    a third of their amplitude. This makes the actuator STATEFUL: the last duty is
    kept per joint (per env in warp). ``reset_slew`` forgets it (all envs or
    ``env_ids``); a call with ``dt <= 0`` (the CPU controller right after
    ``mj_resetData``) also starts from the unlimited duty.

    ``target_speed`` [rad/s] (a rate-limited firmware setpoint, BAM's STS3215 idea)
    and ``duty_tau`` [s] (a first-order lag on the duty) are alternatives the fit
    script can try; they are off in the shipped model (they fit the robot worse).

    (BAM's own STS3215Actuator keeps a rate-limited target that is only set up
    when replaying bench logs, so it cannot drive a simulation.)
    """

    def __init__(self, error_gain: float, vin: float, kp: float, max_pwm: float,
                 max_current: float | None = None, duty_slew: float | None = None,
                 target_speed: float | None = None, duty_tau: float | None = None):
        super().__init__(Pendulum, vin=vin, kp=kp, error_gain=error_gain,
                         max_pwm=max_pwm, max_current=max_current)
        self.duty_slew = duty_slew
        self.target_speed = target_speed
        self.duty_tau = duty_tau
        self.prev_duty = None
        self.prev_target = None

    def initialize(self):
        self.model.kt = Parameter(1.0, 0.05, 3.0)
        self.model.R = Parameter(5.0, 0.1, 30.0)
        self.model.armature = Parameter(0.001, 1e-5, 0.05)

    def get_extra_inertia(self) -> float:
        return self.model.armature.value

    def reset_slew(self, env_ids=None) -> None:
        for name in ("prev_duty", "prev_target"):
            prev = getattr(self, name)
            if prev is None or env_ids is None:
                setattr(self, name, None)
            else:
                prev[env_ids] = float("nan")

    @staticmethod
    def _rate_limit(x, prev, fill, step, dt):
        """clip x to prev +- step (prev rows that are NaN start from ``fill``)."""
        if prev is None or dt is None or dt <= 0 or prev.shape != x.shape:
            return x if fill is None else fill
        if type(x).__module__.startswith("torch"):
            import torch
            prev = torch.where(torch.isnan(prev), x if fill is None else fill, prev)
            return torch.minimum(torch.maximum(x, prev - step), prev + step)
        prev = np.where(np.isnan(prev), x if fill is None else fill, prev)
        return np.clip(x, prev - step, prev + step)

    @staticmethod
    def _keep(x):
        return x.detach().clone() if type(x).__module__.startswith("torch") else np.array(x, dtype=float)

    def compute_control(self, q_target, q, dq, dt):
        if self.target_speed:
            # firmware setpoint moves towards the goal at most target_speed [rad/s]; it
            # starts from the measured position after a reset (torque-on)
            fill = q if not type(q).__module__.startswith("torch") else q.expand_as(q_target)
            q_target = self._rate_limit(q_target, self.prev_target, fill, self.target_speed * (dt or 0.0), dt)
            self.prev_target = self._keep(q_target)
        volts = super().compute_control(q_target, q, dq, dt)
        if not self.duty_slew and not self.duty_tau:
            return volts
        duty = volts / self.vin
        if self.duty_tau:  # first-order lag on the PWM duty
            prev = self.prev_duty
            if prev is not None and dt is not None and dt > 0 and prev.shape == duty.shape:
                a = dt / (self.duty_tau + dt)
                if type(duty).__module__.startswith("torch"):
                    import torch
                    prev = torch.where(torch.isnan(prev), duty, prev)
                else:
                    prev = np.where(np.isnan(prev), duty, prev)
                duty = prev + a * (duty - prev)
        if self.duty_slew:
            duty = self._rate_limit(duty, self.prev_duty, None, self.duty_slew * (dt or 0.0), dt)
        self.prev_duty = self._keep(duty)
        return duty * self.vin


def register() -> None:
    """Add the two models to BAM's registry (idempotent)."""
    actuators["scs0009_sim"] = lambda: FeetechActuator(
        _SC_ERROR_GAIN, vin=6.0, kp=SCS0009_KP_FW, max_pwm=1.0)

    def _v0():  # the measured law (feetech_v0.py), named by st3215hs.json
        from .feetech_v0 import make
        return make(ST3215HS_JSON, ST3215_KP_FW)
    actuators["st3215hs_v0"] = _v0


register()
